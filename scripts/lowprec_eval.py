"""Check and measure the low-precision versions (checkpoint 2.3 and 2.4).

Needs the libraries: python scripts/get_lowprec_libs.py

--check (a few minutes, builds and runs in parallel, no timing):
    1. scripts/lowprec_test.cpp: random features over the whole range of each format; every distance
       must be equal, bit by bit, to the one computed with the library's own operators.
    2. All 60 low-precision versions at 3 flag sets, and at -O2 also with KNN_OMP_THREADS=1 (the
       default of the Makefile) and 4 threads: the class of every test instance must be the one given
       by scripts/lowprec_oracle.py, an independent implementation in Python.
    (double and float are checked against the original code by scripts/verify.py)

Without --check: measures accuracy, agreement with double, memory, time, power and energy with
measure.ps1 (same method as the final table of checkpoint 1.3). The builds come first; then the
versions run one at a time, in a new random order in each round, so that slow drifts (temperature)
are spread over all of them. Compared versions:
    original   the original program, double, -O2
    double, float (blocked, simd)   checkpoint 1.3 versions at --opt, without the square root, as the
               low-precision ones never compute it; simd has the same data layout as they do
    fp16, bf16, e4m3, e5m2, e2m1 (pure, mixed)   at --opt

Outputs: results/lowprec.csv (all data) and results/lowprec.md (tables).

Examples (on AC power, other programs closed):
    python scripts/lowprec_eval.py --check
    python scripts/lowprec_eval.py                       # everything, about 10 minutes
    python scripts/lowprec_eval.py --scenario wisdm --k 3 --out trial_lowprec
    python scripts/lowprec_eval.py --from-csv            # only rewrite results/lowprec.md
    python scripts/lowprec_eval.py --compare lowprec_previous    # repeatability: against another run
"""

import argparse
import csv
import os
import random
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment import KNN_DIR, RESULTS_DIR, ROOT, run_measure_ps1
from final_table import opt_tag, power_source
from verify import DATA_DIR, REF_COMMIT, build, extract_reference, mismatches, reference_classes, run_classes

FORMATS = {"fp16": 3, "bf16": 4, "e4m3": 5, "e5m2": 6, "e2m1": 7}
NAMES = {"double": "double", "float": "float", "fp16": "FP16", "bf16": "BF16",
         "e4m3": "FP8 E4M3", "e5m2": "FP8 E5M2", "e2m1": "FP4 E2M1"}
BITS = {"double": 64, "float": 32, "fp16": 16, "bf16": 16, "e4m3": 8, "e5m2": 8, "e2m1": 4}
KERNELS = {"pure": 1, "mixed": 2}
SIZES = {"wisdm": (7383, 43), "pamap2": (6186, 90)}  # training instances, features
K_VALUES = (3, 5, 20)
BEST_OPT = "-Ofast -march=native -flto"
CHECK_OPTS = ("-O2", "-O2 -march=native", BEST_OPT)
BIN_DIR = KNN_DIR / "bin" / "lowprec"
WORKERS = max(1, (os.cpu_count() or 2) - 4)  # builds and checks only: measurements run one at a time
FIELDS = [
    "date", "scenario", "k", "format", "version", "opt_flags", "accuracy_pct", "agreement_double_pct",
    "agreement_float_pct", "training_bytes", "training_bytes_padded", "runs", "time_median_s",
    "time_min_s", "time_max_s", "energy_median_J", "energy_min_J", "energy_max_J", "power_median_W",
    "freq_median_MHz", "throughput_inf_per_s", "efficiency_inf_per_mJ", "speedup_vs_float",
    "energy_gain_vs_float", "times_s", "energies_J", "power_source",
]


def build_version(ref_dir, scenario, k, fmt, version, opt, omp=0):
    """Build one version and return its binary. version: original, blocked, simd, pure or mixed.

    omp: KNN_OMP_THREADS of the low-precision versions."""
    binary = BIN_DIR / f"{scenario}_k{k}_{fmt}_{version}_{opt_tag(opt)}{'_omp' if omp else ''}.exe"
    spec = int(k == 3)
    if version == "original":
        build(ref_dir, binary, scenario, k, 1, spec, opt)
    elif fmt in FORMATS:
        build(KNN_DIR, binary, scenario, k, FORMATS[fmt], spec, opt,
              [f"LP_KERNEL={KERNELS[version]}", f"KNN_OMP_THREADS={omp}"])
    else:  # the later USE_SQRT wins over the one in build()
        build(KNN_DIR, binary, scenario, k, {"double": 1, "float": 2}[fmt], spec, opt,
              ["USE_SQRT=0", f"KNN_SIMD={int(version == 'simd')}", "KNN_OMP_THREADS=0"])
    return binary


# ------------------------------------------------------------------------------------- --check
def stress_test(scenario, fmt, kernel, opt):
    num_features = SIZES[scenario][1]
    binary = BIN_DIR / f"test_{scenario}_{fmt}_{kernel}_{opt_tag(opt)}.exe"
    libs = KNN_DIR / "third_party"
    subprocess.run(
        ["g++", *opt.split(), "-fopenmp", "-std=gnu++17", f"-DDT={FORMATS[fmt]}", f"-DLP_KERNEL={KERNELS[kernel]}",
         "-DK=3", f"-DNUM_FEATURES={num_features}", f"-DSCENARIO_FEATURES={1 if scenario == 'wisdm' else 2}",
         "-fno-fast-math", "-ffp-contract=off", "-fexcess-precision=16", "-mno-daz-ftz",  # as in the Makefile
         *(["-Wa,-muse-unaligned-vector-move"] if os.name == "nt" else []),
         "-isystem", str(libs / "eigen"), "-isystem", str(libs / "ml_dtypes"),
         str(ROOT / "scripts" / "lowprec_test.cpp"), "-o", str(binary)], check=True)
    done = subprocess.run([str(binary)], stdout=subprocess.PIPE, text=True)
    return done.returncode == 0, f"stress {scenario:6} {fmt} {kernel:5} {opt:28} {done.stdout.strip()}"


def check_classes(scenario, k, fmt, kernel, opt, omp, expected):
    got = run_classes(build_version(None, scenario, k, fmt, kernel, opt, omp), threads=4 if omp else None)
    wrong = mismatches(got, list(expected))
    text = "length differs" if wrong is None else f"{len(wrong)} of {len(got)} classes differ from the oracle"
    return wrong == [], f"classes {scenario:6} K={k:<2} {fmt} {kernel:5} {opt + (' omp' if omp else ''):28} {text}"


def check(args):
    from lowprec_oracle import classes
    scenarios = [args.scenario] if args.scenario else list(SIZES)
    failed = total = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = []
        for scenario in scenarios:
            for fmt in FORMATS:
                for kernel in KERNELS:
                    jobs += [pool.submit(stress_test, scenario, fmt, kernel, opt) for opt in ("-O2", "-Ofast -march=native")]
                    expected = classes(scenario, fmt, kernel)
                    jobs += [pool.submit(check_classes, scenario, k, fmt, kernel, opt, omp, expected[k])
                             for opt, omp in [(opt, 0) for opt in CHECK_OPTS] + [("-O2", 1)] for k in ([args.k] if args.k else K_VALUES)]
        for job in jobs:
            ok, text = job.result()
            total += 1
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {text}", flush=True)
    print(f"\n{total - failed}/{total} passed")
    return 1 if failed else 0


# --------------------------------------------------------------------------------- measurements
def true_labels(scenario):
    with (DATA_DIR / scenario / "test2_notnorm.dat").open() as handle:
        return [int(line.split()[-1]) for line in handle if line.strip()]


def agreement(a, b):
    return 100 * sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def padded_bytes(binary):
    """Size of the array the kernel reads, printed by the program (None for the original program)."""
    output = subprocess.run([str(binary)], stdout=subprocess.PIPE, text=True, check=True).stdout
    lines = [line for line in output.splitlines() if "size of the training features" in line]
    return int(lines[0].split("=")[1].split()[0]) if lines else None


def measure(args):
    ref_dir = extract_reference(REF_COMMIT)
    rows = []
    for scenario in ([args.scenario] if args.scenario else SIZES):
        for k in ([args.k] if args.k else K_VALUES):
            versions = [("double", "original"), ("double", "blocked"), ("double", "simd"),
                        ("float", "blocked"), ("float", "simd")]
            versions += [(fmt, kernel) for fmt in FORMATS for kernel in KERNELS]
            rows += [{"scenario": scenario, "k": k, "format": fmt, "version": version,
                      "opt_flags": "-O2" if version == "original" else args.opt} for fmt, version in versions]

    print(f"building {len(rows)} versions", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        binaries = list(pool.map(lambda r: build_version(ref_dir, r["scenario"], r["k"], r["format"], r["version"],
                                                         r["opt_flags"]), rows))
    power = power_source()
    for row, binary in zip(rows, binaries):
        scenario, k = row["scenario"], row["k"]
        n, d = SIZES[scenario]
        predicted = run_classes(binary)
        exact = {name: reference_classes(ref_dir, REF_COMMIT, scenario, k, dt, int(k == 3))
                 for name, dt in (("double", 1), ("float", 2))}
        if row["format"] in exact and predicted != exact[row["format"]]:
            raise RuntimeError(f"{binary.name} is not exact")
        row.update(
            date=date.today().isoformat(), power_source=power, runs=[], binary=binary,
            instances=len(predicted), accuracy_pct=agreement(predicted, true_labels(scenario)),
            agreement_double_pct=agreement(predicted, exact["double"]),
            agreement_float_pct=agreement(predicted, exact["float"]),
            training_bytes=(n * d * BITS[row["format"]] + 7) // 8,
            training_bytes_padded=padded_bytes(binary) or "")

    print(f"measuring on {power}: {args.rounds} rounds of {args.repeats} runs", flush=True)
    order = random.Random(2026)
    for number in range(1, args.rounds + 1):
        for row in order.sample(rows, len(rows)):
            row["runs"] += run_measure_ps1(row["binary"], repeats=args.repeats)
        print(f"  round {number} done", flush=True)

    for row in rows:
        times, energies = ([run[name] for run in row["runs"]] for name in ("knn_s", "knn_pkg_J"))
        t, e = statistics.median(times), statistics.median(energies)
        row.update(
            time_median_s=t, time_min_s=min(times), time_max_s=max(times),
            energy_median_J=e, energy_min_J=min(energies), energy_max_J=max(energies),
            power_median_W=statistics.median(run["knn_pkg_W"] for run in row["runs"]),
            freq_median_MHz=statistics.median(run["knn_freq_MHz"] for run in row["runs"]),
            throughput_inf_per_s=row["instances"] / t, efficiency_inf_per_mJ=row["instances"] / (e * 1000),
            times_s=";".join(f"{v:.5g}" for v in times), energies_J=";".join(f"{v:.5g}" for v in energies),
            runs=len(times))
    for row in rows:  # float: the faster of blocked and simd in time, the better one in energy
        floats = [r for r in rows if (r["scenario"], r["k"], r["format"]) == (row["scenario"], row["k"], "float")]
        row["speedup_vs_float"] = min(r["time_median_s"] for r in floats) / row["time_median_s"]
        row["energy_gain_vs_float"] = min(r["energy_median_J"] for r in floats) / row["energy_median_J"]

    path = RESULTS_DIR / f"{args.out}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6g}" if isinstance(value, float) else value for key, value in row.items()})
    return path


def write_markdown(csv_file):
    with csv_file.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lines = [
        "# Low-precision formats on the CPU (checkpoint 2.4)", "",
        f"Written by scripts/lowprec_eval.py. Measured {rows[0]['date']} ({rows[0]['power_source']}), medians of "
        f"{rows[0]['runs']} runs of the kNN loop on one P-core; energy is the RAPL package energy. "
        "Analysis in [README.md](README.md#low-precision-formats-checkpoints-23-and-24).", "",
        "- Agreement: share of the test instances with the same class as the original program in double.",
        "- Training set: features only, without the labels (1 byte per instance in every version) and the padding.",
        "- Speedup and energy gain: against the best float version (`blocked` or `simd`) of the same table.",
    ]
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        for k in dict.fromkeys(r["k"] for r in rows if r["scenario"] == scenario):
            lines += ["", f"## {scenario.upper()}, K = {k}", "",
                      "| Format | Version | Accuracy (%) | Agreement (%) | Training set (KiB) | Time (ms) | Power (W) "
                      "| Energy (J) | inf/s | inf/mJ | Speedup vs float | Energy gain vs float |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in rows:
                if (r["scenario"], r["k"]) != (scenario, k):
                    continue
                f = {key: float(r[key]) for key in FIELDS[6:9] + FIELDS[12:24] + ["training_bytes"]}
                version = "original `-O2`" if r["version"] == "original" else r["version"]
                lines.append(
                    f"| {NAMES[r['format']]} | {version} | {f['accuracy_pct']:.2f} | {f['agreement_double_pct']:.2f} "
                    f"| {f['training_bytes'] / 1024:.0f} | {f['time_median_s'] * 1000:.1f} | {f['power_median_W']:.1f} "
                    f"| {f['energy_median_J']:.2f} | {f['throughput_inf_per_s']:.0f} | {f['efficiency_inf_per_mJ']:.2f} "
                    f"| {f['speedup_vs_float']:.2f} | {f['energy_gain_vs_float']:.2f} |")
    flags = next(r["opt_flags"] for r in rows if r["version"] != "original")
    lines += ["", f"Flags of every version except the original: `{flags}`. The kernels of the low-precision formats "
              "(`lowprec.cpp`) add `-fno-fast-math -ffp-contract=off -fexcess-precision=16`."]
    out = csv_file.with_suffix(".md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


def compare(new_file, old_file):
    """Print how much the medians of two measurements differ."""
    def read(path):
        with path.open(newline="", encoding="utf-8") as handle:
            return {(r["scenario"], r["k"], r["format"], r["version"]): r for r in csv.DictReader(handle)}
    new, old = read(new_file), read(old_file)
    if new.keys() != old.keys():
        raise SystemExit("the two files do not have the same versions")
    for name in ("time_median_s", "energy_median_J"):
        change = {key: float(new[key][name]) / float(old[key][name]) - 1 for key in new}
        sizes = [abs(value) for value in change.values()]
        print(f"{name}: {sum(s < 0.1 for s in sizes)} of {len(sizes)} changed by less than 10%; "
              f"median change {statistics.median(sizes):.1%}, largest {max(sizes):.1%}")
        for key, value in sorted(change.items(), key=lambda item: -abs(item[1])):
            if name == "time_median_s" and abs(value) >= 0.1:
                print(f"    {' '.join(key)}: {value:+.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="correctness only, no measurements")
    parser.add_argument("--scenario", choices=SIZES)
    parser.add_argument("--k", type=int, choices=K_VALUES)
    parser.add_argument("--opt", default=BEST_OPT, help='flags; use the = form for one flag, e.g. --opt=-O2')
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5, help="runs of each version per round")
    parser.add_argument("--out", default="lowprec", help="name of the files in results/ (default: lowprec)")
    parser.add_argument("--from-csv", action="store_true", help="only rewrite the .md from the .csv")
    parser.add_argument("--compare", metavar="NAME", help="compare --out with another file of results/ (no measurements)")
    args = parser.parse_args()
    if args.compare:
        compare(RESULTS_DIR / f"{args.out}.csv", RESULTS_DIR / f"{args.compare}.csv")
        return 0
    if not (KNN_DIR / "third_party" / "eigen" / "Eigen").is_dir():
        parser.error("libraries missing: run python scripts/get_lowprec_libs.py")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    if args.check:
        return check(args)
    write_markdown(RESULTS_DIR / f"{args.out}.csv" if args.from_csv else measure(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
