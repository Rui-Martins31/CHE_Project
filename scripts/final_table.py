"""Final table of checkpoint 1.3: throughput (inferences/s) and energy efficiency (inferences/mJ).

For every configuration (scenario x K x data type) it builds the candidate versions,
checks each one against the original code instance by instance (as verify.py does),
and measures time and energy with measure.ps1 (same method as checkpoint 1.2: Intel RAPL
package energy of the kNN window, program pinned to one P-core).

Candidates: the original code (git 28c8116) and the current code's versions, each at
every flag set in --opts:
    blocked  KNN_SIMD=0 KNN_OMP_THREADS=0   fused top-k over blocks, serial
    simd     KNN_SIMD=1 KNN_OMP_THREADS=0   + transposed training set and omp simd
(threaded versions are left out: per-instance threads are slower on this platform,
see results/openmp_streaming.csv; add them with --versions omp simd_omp --threads N).

Outputs:
    results/final_measurements.csv  one row per (configuration, version, flags)
    results/final_table.md          best version per scenario/K/type, slide-format table

Examples:
    python scripts/final_table.py                      # 12 configurations, default candidates
    python scripts/final_table.py --scenario wisdm --k 3 --dtype float --repeats 5
"""

import argparse
import csv
import datetime
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment import KNN_DIR, RESULTS_DIR, run_measure_ps1
from verify import DTYPES, REF_COMMIT, WORK_DIR, build, extract_reference, reference_classes, run_classes

VERSIONS = {
    "original": None,
    "blocked": {"KNN_SIMD": 0, "KNN_OMP_THREADS": 0},
    "simd": {"KNN_SIMD": 1, "KNN_OMP_THREADS": 0},
    "omp": {"KNN_SIMD": 0, "KNN_OMP_THREADS": 1},
    "simd_omp": {"KNN_SIMD": 1, "KNN_OMP_THREADS": 1},
}
DEFAULT_OPTS = ("-O2", "-O2 -march=native", "-Ofast -march=native -flto")
CSV_OUT = RESULTS_DIR / "final_measurements.csv"
MD_OUT = RESULTS_DIR / "final_table.md"
FIELDS = [
    "date", "scenario", "k", "dtype", "specialized", "version", "opt_flags", "threads", "exact",
    "repeats", "time_median_s", "energy_median_J", "power_median_W", "freq_median_MHz",
    "throughput_inf_per_s", "efficiency_inf_per_mJ", "speedup_vs_original_O2",
    "energy_gain_vs_original_O2", "times_s", "energies_J", "power_source",
]


def power_source():
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "$b = Get-CimInstance Win32_Battery; \"$($b.BatteryStatus) $($b.EstimatedChargeRemaining)\""],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    parts = completed.stdout.split()
    return f"{'AC' if parts and parts[0] == '2' else 'battery'} {parts[1]}%" if len(parts) == 2 else "unknown"


def opt_tag(opt):
    return "".join(c for c in opt.replace(" ", "_") if c.isalnum() or c == "_").strip("_")


def build_version(ref_dir, version, scenario, k, dt, spec, opt, threads):
    binary = WORK_DIR / "final" / f"{scenario}_k{k}_dt{dt}_{version}_{opt_tag(opt)}.exe"
    if version == "original":
        build(ref_dir, binary, scenario, k, dt, spec, opt)
    else:
        make_vars = [f"{name}={value}" for name, value in VERSIONS[version].items()]
        build(KNN_DIR, binary, scenario, k, dt, spec, opt, make_vars)
    return binary


def median(values):
    values = [v for v in values if v == v]  # drop NaN
    return statistics.median(values) if values else float("nan")


def write_markdown(rows):
    ok = [r for r in rows if r["exact"]]
    lines = [
        "# Final table (checkpoint 1.3)",
        "",
        f"Measured {rows[0]['date']} with scripts/final_table.py ({rows[0]['power_source']}). "
        "Time and energy are medians of the kNN loop (Intel RAPL package energy, measure.ps1, "
        "one P-core). Every version listed is exact: same class as the original code for every instance.",
        "",
        "## Best version per scenario and K",
        "",
        "| Benchmark | K | Type | Fastest version | Throughput (inferences/s) | Most energy-efficient version | Energy efficiency (inferences/mJ) | Original -O2 (inf/s, inf/mJ) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    keys = sorted({(r["scenario"], r["k"], r["dtype"]) for r in ok}, key=lambda t: (t[0] != "wisdm", t[1], t[2]))
    for scenario, k, dtype in keys:
        group = [r for r in ok if (r["scenario"], r["k"], r["dtype"]) == (scenario, k, dtype)]
        fastest = max(group, key=lambda r: r["throughput_inf_per_s"])
        greenest = max(group, key=lambda r: r["efficiency_inf_per_mJ"])
        base = next((r for r in group if r["version"] == "original" and r["opt_flags"] == "-O2"), None)
        base_text = f"{base['throughput_inf_per_s']:.0f}, {base['efficiency_inf_per_mJ']:.2f}" if base else "-"
        lines.append(
            f"| kNN - {scenario.upper()} | {k} | {dtype} | {fastest['version']} `{fastest['opt_flags']}` "
            f"| {fastest['throughput_inf_per_s']:.0f} | {greenest['version']} `{greenest['opt_flags']}` "
            f"| {greenest['efficiency_inf_per_mJ']:.2f} | {base_text} |")
    lines += ["", "## All measurements", "",
              "| Scenario | K | Type | Version | Flags | Time (s) | Energy (J) | Power (W) | inf/s | inf/mJ | Speedup vs original -O2 | Exact |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['scenario']} | {r['k']} | {r['dtype']} | {r['version']} | `{r['opt_flags']}` "
            f"| {r['time_median_s']:.4f} | {r['energy_median_J']:.3f} | {r['power_median_W']:.1f} "
            f"| {r['throughput_inf_per_s']:.0f} | {r['efficiency_inf_per_mJ']:.2f} "
            f"| {r['speedup_vs_original_O2']} | {'yes' if r['exact'] else 'NO'} |")
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=("wisdm", "pamap2"))
    parser.add_argument("--k", type=int, choices=(3, 5, 20))
    parser.add_argument("--dtype", choices=tuple(DTYPES))
    parser.add_argument("--versions", nargs="+", default=["original", "blocked", "simd"], choices=VERSIONS)
    parser.add_argument("--opts", nargs="+", default=list(DEFAULT_OPTS), metavar="FLAGS",
                        help='flag sets without the first dash, e.g. --opts O2 "Ofast -march=native -flto" '
                             '(default: the three of checkpoint 1.3)')
    parser.add_argument("--threads", type=int, default=1, help="OMP_NUM_THREADS (only the *omp versions use it)")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--from-csv", action="store_true",
                        help="only rewrite final_table.md from final_measurements.csv (no measuring)")
    args = parser.parse_args()
    if args.from_csv:
        rows = list(csv.DictReader(CSV_OUT.open(encoding="utf-8")))
        for row in rows:
            for key in ("time_median_s", "energy_median_J", "power_median_W", "throughput_inf_per_s",
                        "efficiency_inf_per_mJ"):
                row[key] = float(row[key])
            row["k"] = int(row["k"])
            row["exact"] = row["exact"] == "True"
        write_markdown(rows)
        print(f"wrote {MD_OUT.relative_to(RESULTS_DIR.parent)}")
        return 0
    args.opts = ["-" + opt.lstrip("-") for opt in args.opts]
    if "-O2" not in args.opts and "original" in args.versions:
        print("note: speedups are relative to the original at -O2, which is not in --opts")

    import os
    os.environ["OMP_NUM_THREADS"] = str(args.threads)  # inherited by measure.ps1 and the program
    ref_dir = extract_reference(REF_COMMIT)
    power = power_source()
    today = datetime.date.today().isoformat()
    print(f"[{power}] versions={args.versions} opts={args.opts}")

    rows = []
    for scenario in ([args.scenario] if args.scenario else ("wisdm", "pamap2")):
        for k in ([args.k] if args.k else (3, 5, 20)):
            for dtype in ([args.dtype] if args.dtype else ("float", "double")):
                dt, spec = DTYPES[dtype], int(k == 3)
                ref = reference_classes(ref_dir, REF_COMMIT, scenario, k, dt, spec)
                group = []
                for version in args.versions:
                    for opt in args.opts:
                        binary = build_version(ref_dir, version, scenario, k, dt, spec, opt, args.threads)
                        exact = run_classes(binary, args.threads) == ref
                        runs = run_measure_ps1(binary, repeats=args.repeats)
                        t = median([r["knn_s"] for r in runs])
                        e = median([r["knn_pkg_J"] for r in runs])
                        row = {
                            "date": today, "scenario": scenario, "k": k, "dtype": dtype, "specialized": spec,
                            "version": version, "opt_flags": opt, "threads": args.threads, "exact": exact,
                            "repeats": args.repeats, "time_median_s": t, "energy_median_J": e,
                            "power_median_W": median([r["knn_pkg_W"] for r in runs]),
                            "freq_median_MHz": median([r["knn_freq_MHz"] for r in runs]),
                            "throughput_inf_per_s": len(ref) / t,
                            "efficiency_inf_per_mJ": len(ref) / (e * 1000),
                            "times_s": ";".join(f"{r['knn_s']:.5g}" for r in runs),
                            "energies_J": ";".join(f"{r['knn_pkg_J']:.5g}" for r in runs),
                            "power_source": power,
                        }
                        group.append(row)
                        print(f"  {scenario} K={k} {dtype:6} {version:9} {opt:28} {t:.4f} s  {e:.3f} J  "
                              f"{row['throughput_inf_per_s']:8.0f} inf/s  {row['efficiency_inf_per_mJ']:6.1f} inf/mJ"
                              f"{'' if exact else '  NOT EXACT'}", flush=True)
                base = next((r for r in group if r["version"] == "original" and r["opt_flags"] == "-O2"), None)
                for row in group:
                    row["speedup_vs_original_O2"] = f"{base['time_median_s'] / row['time_median_s']:.2f}" if base else ""
                    row["energy_gain_vs_original_O2"] = (
                        f"{base['energy_median_J'] / row['energy_median_J']:.2f}" if base else "")
                rows += group

    with CSV_OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{value:.6g}" if isinstance(value, float) else value) for key, value in row.items()})
    write_markdown(rows)
    print(f"\nwrote {CSV_OUT.relative_to(RESULTS_DIR.parent)} and {MD_OUT.relative_to(RESULTS_DIR.parent)}")
    return 0 if all(r["exact"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
