"""Time the streaming (one instance at a time) OpenMP versions across thread counts.

Each run is checked instance by instance against the original code (the reference
of verify.py), and one row per (configuration, threads, affinity) is appended to
results/openmp_streaming.csv.

MinGW's libgomp does not support OMP_PLACES / OMP_PROC_BIND on Windows ("Affinity
not supported on this configuration"), so threads are confined with a Windows
process affinity mask instead, which applies to every thread of the process:
    all     all 16 logical CPUs
    pcores  the 6 P-cores (logical CPUs 0, 1, 10-13 on the Core Ultra 7 265H)
    pe      P-cores and E-cores, no low-power E-cores (CPUs 0-13)
This script pins itself to a low-power E-core (CPU 15) so it does not disturb the runs.

Examples:
    python scripts/omp_streaming.py --label omp_per_instance --reference
    python scripts/omp_streaming.py --label wait_active --env OMP_WAIT_POLICY=active --affinity pcores
"""

import argparse
import csv
import ctypes
import datetime
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment import KNN_DIR, RESULTS_DIR, TIME_RE, WRONG_RE
from verify import DTYPES, REF_COMMIT, WORK_DIR, build, extract_reference, reference_classes

OUT = RESULTS_DIR / "openmp_streaming.csv"
OPT = "-Ofast -march=native -flto"
REPEATS = 7
WARMUP = 1
MASKS = {
    "all": 0xFFFF,
    "pcores": 0b0011110000000011,
    "pe": 0x3FFF,
}
MASK_CPUS = {name: bin(mask).count("1") for name, mask in MASKS.items()}
DRIVER_CPU = 15
# The three configurations of results/optimizations.csv; --all runs the 12 of checkpoint 1.
DEFAULT_CONFIGS = (("wisdm", 3, "float"), ("pamap2", 3, "float"), ("pamap2", 5, "float"))
ALL_CONFIGS = tuple((s, k, d) for s in ("wisdm", "pamap2") for k in (3, 5, 20) for d in ("float", "double"))
CLASS_RE = re.compile(r"^class id: (\d+)", re.M)

FIELDS = [
    "date", "attempt", "scenario", "k", "dtype", "specialized", "opt_flags", "make_vars", "env",
    "affinity", "threads", "repeats", "time_median_s", "time_min_s", "times_s",
    "us_per_instance", "speedup_vs_original", "wrong", "exact", "power_source", "note",
]

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
kernel32.GetCurrentProcess.restype = ctypes.c_void_p
HIGH_PRIORITY_CLASS = 0x80


def pin(handle, mask):
    if not kernel32.SetProcessAffinityMask(handle, mask):
        raise OSError(ctypes.get_last_error(), "SetProcessAffinityMask failed")


def power_source():
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "$b = Get-CimInstance Win32_Battery; \"$($b.BatteryStatus) $($b.EstimatedChargeRemaining)\""],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    parts = completed.stdout.split()
    if len(parts) != 2:
        return "unknown"
    status, charge = parts
    return f"{'AC' if status == '2' else 'battery'} {charge}%"


def run_once(binary, threads, affinity, env_extra):
    env = os.environ.copy()
    env.update(env_extra)
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    proc = subprocess.Popen([str(binary)], cwd=binary.parent, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace", env=env)
    handle = int(proc._handle)  # Windows process handle
    pin(handle, MASKS[affinity])
    kernel32.SetPriorityClass(handle, HIGH_PRIORITY_CLASS)
    output, _ = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(output[-2000:])
    time_match = TIME_RE.search(output)
    wrong = WRONG_RE.search(output)
    if time_match is None or wrong is None:
        raise RuntimeError(output[-2000:])
    classes = [int(c) for c in CLASS_RE.findall(output)]
    return float(time_match.group(1)), int(wrong.group(1)), classes


def measure(binary, threads, affinity, env_extra, repeats, ref):
    for _ in range(WARMUP):
        run_once(binary, threads, affinity, env_extra)
    times, exact, wrong = [], True, None
    for _ in range(repeats):
        seconds, wrong, classes = run_once(binary, threads, affinity, env_extra)
        times.append(seconds)
        exact = exact and classes == ref
    return times, wrong, exact


def append_rows(rows):
    new = not OUT.is_file()
    with OUT.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="attempt name written in the CSV")
    parser.add_argument("--note", default="")
    parser.add_argument("--all", action="store_true", help="the 12 configurations instead of 3")
    parser.add_argument("--threads", default="1,2,4,6,8,12,16")
    parser.add_argument("--affinity", default="all,pcores",
                        help=f"comma list of {', '.join(MASKS)} (thread counts above the mask's CPUs are skipped)")
    parser.add_argument("--opt", default=OPT, help="a single flag needs the = form: --opt=-O2")
    parser.add_argument("--make-var", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                        help="extra environment variable for the program, e.g. OMP_WAIT_POLICY=active")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--reference", action="store_true",
                        help="also time the original code (single-threaded, P-core mask) with the same flags")
    parser.add_argument("--dry-run", action="store_true", help="print, do not write the CSV")
    args = parser.parse_args()

    pin(kernel32.GetCurrentProcess(), 1 << DRIVER_CPU)
    threads_list = [int(t) for t in args.threads.split(",")]
    affinities = args.affinity.split(",")
    env_extra = dict(item.split("=", 1) for item in args.env)
    power = power_source()
    today = datetime.date.today().isoformat()
    ref_dir = extract_reference(REF_COMMIT)
    print(f"{args.label}: {args.opt} {' '.join(args.make_var)} {' '.join(args.env)}  [{power}]")

    rows = []
    for scenario, k, dtype in (ALL_CONFIGS if args.all else DEFAULT_CONFIGS):
        dt = DTYPES[dtype]
        spec = int(k == 3)
        slug = f"{scenario}_k{k}_dt{dt}_spec{spec}"
        ref = reference_classes(ref_dir, REF_COMMIT, scenario, k, dt, spec)
        base = dict(date=today, scenario=scenario, k=k, dtype=dtype, specialized=spec,
                    opt_flags=args.opt, power_source=power)

        original_time = None
        if args.reference:
            binary = WORK_DIR / "timing" / f"orig_{slug}.exe"
            build(ref_dir, binary, scenario, k, dt, spec, args.opt)
            times, wrong, exact = measure(binary, None, "pcores", {}, args.repeats, ref)
            original_time = statistics.median(times)
            rows.append({**base, "attempt": "original", "make_vars": "", "env": "",
                         "affinity": "pcores", "threads": "", "repeats": args.repeats,
                         "time_median_s": f"{original_time:.6g}", "time_min_s": f"{min(times):.6g}",
                         "times_s": ";".join(f"{t:.6g}" for t in times),
                         "us_per_instance": f"{original_time / len(ref) * 1e6:.3g}",
                         "speedup_vs_original": "1", "wrong": wrong, "exact": exact,
                         "note": "Original code (commit 28c8116), no OpenMP."})
            print(f"  {scenario} K={k} {dtype}  original          {original_time:.4f} s")

        binary = WORK_DIR / "timing" / f"{args.label}_{slug}.exe"
        build(KNN_DIR, binary, scenario, k, dt, spec, args.opt, args.make_var)
        for affinity in affinities:
            for threads in threads_list:
                if threads > MASK_CPUS[affinity]:
                    continue
                times, wrong, exact = measure(binary, threads, affinity, env_extra, args.repeats, ref)
                median = statistics.median(times)
                speedup = f"{original_time / median:.3g}" if original_time else ""
                rows.append({**base, "attempt": args.label, "make_vars": " ".join(args.make_var),
                             "env": " ".join(args.env), "affinity": affinity, "threads": threads,
                             "repeats": args.repeats, "time_median_s": f"{median:.6g}",
                             "time_min_s": f"{min(times):.6g}",
                             "times_s": ";".join(f"{t:.6g}" for t in times),
                             "us_per_instance": f"{median / len(ref) * 1e6:.3g}",
                             "speedup_vs_original": speedup, "wrong": wrong, "exact": exact,
                             "note": args.note})
                flag = "" if exact else "  NOT EXACT"
                print(f"  {scenario} K={k} {dtype}  {affinity:<6} {threads:>2} thr  "
                      f"{median:.4f} s  {median / len(ref) * 1e6:6.1f} us/inst  x{speedup}{flag}",
                      flush=True)

    if not args.dry_run:
        append_rows(rows)
        print(f"\nappended {len(rows)} rows to {OUT.relative_to(RESULTS_DIR.parent)}")
    return 0 if all(row["exact"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
