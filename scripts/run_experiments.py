"""Run every code variant and GCC combination from the project note.

Three phases, so that compiling never runs next to a measurement:
  1. build    every selected configuration into knn/bin/exp/<slug>.exe, in parallel
  2. profile  each configuration once with gprof (-pg build, run, top 5 functions,
              flat profile kept in results/profiles/); skipped with --no-profile
  (then a pause, --settle seconds, and a reading of the idle power)
  3. measure  each binary through scripts/measure.ps1, in shuffled order (slow drifts
              such as temperature spread over all variants): 1 warm-up + 10 runs pinned
              to a P-core, time and RAPL energy from the same runs; one CSV row with the
              medians per configuration

Configurations already in the CSV are skipped, so an interrupted run can be
continued by running the same command again. The machine, gcc version and
power settings are written next to the CSV (<csv name>_setup.txt).

specialized=1 is only combined with K=3. sqrt() is only combined with
double, and sqrtf() only with float.

Run it with the laptop on AC power and idle (several hours for all 896):
  python scripts/run_experiments.py
  python scripts/run_experiments.py --opt O2 O3 Ofast --lto 0 --out results/trial.csv
  python scripts/run_experiments.py --scenario wisdm --k 3 --dtype float
  python scripts/run_experiments.py --list
  python scripts/run_experiments.py --charts-only
"""

import argparse
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from charts import write_all
from experiment import (CPU, CSV_FIELDS, REPEATS, WARMUP, append_row, build, build_profile,
                        configurations, csv_header, csv_path, format_row, idle_power, load_rows, measure,
                        profile, row_key, write_setup)

OPT_SLUGS = {
    "Os": "-Os",
    "O1": "-O1",
    "O2": "-O2",
    "O3": "-O3",
    "Ofast": "-Ofast",
    "O3-novec": "-O3 -fno-tree-vectorize",
    "O3-noinline": "-O3 -fno-inline",
}


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Sweep HAR-kNN variants and plot the results.")
    parser.add_argument("--scenario", choices=("wisdm", "pamap2"))
    parser.add_argument("--k", type=int, choices=(3, 5, 20))
    parser.add_argument("--dtype", choices=("double", "float", "0", "1"))
    parser.add_argument("--opt", nargs="+", choices=list(OPT_SLUGS), help="optimization levels to keep")
    parser.add_argument("--march", nargs="+", type=int, choices=(0, 1), help="keep -march=native off (0) / on (1)")
    parser.add_argument("--lto", nargs="+", type=int, choices=(0, 1), help="keep -flto off (0) / on (1)")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--cpu", type=int, default=CPU, help="logical CPU to pin the program to (a P-core)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel builds")
    parser.add_argument("--settle", type=int, default=60, help="seconds to wait between building and measuring")
    parser.add_argument("--no-profile", dest="profile", action="store_false")
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    parser.add_argument("--out", type=Path, default=csv_path(), help="CSV to append to")
    parser.add_argument("--list", action="store_true", help="print the configurations and exit")
    parser.add_argument("--charts-only", action="store_true")
    return parser.parse_args(argv)


def selected_dtype(value):
    if value in (None,):
        return None
    if value in ("0", "double"):
        return "double"
    return "float"


def selected_configs(args):
    configs = configurations(scenario=args.scenario, k=args.k, dtype=selected_dtype(args.dtype))
    opts = {OPT_SLUGS[slug] for slug in args.opt} if args.opt else None
    return [
        config for config in configs
        if (opts is None or config.opt_level in opts)
        and (args.march is None or int(config.march) in args.march)
        and (args.lto is None or int(config.lto) in args.lto)
    ]


def build_all(configs, jobs):
    """Phase 1: build every timing binary. Returns the configs that built."""
    print(f"build: {len(configs)} binaries, {jobs} at a time", flush=True)
    start = time.time()

    def one(config):
        try:
            build(config)
            return config, None
        except (RuntimeError, OSError) as error:
            return config, str(error).replace("\n", " ")[-500:]

    built, failed = [], []
    with ThreadPoolExecutor(jobs) as pool:
        for index, (config, error) in enumerate(pool.map(one, configs), start=1):
            (failed if error else built).append((config, error))
            if index % 50 == 0 or index == len(configs):
                print(f"  {index}/{len(configs)} built, {len(failed)} failed, {time.time() - start:.0f} s", flush=True)
    return [config for config, _ in built], failed


def profile_all(configs, jobs):
    """Phase 2: gprof each configuration once. Returns {config: error} for the ones that failed."""
    print(f"profile: {len(configs)} configurations", flush=True)

    def one(config):
        try:
            return config, build_profile(config), None
        except (RuntimeError, OSError) as error:
            return config, None, str(error).replace("\n", " ")[-500:]

    errors = {}
    with ThreadPoolExecutor(jobs) as pool:
        built = list(pool.map(one, configs))
    for index, (config, binary, error) in enumerate(built, start=1):
        if error is None:
            try:
                profile(config, binary)
            except (RuntimeError, OSError) as run_error:
                error = str(run_error).replace("\n", " ")[-500:]
        if error:
            errors[config] = error
            print(f"  profile failed: {config.slug}", flush=True)
        if index % 50 == 0 or index == len(built):
            print(f"  {index}/{len(built)} profiled", flush=True)
    return errors


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.charts_only:
        for path in write_all(args.out):
            print(path)
        return 0

    configs = selected_configs(args)
    if args.list:
        for config in configs:
            print(config.slug)
        print(f"{len(configs)} configurations")
        return 0

    if args.out.is_file() and tuple(csv_header(args.out)) != CSV_FIELDS:
        print(f"{args.out} has different columns (an older format); move it away or pass --out", file=sys.stderr)
        return 1
    done = {row_key(row) for row in load_rows(args.out) if row.get("status") != "fail"}
    todo = [config for config in configs if config.key not in done]
    print(f"{len(configs)} configurations, {len(configs) - len(todo)} already in {args.out}, {len(todo)} to do",
          flush=True)
    if not todo:
        return 0

    setup_path = args.out.with_name(args.out.stem + "_setup.txt")
    setup = write_setup(setup_path, args.repeats, args.warmup, args.cpu)
    for line in setup:
        print(f"  {line}")
    if any(line.startswith("on_AC_power: no") for line in setup):
        print("WARNING: the laptop is on battery; energy and time will not be comparable", flush=True)

    built, build_failures = build_all(todo, args.jobs)
    for config, error in build_failures:
        append_row({**_identity(config), "status": "fail", "error": f"build: {error}"}, args.out)

    profile_errors = profile_all(built, args.jobs) if args.profile else {}

    # Let the package cool down and background work started by the builds (e.g. the
    # antivirus scanning the new binaries) finish, then record the idle power.
    print(f"settle: waiting {args.settle} s before measuring", flush=True)
    time.sleep(args.settle)
    pkg_w, cores_w = idle_power()
    idle = f"idle_power_before_measuring: package {pkg_w:.2f} W, cores {cores_w:.2f} W (10 s)"
    print(f"  {idle}", flush=True)
    with setup_path.open("a", encoding="utf-8") as handle:
        handle.write(idle + "\n")

    if args.shuffle:
        random.Random(42).shuffle(built)
    print(f"measure: {len(built)} configurations x (1 warm-up + {args.repeats}) runs on CPU {args.cpu}",
          flush=True)
    start = time.time()
    for index, config in enumerate(built, start=1):
        row = measure(config, repeats=args.repeats, with_profile=False, warmup=args.warmup,
                      cpu=args.cpu, binary=config.binary())
        if config in profile_errors and row["status"] == "ok":
            row["status"] = "profile_fail"
            row["error"] = profile_errors[config]
        append_row(row, args.out)
        eta = (time.time() - start) / index * (len(built) - index)
        print(f"[{index}/{len(built)}] {config.slug}  (eta {eta / 60:.0f} min)", flush=True)
        print(format_row(row), flush=True)
        print(flush=True)

    for path in write_all(args.out):
        print(path)
    return 0


def _identity(config):
    return {
        "scenario": config.scenario, "k": config.k, "dtype": config.dtype, "dtype_code": config.dtype_code,
        "specialized": config.specialized, "sqrt_mode": config.sqrt_mode, "opt_level": config.opt_level,
        "march": int(config.march), "lto": int(config.lto), "opt_flags": config.opt_flags,
    }


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
