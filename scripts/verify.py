"""Check that the current kNN classifies every instance exactly like the original code.

The reference is the original program (git commit REF_COMMIT), built with its own
Makefile at -O2. Both programs print one "class id: N" line per test instance;
the check compares them line by line. The shipped key-READ1-k*.dat files are also
compared, for information only: the original code itself does not match them
(WISDM: 25/8/12 mismatches for K = 3/5/20; PAMAP2 K = 5: 231).

Examples:
    python scripts/verify.py                                 # all 12 configurations, -O2
    python scripts/verify.py --opt "-Ofast -march=native -flto" --threads 16
    python scripts/verify.py --scenario wisdm --k 3 --dtype float
"""

import argparse
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment import KNN_DIR, ROOT, SCENARIOS, K_VALUES, make_command

REF_COMMIT = "28c8116"  # original code, restored in checkpoint 1.1
REF_OPT = "-O2"
DATA_DIR = ROOT / "data"
WORK_DIR = KNN_DIR / "bin" / "verify"
DTYPES = {"double": 1, "float": 2}
CLASS_PREFIX = "class id:"


def extract_reference(commit):
    """Extract knn/ of `commit` into WORK_DIR/ref-<commit> (once)."""
    target = WORK_DIR / f"ref-{commit}"
    if (target / "knn" / "Makefile").is_file():
        return target / "knn"
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit, "knn/Makefile", "knn/src"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target)
    return target / "knn"


def build(knn_dir, binary, scenario, k, dt, specialized, opt, extra=()):
    binary.parent.mkdir(parents=True, exist_ok=True)
    command = [
        make_command(),
        "comp",
        f"DATA_DIR={DATA_DIR.as_posix()}",
        f"SCENARIO={scenario}",
        f"K={k}",
        f"DT={dt}",
        f"SPECIALIZED={specialized}",
        "USE_SQRT=1",
        "MATH_TYPE=1",
        f"OPT={opt}",
        f"TARGET={binary.as_posix()}",
        *extra,
    ]
    completed = subprocess.run(
        command, cwd=knn_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace",
    )
    if completed.returncode != 0 or not binary.is_file():
        raise RuntimeError(completed.stdout[-4000:] or f"{binary} was not built")


def run_classes(binary, threads=None):
    env = os.environ.copy()
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    completed = subprocess.run(
        [str(binary)], cwd=binary.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", env=env,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout[-2000:])
    return [int(line.split(":")[1]) for line in completed.stdout.splitlines()
            if line.startswith(CLASS_PREFIX)]


def read_key(scenario, k):
    path = DATA_DIR / scenario / f"key-READ1-k{k}.dat"
    if not path.is_file():
        return None
    return [int(v) for v in path.read_text().replace("\n", "").split(",") if v.strip()]


def mismatches(a, b):
    if len(a) != len(b):
        return None
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def reference_classes(ref_dir, commit, scenario, k, dt, specialized):
    """Classes of the original program, cached in WORK_DIR."""
    slug = f"{scenario}_k{k}_dt{dt}_spec{specialized}"
    cache = WORK_DIR / f"ref-{commit}" / f"{slug}.txt"
    if cache.is_file():
        return [int(v) for v in cache.read_text().split()]
    binary = WORK_DIR / f"ref-{commit}" / "bin" / f"{slug}.exe"
    build(ref_dir, binary, scenario, k, dt, specialized, REF_OPT)
    classes = run_classes(binary)
    cache.write_text("\n".join(map(str, classes)) + "\n")
    return classes


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--k", type=int, choices=K_VALUES)
    parser.add_argument("--dtype", choices=tuple(DTYPES))
    parser.add_argument("--specialized", type=int, choices=(0, 1),
                        help="default: 1 for K = 3, 0 otherwise")
    parser.add_argument("--opt", default="-O2",
                        help="flags for the current code (default -O2); a single flag needs the = form: --opt=-O3")
    parser.add_argument("--threads", type=int, help="OMP_NUM_THREADS for the current code")
    parser.add_argument("--make-var", action="append", default=[], metavar="NAME=VALUE",
                        help="extra make variable for the current code, e.g. KNN_BATCH=1")
    parser.add_argument("--ref", default=REF_COMMIT, help=f"reference commit (default {REF_COMMIT})")
    args = parser.parse_args()

    ref_dir = extract_reference(args.ref)
    failed = 0
    total = 0
    print(f"current: {args.opt}  threads={args.threads or 'default'}  {' '.join(args.make_var)}")
    print(f"reference: {args.ref} at {REF_OPT}\n")
    for scenario in ([args.scenario] if args.scenario else SCENARIOS):
        for k in ([args.k] if args.k else K_VALUES):
            for dtype in ([args.dtype] if args.dtype else DTYPES):
                dt = DTYPES[dtype]
                spec = args.specialized if args.specialized is not None else int(k == 3)
                if spec == 1 and k != 3:
                    continue
                name = f"{scenario} K={k} {dtype} spec={spec}"
                total += 1
                try:
                    ref = reference_classes(ref_dir, args.ref, scenario, k, dt, spec)
                    binary = WORK_DIR / "cur" / f"{scenario}_k{k}_dt{dt}_spec{spec}.exe"
                    build(KNN_DIR, binary, scenario, k, dt, spec, args.opt, args.make_var)
                    cur = run_classes(binary, args.threads)
                except RuntimeError as error:
                    failed += 1
                    print(f"ERROR {name}\n{error}")
                    continue

                diff = mismatches(cur, ref)
                key = read_key(scenario, k)
                key_diff = mismatches(cur, key) if key else None
                key_note = "no key" if key is None else (
                    "key length differs" if key_diff is None else f"{len(key_diff)} vs key-READ1")
                if diff is None:
                    failed += 1
                    print(f"FAIL  {name}: {len(cur)} classes, reference has {len(ref)}")
                elif diff:
                    failed += 1
                    shown = ", ".join(f"#{i}: {cur[i]}!={ref[i]}" for i in diff[:5])
                    print(f"FAIL  {name}: {len(diff)} of {len(ref)} differ ({shown})  [{key_note}]")
                else:
                    print(f"PASS  {name}: {len(ref)} classes identical  [{key_note}, info only]")

    print(f"\n{total - failed}/{total} exact")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
