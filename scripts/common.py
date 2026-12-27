"""Shared configuration for the profiling scripts (checkpoint 1.1).

Holds what profile_gnu.py and profile_intel.py must agree on: the source
files, the compile-time defines (same as knn/Makefile with READ=4) and the
output folders, so both scripts always profile the same program.
"""
import argparse
import itertools
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "knn" / "src"
SRCS = ["knn.c", "utils.c", "timer.c", "io.c", "features.c", "main.c"]
REPEAT_MAIN = ROOT / "scripts" / "repeat_main.c"  # profiling driver, see build()
IS_WINDOWS = os.name == "nt"
EXE = "harknn.exe" if IS_WINDOWS else "harknn"

# scenario -> (NUM_FEATURES, SCENARIO_FEATURES)
SCENARIOS = {"wisdm": (43, 1), "pamap2": (90, 2)}
ALL_K = [3, 5, 20]
TYPES = {1: "double", 2: "float"}


# Code versions (checkpoint 1.3). "original" is the professor's code, taken from git so the
# checkpoint 1.1 profiles can be reproduced; the others build the current knn/src with these defines.
REF_COMMIT = "28c8116"
VERSIONS = {
    "original": None,
    "blocked": {"KNN_SIMD": 0, "KNN_OMP_THREADS": 0},   # fused top-k over blocks, serial
    "simd": {"KNN_SIMD": 1, "KNN_OMP_THREADS": 0},      # + transposed training set and omp simd
    "omp": {"KNN_SIMD": 0, "KNN_OMP_THREADS": 1},       # per-instance OpenMP threads
    "simd_omp": {"KNN_SIMD": 1, "KNN_OMP_THREADS": 1},
}


def original_src():
    """knn/src of REF_COMMIT, extracted once under knn/run/ref-<commit>."""
    import io
    import tarfile
    target = ROOT / "knn" / "run" / f"ref-{REF_COMMIT}"
    if not (target / "knn" / "src" / "knn.c").is_file():
        archive = subprocess.run(["git", "archive", "--format=tar", REF_COMMIT, "knn/src"],
                                 cwd=ROOT, stdout=subprocess.PIPE, check=True).stdout
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(target)
    return target / "knn" / "src"


@dataclass
class Config:
    scenario: str
    k: int
    dt: int
    opt: str = "-O2"
    specialized: int = 1
    use_sqrt: int = 1
    version: str = "original"
    # profiled with the whole run repeated R times in one process (scripts/repeat_main.c);
    # kept in separate "_rep" folders. R itself is chosen by profile_intel.py.
    repeat: bool = False

    @property
    def type(self):
        return TYPES[self.dt]

    @property
    def src(self):
        return original_src() if self.version == "original" else SRC

    @property
    def opt_tag(self):
        return "".join(c for c in self.opt.replace(" ", "_") if c.isalnum() or c == "_").strip("_")

    @property
    def name(self):
        # the original at -O2 keeps the checkpoint 1.1 folder names
        name = f"{self.scenario}_k{self.k}_{self.type}"
        if self.version != "original":
            name += f"_{self.version}"
        if self.opt != "-O2":
            name += f"_{self.opt_tag}"
        if self.repeat:
            name += "_rep"
        return name

    @property
    def out(self):
        """Results kept for the report."""
        return ROOT / "results" / "profiling" / self.name

    @property
    def work(self):
        """Build products and raw tool data."""
        return ROOT / "knn" / "run" / self.name

    def defs(self):
        num_features, scenario_features = SCENARIOS[self.scenario]
        data = ROOT / "data" / self.scenario
        # as_posix(): forward slashes work on Windows and need no escaping in a C string
        return [
            f"-I{data}", "-Wall", "-Wextra", "-std=gnu99",
            f"-DK={self.k}", f"-DDT={self.dt}", f"-DSPECIALIZED={self.specialized}",
            "-DMATH_TYPE=1", "-DDIST_METHOD=1", f"-DUSE_SQRT={self.use_sqrt}",
            f"-DNUM_FEATURES={num_features}", f"-DSCENARIO_FEATURES={scenario_features}",
            "-DREAD=4", "-DDIMEM=0", "-DVERIFY=0", "-DSTREAMING=1", "-DNORMALIZE=1",
            f'-DTRAIN_PATH="{(data / "train2_norm.dat").as_posix()}"',
            f'-DTEST_PATH="{(data / "test2_notnorm.dat").as_posix()}"',
            *(f"-D{key}={value}" for key, value in (VERSIONS[self.version] or {}).items()),
        ]


def parse_args(description, add_arguments=None):
    """Parse the common command line; returns (list of Config, args)."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("scenario", nargs="?", default="wisdm", choices=SCENARIOS)
    p.add_argument("k", nargs="?", type=int, default=3)
    p.add_argument("dt", nargs="?", type=int, default=1, choices=TYPES,
                   help="1 = double, 2 = float (default: 1)")
    p.add_argument("--all", action="store_true",
                   help=f"run every configuration: {list(SCENARIOS)} x k={ALL_K} x {list(TYPES.values())}")
    p.add_argument("--opt", default="O2",
                   help='optimization flags without the first dash, e.g. O2 or "Ofast -march=native -flto" (default: O2)')
    p.add_argument("--specialized", type=int, default=1)
    p.add_argument("--use-sqrt", type=int, default=1)
    p.add_argument("--version", action="append", choices=VERSIONS,
                   help="code version (repeatable; default: original, the professor's code from git)")
    if add_arguments:
        add_arguments(p)
    args = p.parse_args()

    opt = "-" + args.opt.lstrip("-")
    combos = (itertools.product(SCENARIOS, ALL_K, TYPES) if args.all
              else [(args.scenario, args.k, args.dt)])
    versions = args.version or ["original"]
    configs = [Config(s, k, dt, opt, args.specialized, args.use_sqrt, v)
               for s, k, dt in combos for v in versions]
    return configs, args


def run(cmd, cwd=None, stdout=None, env=None):
    """Run a command (list of args, no shell); raise if it fails. env: extra variables."""
    full_env = {**os.environ, **env} if env else None
    subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=stdout, check=True, env=full_env)


def run_to_file(cmd, path, cwd=None, env=None):
    with open(path, "w") as f:
        run(cmd, cwd=cwd, stdout=f, env=env)


# def build(cfg, exe, flags):
#     """Compile all sources into exe with the given extra flags."""
#     exe.parent.mkdir(parents=True, exist_ok=True)
#     run(["gcc", *flags, *cfg.defs(), *SRCS, "-o", exe, "-lm"], cwd=SRC)

def build(cfg, exe, flags, repeat=1):
    """Compile all sources into exe with the given extra flags.
    repeat > 1: profiling only; scripts/repeat_main.c runs the unchanged program that many
    times in one process (main() in main.c is renamed knn_main)."""
    exe.parent.mkdir(parents=True, exist_ok=True)
    # -no-pie disables ASLR relocation so binary instrumentation engines don't lose addresses
    # -Wl,--export-all-symbols forces function/loop symbol visibility in the PE binary header
    windows_flags = ["-no-pie", "-Wl,--export-all-symbols"] if IS_WINDOWS else []
    driver = ["-Dmain=knn_main", f"-DKNN_REPEAT={repeat}", REPEAT_MAIN] if repeat > 1 else []
    # -fopenmp: the current main.c/knn.c use OpenMP (no effect on the original code)
    run(["gcc", *flags, "-fopenmp", *windows_flags, *cfg.defs(), *SRCS, *driver, "-o", exe, "-lm"],
        cwd=cfg.src)


def clean(folder, patterns):
    """Delete only the files/folders matching patterns (leave the other tools' results)."""
    for pattern in patterns:
        for path in folder.glob(pattern):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def find_tool(name, override=None, fallbacks=()):
    """Return the path of a tool: explicit override, then PATH, then known install folders."""
    if override:
        return Path(override) if Path(override).exists() else None
    found = shutil.which(name)
    if found:
        return Path(found)
    for f in fallbacks:
        if Path(f).exists():
            return Path(f)
    return None


def write_program_output(raw, dest):
    """Copy the program's stdout without the per-instance 'class id' lines."""
    lines = Path(raw).read_text().splitlines(keepends=True)
    Path(dest).write_text("".join(l for l in lines if not l.startswith("class id")))


def print_highlights(program_output):
    for line in Path(program_output).read_text().splitlines():
        if "accuracy" in line or "time" in line:
            print("  " + line)
