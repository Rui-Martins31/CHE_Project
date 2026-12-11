"""One HAR-kNN configuration: build it, measure it, profile it.

`run_config.py` calls `measure` for a single configuration.
`run_experiments.py` builds every configuration first, profiles them, and
then calls `measure` for each one in shuffled order.

Each measurement runs the binary through scripts/measure.ps1: 1 warm-up run
plus `repeats` runs, pinned to one P-core, reading time from the program's
own timer and energy from the RAPL counters (Windows "Energy Meter"). The
CSV row keeps the median of every metric and the per-run times and energies.
"""

import csv
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNN_DIR = ROOT / "knn"
RESULTS_DIR = ROOT / "results"
PROFILE_DIR = RESULTS_DIR / "profiles"
BIN_DIR = KNN_DIR / "bin" / "exp"     # one timing binary per configuration
PROF_BIN_DIR = KNN_DIR / "bin" / "prof"
MEASURE_PS1 = ROOT / "scripts" / "measure.ps1"

SCENARIOS = ("wisdm", "pamap2")
K_VALUES = (3, 5, 20)
# Professor note: D={0,1} => {double, float}. The Makefile uses DT=1/2.
DTYPES = (("double", 0, 1), ("float", 1, 2))
SQRT_MODES = ("sqrt", "sqrtf", "none")
OPT_LEVELS = (
    "-Os",
    "-O1",
    "-O2",
    "-O3",
    "-Ofast",
    "-O3 -fno-tree-vectorize",
    "-O3 -fno-inline",
)

REPEATS = 10
WARMUP = 1
CPU = 12          # logical CPU for the program: a P-core (P-cores are 0, 1, 10-13 on the Core Ultra 7 265H)
MARKER = "kNN done."
TIME_RE = re.compile(r"Total execution time:\s+([0-9.]+) s")
ACCURACY_RE = re.compile(r"kNN: accuracy = ([0-9.]+) %")
WRONG_RE = re.compile(r"kNN: number of classifications wrong = (\d+)")
RIGHT_RE = re.compile(r"kNN: number of classifications right = (\d+)")

CSV_FIELDS = (
    "scenario",
    "k",
    "dtype",
    "dtype_code",
    "specialized",
    "sqrt_mode",
    "opt_level",
    "march",
    "lto",
    "opt_flags",
    "status",
    "accuracy_pct",
    "wrong",
    "right",
    # kNN phase (the timed loop in main.c), medians of the runs
    "time_median_s",
    "energy_median_J",
    "cores_energy_median_J",
    "power_median_W",
    "freq_median_MHz",
    # whole process (includes reading the .dat files)
    "wall_median_s",
    "process_energy_median_J",
    # per-run values, ";"-separated
    "times_s",
    "energies_J",
    "freqs_MHz",
    "repeats",
    "cpu",
    "hotspot_1",
    "hotspot_1_pct",
    "hotspot_2",
    "hotspot_2_pct",
    "hotspot_3",
    "hotspot_3_pct",
    "hotspot_4",
    "hotspot_4_pct",
    "hotspot_5",
    "hotspot_5_pct",
    "error",
)
KEY_FIELDS = ("scenario", "k", "dtype", "specialized", "sqrt_mode", "opt_level", "march", "lto")


@dataclass(frozen=True)
class Config:
    scenario: str
    k: int
    dtype: str
    dtype_code: int
    dt: int
    specialized: int
    sqrt_mode: str
    opt_level: str
    march: bool = False
    lto: bool = False

    @property
    def use_sqrt(self):
        return 0 if self.sqrt_mode == "none" else 1

    @property
    def math_type(self):
        # MATH_TYPE=1 picks sqrt for double and sqrtf for float.
        return 1

    @property
    def opt_flags(self):
        flags = [self.opt_level]
        if self.march:
            flags.append("-march=native")
        if self.lto:
            flags.append("-flto")
        return " ".join(flags)

    @property
    def slug(self):
        opt = self.opt_level.lstrip("-").replace(" ", "_")
        parts = [
            self.scenario,
            f"k{self.k}",
            self.dtype,
            f"spec{self.specialized}",
            self.sqrt_mode,
            opt,
        ]
        if self.march:
            parts.append("native")
        if self.lto:
            parts.append("lto")
        return "_".join(parts)

    @property
    def key(self):
        return (self.scenario, str(self.k), self.dtype, str(self.specialized), self.sqrt_mode,
                self.opt_level, str(int(self.march)), str(int(self.lto)))

    def binary(self):
        return BIN_DIR / f"{self.slug}.exe"


def row_key(row):
    return tuple(str(row[field]) for field in KEY_FIELDS)


def rejection_reason(k, specialized, dtype, sqrt_mode):
    """Combinations the provided sources do not implement.

    specialized=1 is compiled only for K=3. With MATH_TYPE=1, sqrt() is
    used for double and sqrtf() for float, so the other pairing never
    changes which call is emitted.
    """
    if specialized == 1 and k != 3:
        return "specialized=1 exists only for K=3"
    if sqrt_mode == "sqrt" and dtype != "double":
        return "sqrt() is used only for double; float uses sqrtf()"
    if sqrt_mode == "sqrtf" and dtype != "float":
        return "sqrtf() is used only for float; double uses sqrt()"
    return None


def sqrt_modes_for(dtype):
    if dtype == "double":
        return ("sqrt", "none")
    return ("sqrtf", "none")


def configurations(scenario=None, k=None, dtype=None):
    scenarios = (scenario,) if scenario else SCENARIOS
    ks = (k,) if k is not None else K_VALUES
    dtypes = [item for item in DTYPES if dtype is None or item[0] == dtype]
    for scenario_name in scenarios:
        for k_value in ks:
            specialized_values = (0, 1) if k_value == 3 else (0,)
            for specialized in specialized_values:
                for dtype_name, dtype_code, dt in dtypes:
                    for sqrt_mode in sqrt_modes_for(dtype_name):
                        for opt_level in OPT_LEVELS:
                            for march in (False, True):
                                for lto in (False, True):
                                    yield Config(
                                        scenario_name,
                                        k_value,
                                        dtype_name,
                                        dtype_code,
                                        dt,
                                        specialized,
                                        sqrt_mode,
                                        opt_level,
                                        march,
                                        lto,
                                    )


def make_command():
    for name in ("make", "mingw32-make"):
        if shutil.which(name):
            return name
    raise RuntimeError("make not found (on Windows install MinGW make: mingw32-make)")


def _make(target, config, binary):
    binary.parent.mkdir(parents=True, exist_ok=True)
    command = [
        make_command(),
        target,
        f"SCENARIO={config.scenario}",
        f"K={config.k}",
        f"DT={config.dt}",
        f"SPECIALIZED={config.specialized}",
        f"USE_SQRT={config.use_sqrt}",
        f"MATH_TYPE={config.math_type}",
        f"OPT={config.opt_flags}",
        f"TARGET={binary.as_posix()}",
    ]
    completed = subprocess.run(
        command,
        cwd=KNN_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    if completed.returncode != 0 or not binary.is_file():
        raise RuntimeError(completed.stdout[-4000:] or f"{binary} was not built")
    return binary


def build(config):
    """Build the timing binary of `config` (knn/bin/exp/<slug>.exe)."""
    return _make("comp", config, config.binary())


def build_profile(config):
    return _make("comprofiling", config, PROF_BIN_DIR / f"{config.slug}.exe")


def top_hotspots(gprof_text, count=5):
    lines = gprof_text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if "name" in line and "time" in line:
            start = index + 1
            break
    if start is None:
        return []
    found = []
    for line in lines[start:]:
        if not line.strip():
            break
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            percent = float(parts[0])
        except ValueError:
            continue
        found.append((parts[-1], percent))
        if len(found) == count:
            break
    return found


def profile_path(config):
    return PROFILE_DIR / f"{config.slug}.txt"


def profile(config, binary=None):
    """Run the -pg build once and keep gprof's flat profile in results/profiles/."""
    binary = binary or build_profile(config)
    run_dir = KNN_DIR / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    gmon = run_dir / "gmon.out"
    if gmon.exists():
        gmon.unlink()
    completed = subprocess.run(
        [str(binary.resolve())],
        cwd=run_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout[-4000:])
    gprof = subprocess.run(
        ["gprof", "-b", "-p", str(binary.resolve())],
        cwd=run_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    if gprof.returncode != 0:
        raise RuntimeError(gprof.stdout[-4000:])
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    profile_path(config).write_text(gprof.stdout, encoding="utf-8")
    binary.unlink(missing_ok=True)
    return top_hotspots(gprof.stdout)


def saved_hotspots(config):
    path = profile_path(config)
    if not path.is_file():
        return []
    return top_hotspots(path.read_text(encoding="utf-8"))


def run_measure_ps1(binary, repeats=REPEATS, warmup=WARMUP, cpu=CPU):
    """Run `binary` through measure.ps1 and return one dict of floats per run."""
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = Path(tmp) / "runs.csv"
        command = [
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(MEASURE_PS1),
            "-Exe", str(binary),
            "-Reps", str(repeats),
            "-Warmup", str(warmup),
            "-Cpu", str(cpu),
            "-WorkDir", str(KNN_DIR),
            "-OutCsv", str(out_csv),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, errors="replace")
        if completed.returncode != 0 or not out_csv.is_file():
            raise RuntimeError("measure.ps1 failed: " + (completed.stdout + completed.stderr)[-4000:])
        with out_csv.open(newline="", encoding="utf-8-sig") as handle:
            runs = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    if not runs:
        raise RuntimeError("measure.ps1 wrote no runs")
    crashed = [run for run in runs if run["exit_code"] != 0]
    if crashed:
        raise RuntimeError(f"program crashed (exit code {int(crashed[0]['exit_code'])})")
    return runs


def _median(values):
    usable = [value for value in values if value is not None and value == value]  # drop NaN
    if not usable:
        return None
    return statistics.median(usable)


def _join(values):
    return ";".join("" if value is None else f"{value:.6g}" for value in values)


def measure(config, repeats=REPEATS, with_profile=True, warmup=WARMUP, cpu=CPU, binary=None):
    """Measure `config` (building it first unless `binary` is given) and return a CSV row.

    with_profile=True builds the -pg version and runs gprof after the measurement;
    with_profile=False reads the hotspots from an earlier profile, if there is one.
    """
    row = {
        "scenario": config.scenario,
        "k": config.k,
        "dtype": config.dtype,
        "dtype_code": config.dtype_code,
        "specialized": config.specialized,
        "sqrt_mode": config.sqrt_mode,
        "opt_level": config.opt_level,
        "march": int(config.march),
        "lto": int(config.lto),
        "opt_flags": config.opt_flags,
        "status": "ok",
        "repeats": repeats,
        "cpu": cpu,
        "error": "",
    }
    try:
        binary = binary or build(config)
        runs = run_measure_ps1(binary, repeats=repeats, warmup=warmup, cpu=cpu)
    except (RuntimeError, OSError) as error:
        row["status"] = "fail"
        row["error"] = str(error).replace("\n", " ")[-500:]
        return row

    wrong = {run["wrong"] for run in runs}
    if len(wrong) != 1 or any(value != value for value in wrong):
        row["status"] = "fail"
        row["error"] = f"classifications differ between runs or are missing: {sorted(wrong)}"
        return row

    row["accuracy_pct"] = runs[0]["accuracy"]
    row["wrong"] = int(runs[0]["wrong"])
    row["right"] = int(runs[0]["right"])
    row["time_median_s"] = _median([run["knn_s"] for run in runs])
    row["energy_median_J"] = _median([run["knn_pkg_J"] for run in runs])
    row["cores_energy_median_J"] = _median([run["knn_cores_J"] for run in runs])
    row["power_median_W"] = _median([run["knn_pkg_W"] for run in runs])
    row["freq_median_MHz"] = _median([run["knn_freq_MHz"] for run in runs])
    row["wall_median_s"] = _median([run["wall_s"] for run in runs])
    row["process_energy_median_J"] = _median([run["pkg_J"] for run in runs])
    row["times_s"] = _join([run["knn_s"] for run in runs])
    row["energies_J"] = _join([run["knn_pkg_J"] for run in runs])
    row["freqs_MHz"] = _join([run["knn_freq_MHz"] for run in runs])

    try:
        hotspots = profile(config) if with_profile else saved_hotspots(config)
    except (RuntimeError, OSError) as error:
        hotspots = []
        row["status"] = "profile_fail"
        row["error"] = str(error).replace("\n", " ")[-500:]
    for index, (name, percent) in enumerate(hotspots, start=1):
        row[f"hotspot_{index}"] = name
        row[f"hotspot_{index}_pct"] = percent
    return row


def _round(value, digits):
    return "?" if value is None else round(value, digits)


def format_row(row):
    lines = [
        f"{row['scenario']}  K={row['k']}  {row['dtype']}  "
        f"specialized={row['specialized']}  sqrt={row['sqrt_mode']}",
        f"gcc: {row['opt_flags']}",
        f"status: {row['status']}",
    ]
    if row.get("accuracy_pct") not in (None, ""):
        lines.append(
            f"accuracy: {row['accuracy_pct']}%  "
            f"wrong={row['wrong']}  right={row['right']}"
        )
        lines.append(
            f"median kNN: {row['time_median_s']} s, {_round(row['energy_median_J'], 3)} J, "
            f"{_round(row['power_median_W'], 2)} W, {_round(row['freq_median_MHz'], 0)} MHz"
        )
        lines.append(f"runs (s): {row['times_s']}")
        hotspots = []
        for index in range(1, 6):
            name = row.get(f"hotspot_{index}")
            if name:
                hotspots.append(f"{name} ({row.get(f'hotspot_{index}_pct')}%)")
        if hotspots:
            lines.append("top functions: " + ", ".join(hotspots))
    if row.get("error"):
        lines.append(row["error"])
    return "\n".join(lines)


def csv_path():
    return RESULTS_DIR / "experiments.csv"


def load_rows(path=None):
    path = Path(path) if path else csv_path()
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def csv_header(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle), [])


def append_row(row, path=None):
    path = Path(path) if path else csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                field: "" if row.get(field) is None else row.get(field, "")
                for field in CSV_FIELDS
            }
        )


# ---------------------------------------------------------------- setup record
def _command_output(command):
    try:
        completed = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=60)
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _powershell(script):
    return _command_output(["powershell", "-NoProfile", "-Command", script])


POWER_MODES = {  # Windows 11 power mode overlay (Settings > Power > Power mode)
    "00000000-0000-0000-0000-000000000000": "Balanced",
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best performance",
    "ded574b5-45a0-4f42-8737-46345c09c238": "Best power efficiency",
}


def write_setup(path, repeats, warmup, cpu):
    """Record the machine, toolchain and settings of this run next to the CSV."""
    cpu_name = _powershell("(Get-CimInstance Win32_Processor).Name")
    ram = _powershell("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)")
    model = _powershell("$c = Get-CimInstance Win32_ComputerSystem; \"$($c.Manufacturer) $($c.Model)\"")
    os_name = _powershell("$o = Get-CimInstance Win32_OperatingSystem; \"$($o.Caption) build $($o.BuildNumber)\"")
    scheme = _command_output(["powercfg", "/getactivescheme"])
    overlay = _powershell(
        "(Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Power\\User\\PowerSchemes')"
        ".ActiveOverlayAcPowerScheme")
    battery = _powershell("(Get-CimInstance Win32_Battery).BatteryStatus")
    gcc = _command_output(["gcc", "--version"]).splitlines()
    lines = [
        f"date: {datetime.now().isoformat(timespec='seconds')}",
        f"machine: {model}",
        f"cpu: {cpu_name} ({os.cpu_count()} logical CPUs)",
        f"ram_GB: {ram}",
        f"os: {os_name} ({platform.version()})",
        f"power_scheme: {scheme}",
        f"power_mode_on_AC: {POWER_MODES.get(overlay, overlay or 'unknown')}",
        f"on_AC_power: {'yes' if battery == '2' else 'no' if battery else 'unknown (no battery)'}"
        f" (Win32_Battery.BatteryStatus={battery})",
        f"gcc: {gcc[0] if gcc else 'not found'}",
        f"make: {make_command()}",
        f"pinned_cpu: {cpu}",
        f"warmup_runs: {warmup}",
        f"repeats: {repeats}",
        "energy: RAPL through Windows 'Energy Meter' counters (RAPL_Package0_PKG, RAPL_Package0_PP0), "
        "kNN window [end - kNN time, end]",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def idle_power(seconds=10):
    """Average package and core power (W) over `seconds` with nothing running, from the RAPL counters."""
    script = (
        "$p = New-Object Diagnostics.PerformanceCounter('Energy Meter','Energy','RAPL_Package0_PKG');"
        "$c = New-Object Diagnostics.PerformanceCounter('Energy Meter','Energy','RAPL_Package0_PP0');"
        "$p0 = $p.RawValue; $c0 = $c.RawValue; $sw = [Diagnostics.Stopwatch]::StartNew();"
        f"Start-Sleep -Seconds {seconds};"
        "$p1 = $p.RawValue; $c1 = $c.RawValue; $t = $sw.Elapsed.TotalSeconds;"
        "'{0} {1}' -f (($p1-$p0)*3.6e-9/$t), (($c1-$c0)*3.6e-9/$t)"
    )
    output = _powershell(script).replace(",", ".").split()
    try:
        return float(output[0]), float(output[1])
    except (IndexError, ValueError):
        return math.nan, math.nan
