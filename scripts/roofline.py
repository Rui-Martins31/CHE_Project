"""Roofline data and figures from the Intel Advisor results (checkpoint 1.1).

Usage (PowerShell, Git Bash or Linux):
    python scripts/roofline.py [SCENARIO] [K] [DT] [--all] [--advisor PATH] [--repeat]
      SCENARIO, K, DT, --all: same as profile_gnu.py / profile_intel.py
      --repeat: read the runs made with profile_intel.py --repeat (<config>_rep folders)

Reads the Advisor projects left by profile_intel.py in knn/run/<config>/intel/advisor
(nothing is re-collected) and the roofs embedded in results/profiling/<config>/advisor_roofline.html.
Outputs:
    results/profiling/<config>/advisor_survey_full.csv - Advisor survey with all columns
    results/roofline.csv                               - FLOP, GFLOPS, AI per hot loop and configuration
    results/roofs.csv                                  - machine roofs measured by Advisor (median and per run)
    results/figures/roofline_<scenario>.svg            - roofline chart per scenario
"""
import csv
import io
import json
import re
import statistics
import subprocess

from common import ROOT, parse_args
from profile_intel import find_intel

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
# loops below this share of the program time are left out of the table and charts
MIN_TIME_PCT = 1.0


def number(text):
    """Advisor prints '< 0.001', '0.398s', '' ...; return a float (0 when empty or tiny)."""
    text = text.strip().rstrip("s")
    if not text or text.startswith("<"):
        return 0.0
    return float(text)


def survey(advisor, cfg):
    """Export the full survey once and return its rows as dicts."""
    dest = cfg.out / "advisor_survey_full.csv"
    proj = cfg.work / "intel" / "advisor"
    if not proj.exists():
        raise FileNotFoundError(f"no Advisor project in {proj}; run profile_intel.py first")
    subprocess.run([str(advisor), "--report=survey", f"--project-dir={proj}", "--format=csv",
                    "--show-all-columns", f"--report-output={dest}"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    text = dest.read_text(encoding="utf-8", errors="replace")
    header = text.index('"ID"')  # skip Advisor's banner lines
    return list(csv.DictReader(io.StringIO(text[header:])))


def roofs(cfg):
    """Roofs embedded in the HTML report: {name: GB/s or GFLOPS}."""
    html = (cfg.out / "advisor_roofline.html").read_text(encoding="utf-8", errors="replace")
    start = html.index('"roofItems":') + len('"roofItems":')
    items, _ = json.JSONDecoder().raw_decode(html[start:])
    return {item["name"]: item["bandwidth"] for item in items}


def loop_kind(name, rows_of_function):
    """Short label: feature loop (inner), training loop (outer) or k-nearest selection."""
    if "select_" in name:
        return "selection"
    if re.search(r"get_\w+_NN|distances_block", name):
        # the inner (feature) loop does almost all the FLOPs of get_*_NN
        top = max(rows_of_function, key=lambda r: number(r["Self GFLOP"]))
        is_inner = top["Function Call Sites and Loops"] == name
        return "distance: feature loop" if is_inner else "distance: training loop"
    return "other"


def program_time(cfg):
    """Classification time (s) by the program's own timer in the same survey run
    (only for profile_intel.py --repeat), or "" when it was not recorded."""
    settings = cfg.out / "advisor_settings.txt"
    found = settings.exists() and re.search(r"program timer \(s\): ([\d.]+)", settings.read_text())
    return float(found.group(1)) if found else ""


def hot_loops(cfg, rows):
    out = []
    classification = program_time(cfg)
    for r in rows:
        name = r["Function Call Sites and Loops"]
        pct = number(r["Self Time Percent"])
        if pct < MIN_TIME_PCT:
            continue
        func = re.search(r"in (\w+) at", name)
        same_function = [x for x in rows if func and f"in {func.group(1)} at" in x["Function Call Sites and Loops"]]
        gflop, mem = number(r["Self GFLOP"]), number(r["Self Memory GB"])
        out.append({
            "scenario": cfg.scenario, "k": cfg.k, "type": cfg.type,
            "version": cfg.version, "opt": cfg.opt,
            "loop": name.strip("[]"), "kind": loop_kind(name, same_function),
            "self_time_s": number(r["Self Time"]), "self_time_pct": round(pct, 1),
            "gflop": gflop, "gflops": number(r["Self GFLOPS"]), "memory_gb": mem,
            "float_ai": round(gflop / mem, 3) if mem else "",
            # check of the sampled time: a kNN loop cannot take longer than the whole
            # classification, and GFLOP / classification time is a lower bound for its GFLOPS
            **({"classification_s": classification,
                "min_gflops": round(gflop / classification, 3)} if classification else {}),
        })
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


ROOFS_SHOWN = [  # (name, style); single-threaded, since the original program is single-threaded
    ("DRAM Bandwidth (single-threaded)", "mem"),
    ("L3 Bandwidth (single-threaded)", "mem"),
    ("L2 Bandwidth (single-threaded)", "mem"),
    ("L1 Bandwidth (single-threaded)", "mem"),
    ("Scalar Add Peak (single-threaded)", "flop"),
    ("DP Vector FMA Peak (single-threaded)", "flop"),
    ("SP Vector FMA Peak (single-threaded)", "flop"),
]
KIND_MARKER = {"distance: feature loop": "o", "distance: training loop": "s", "selection": "^", "other": "x"}
K_COLOR = {3: "#1f77b4", 5: "#ff7f0e", 20: "#2ca02c"}


def plot(scenario, loops, roof_values):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ai = np.logspace(-2, 2, 200)
    peaks = [roof_values[n] for n, s in ROOFS_SHOWN if s == "flop"]
    for name, style in ROOFS_SHOWN:
        v = roof_values[name]
        label = name.replace(" (single-threaded)", "")
        if style == "mem":
            y = np.minimum(v * ai, max(peaks))
            ax.plot(ai, y, color="0.55", lw=1, ls="--")
            ax.text(ai[12], y[12] * 1.15, f"{label} {v:.0f} GB/s", fontsize=7, color="0.35", rotation=27)
        else:
            ax.axhline(v, color="0.3", lw=1)
            ax.text(ai[-1], v * 1.07, f"{label} {v:.1f} GFLOPS", fontsize=7, color="0.25", ha="right")

    for r in loops:
        if not r["float_ai"] or not r["gflops"]:
            continue
        filled = r["type"] == "float"
        ax.scatter(r["float_ai"], r["gflops"], marker=KIND_MARKER[r["kind"]], s=55,
                   facecolors=K_COLOR[r["k"]] if filled else "none", edgecolors=K_COLOR[r["k"]], lw=1.4)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ls="", color="0.2", label=k) for k, m in KIND_MARKER.items() if k != "other"]
    handles += [Line2D([], [], marker="o", ls="", color=c, label=f"K = {k}") for k, c in K_COLOR.items()]
    handles += [Line2D([], [], marker="o", ls="", color="0.2", label="float (filled)"),
                Line2D([], [], marker="o", ls="", mfc="none", color="0.2", label="double (hollow)")]
    ax.legend(handles=handles, fontsize=7, loc="lower right")
    ax.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP/byte)", ylabel="Performance (GFLOPS)",
           title=f"Roofline, original code, {scenario.upper()} (-O2 -g, single thread; median roofs)")
    ax.set_ylim(0.05, max(peaks) * 2)
    ax.grid(True, which="major", color="0.9")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"roofline_{scenario}.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


VERSION_COLOR = {"original": "#7f7f7f", "blocked": "#1f77b4", "simd": "#d62728",
                 "omp": "#2ca02c", "simd_omp": "#9467bd"}
OPT_MARKER = {"-O2": "o", "-O2 -march=native": "s", "-Ofast -march=native -flto": "D"}


def main_loop(cfg_loops):
    """The loop that does most of the FLOPs (the distance loop): one point per version on the chart.
    Not filtered by name: with -flto the distance loop is inlined into main."""
    candidates = [r for r in cfg_loops if r["float_ai"] and r["gflops"]]
    return max(candidates, key=lambda r: r["gflop"]) if candidates else None


def plot_versions(title, points, roof_values, path):
    """Roofline with one point per code version (checkpoint 1.3)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ai = np.logspace(-1.3, 0.7, 200)  # zoomed on the measured points
    peaks = [roof_values[n] for n, s in ROOFS_SHOWN if s == "flop"]
    for name, style in ROOFS_SHOWN:
        v = roof_values[name]
        label = name.replace(" (single-threaded)", "")
        if style == "mem":
            y = np.minimum(v * ai, max(peaks))
            ax.plot(ai, y, color="0.55", lw=1, ls="--")
            at = max(4, int(np.argmax(y > 1.2)))  # inside the axes
            ax.text(ai[at], y[at] * 1.12, f"{label} {v:.0f} GB/s", fontsize=7, color="0.35",
                    rotation=35, rotation_mode="anchor")
        else:
            ax.axhline(v, color="0.3", lw=1)
            ax.text(ai[-1], v * 1.07, f"{label} {v:.1f} GFLOPS", fontsize=7, color="0.25", ha="right")
    for p in points:
        # the original is a larger hollow marker: it often coincides with "blocked"
        original = p["version"] == "original"
        color = VERSION_COLOR.get(p["version"], "k")
        ax.scatter(p["float_ai"], p["gflops"], s=150 if original else 45, marker=OPT_MARKER.get(p["opt"], "x"),
                   facecolors="none" if original else color, edgecolors=color, lw=1.5, zorder=3)
    from matplotlib.lines import Line2D
    versions = list(dict.fromkeys(p["version"] for p in points))
    opts = list(dict.fromkeys(p["opt"] for p in points))
    handles = [Line2D([], [], marker="o", ls="", color=VERSION_COLOR.get(v, "k"), label=v,
                      mfc="none" if v == "original" else None, ms=9 if v == "original" else 6) for v in versions]
    handles += [Line2D([], [], marker=OPT_MARKER.get(o, "x"), ls="", color="0.2", label=o) for o in opts]
    ax.legend(handles=handles, fontsize=7, loc="lower right")
    ax.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP/byte)", ylabel="Performance (GFLOPS)",
           title=title)
    ax.set_ylim(1, max(peaks) * 2)
    ax.set_xlim(ai[0], ai[-1])
    ax.grid(True, which="major", color="0.9")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    def add_arguments(p):
        p.add_argument("--advisor", help="path to advisor executable")
        p.add_argument("--opts", nargs="+", metavar="OPT",
                       help='several flag sets to read (each like --opt), e.g. --opts O2 "Ofast -march=native -flto"')
        p.add_argument("--repeat", action="store_true",
                       help="read the runs made with profile_intel.py --repeat (<config>_rep folders)")

    configs, args = parse_args("Roofline data and charts from Intel Advisor results.", add_arguments)
    from dataclasses import replace
    if args.opts:
        configs = [replace(c, opt="-" + o.lstrip("-")) for c in configs for o in args.opts]
    if args.repeat:
        configs = [replace(c, repeat=True) for c in configs]
    advisor = find_intel("advisor", args.advisor)
    if not advisor:
        raise SystemExit("advisor not found (pass --advisor PATH)")

    loops, per_run, found = [], {}, []
    for cfg in configs:
        print(f"== {cfg.name}")
        try:
            loops += hot_loops(cfg, survey(advisor, cfg))
        except FileNotFoundError as error:
            print(f"   skipped: {error}")
            continue
        per_run[cfg.name] = roofs(cfg)
        found.append(cfg)
    configs = found

    # Advisor re-measures the roofs on every run and they vary with the laptop's power state,
    # so the charts use the median over all runs; the per-run values are kept in roofs.csv
    names = list(next(iter(per_run.values())))
    roof_values = {n: statistics.median(r[n] for r in per_run.values()) for n in names}
    roofs_rows = [{"roof": n, "unit": "GB/s" if "Bandwidth" in n else "GFLOPS",
                   "median": round(roof_values[n], 1),
                   **{run: round(r[n], 1) for run, r in per_run.items()}} for n in names]

    if all(c.version == "original" and c.opt == "-O2" and not c.repeat for c in configs):
        # checkpoint 1.1: the original code only
        write_csv(RESULTS / "roofline.csv", loops)
        write_csv(RESULTS / "roofs.csv", roofs_rows)
        for scenario in sorted({c.scenario for c in configs}):
            print("== figure:", plot(scenario, [r for r in loops if r["scenario"] == scenario], roof_values))
        return

    # checkpoint 1.3: compare versions; separate files, so the checkpoint 1.1 ones are kept
    write_csv(RESULTS / "roofline_versions.csv", loops)
    write_csv(RESULTS / "roofs_versions.csv", roofs_rows)
    for scenario, k, dt in sorted({(c.scenario, c.k, c.dt) for c in configs}):
        points = []
        for cfg in configs:
            if (cfg.scenario, cfg.k, cfg.dt) == (scenario, k, dt):
                point = main_loop([r for r in loops if r["version"] == cfg.version and r["opt"] == cfg.opt
                                   and (r["scenario"], r["k"], r["type"]) == (scenario, k, cfg.type)])
                if point:
                    points.append(point)
        if len(points) < 2:
            continue  # nothing to compare (e.g. only the checkpoint 1.1 profile exists)
        type_name = configs[0].__class__(scenario, k, dt).type
        title = f"Roofline per version, {scenario.upper()} K={k} {type_name} (main distance loop, 1 thread)"
        if args.repeat:
            title += "\nwhole run repeated in one process, pinned to a P-core (Advisor survey)"
        path = FIGURES / f"roofline_versions_{scenario}_k{k}_{type_name}.svg"
        print("== figure:", plot_versions(title, points, roof_values, path))


if __name__ == "__main__":
    main()
