"""Profile the HAR-kNN program with Intel VTune and Intel Advisor (checkpoint 1.1).

Usage (PowerShell, Git Bash or Linux):
    python scripts/profile_intel.py [SCENARIO] [K] [DT] [--opt O2] [--all]
                                    [--no-vtune] [--no-advisor] [--interval MS]
                                    [--repeat [--min-time S]]
      SCENARIO, K, DT, --opt, --all: same as profile_gnu.py
      --repeat: run the whole program R times in one process (scripts/repeat_main.c), with
                R chosen so the classification lasts at least S seconds (default 2). The
                fast versions run their loops for only 12-50 ms, too few samples for
                Advisor's 10 ms survey; results go to <config>_rep folders.
                The driver also writes the program's output to a file (the tools give it a slow
                console) and pins the main thread to --cpu (default 12, a P-core).

The program is built with <opt> -g (no -pg/--coverage instrumentation).
Outputs go to results/profiling/<scenario>_k<K>_<type>/:
    vtune_summary.txt     - VTune hotspots summary
    vtune_hotspots.csv    - VTune CPU time per function
    vtune_topdown.txt     - VTune call tree (compare with the gprof call graph)
    advisor_roofline.html - Advisor roofline chart (open in a browser)
    advisor_survey.csv    - Advisor survey: time, GFLOPS, AI per loop/function
Raw results stay in knn/run/<config>/intel/ and can be opened in the GUIs:
    vtune-gui knn/run/<config>/intel/vtune/vtune.vtune
    advisor-gui knn/run/<config>/intel/advisor
Only these files are replaced; results from profile_gnu.py are kept.
"""
import math
import re
import subprocess
from dataclasses import replace

from common import EXE, build, clean, find_tool, parse_args, run, run_to_file, write_program_output

RAW_OUTPUT = "program_output_raw.txt"  # KNN_OUTPUT in repeat_main.c
ONEAPI = ["C:/Program Files (x86)/Intel/oneAPI", "/opt/intel/oneapi"]


def find_intel(name, override):
    return find_tool(name, override, [f"{root}/{name}/latest/bin64/{n}"
                                      for root in ONEAPI for n in (f"{name}.exe", name)])


def run_vtune(vtune, cfg, exe, work, interval, env):
    r = work / "vtune"
    knobs = ["-knob", f"sampling-interval={interval}"] if interval else []
    run_to_file([vtune, "-collect", "hotspots", *knobs, "-r", r, "--", exe],
                work / "vtune_collect.log", cwd=work, env=env)
    run([vtune, "-report", "summary", "-r", r, "-report-output", cfg.out / "vtune_summary.txt"])
    run([vtune, "-report", "hotspots", "-r", r, "-format", "csv", "-csv-delimiter", "comma",
         "-report-output", cfg.out / "vtune_hotspots.csv"])
    run([vtune, "-report", "top-down", "-r", r, "-report-output", cfg.out / "vtune_topdown.txt"])


def pass_times(work, repeat):
    """Classification time of each pass of the first process that ran (with --repeat)."""
    raw = work / RAW_OUTPUT
    found = re.findall(r"Total execution time:\s*([\d.]+)", raw.read_text())
    if len(found) < repeat:
        raise RuntimeError(f"{raw}: {len(found)} passes found, expected {repeat}")
    return [float(t) for t in found[:repeat]]


def run_advisor(advisor, cfg, exe, work, env, interval=None, repeat=1):
    proj = work / "advisor"
    # roofline = survey (time per loop) + tripcounts with FLOP/memory counting (much slower)
    # interval: survey sampling interval in ms (Advisor's default is 10); the fast versions
    # run their loops for only 20-50 ms, so they need a shorter one to get enough samples
    knobs = [f"--interval={interval}"] if interval else []
    run_to_file([advisor, "--collect=roofline", *knobs, f"--project-dir={proj}",
                 f"--search-dir=src:r={cfg.src}", "--", exe],
                work / "advisor_collect.log", cwd=work, env=env)
    extra = ""
    if repeat > 1:
        # the survey runs first, so these are the program's own times under the survey
        times = pass_times(work, repeat)
        extra = (f"main thread pinned to CPU: {env.get('KNN_PIN_CPU', 'no')}\n"
                 f"classification time in the survey, program timer (s): {sum(times):.4f}\n")
    (cfg.out / "advisor_settings.txt").write_text(
        f"opt: {cfg.opt} -g\nversion: {cfg.version}\nsurvey interval (ms): {interval or 'default (10)'}\n"
        f"OMP_NUM_THREADS: {env.get('OMP_NUM_THREADS')}\nrepeat (whole runs per process): {repeat}\n"
        + extra)
    run([advisor, "--report=roofline", f"--project-dir={proj}",
         f"--report-output={cfg.out / 'advisor_roofline.html'}"])
    run([advisor, "--report=survey", f"--project-dir={proj}", "--format=csv",
         f"--report-output={cfg.out / 'advisor_survey.csv'}"])


def repeats_for(exe, work, env, min_time):
    """Time one normal run and return how many runs make at least min_time seconds."""
    raw = work / "timing_run_raw.txt"
    run_to_file([exe], raw, cwd=work, env=env)
    write_program_output(raw, work / "timing_run.txt")
    raw.unlink()
    found = re.search(r"Total execution time:\s*([\d.]+)", (work / "timing_run.txt").read_text())
    if not found:
        raise RuntimeError(f"no execution time in {work / 'timing_run.txt'}")
    seconds = float(found.group(1))
    return max(2, math.ceil(min_time / seconds)), seconds


def profile(cfg, tools, interval, threads, advisor_interval=None, min_time=2.0, cpu=12):
    work = cfg.work / "intel"
    cfg.out.mkdir(parents=True, exist_ok=True)
    clean(cfg.out, [f"{name}_*" for name in tools])
    clean(cfg.work, ["intel"])

    exe = work / EXE
    flags = [*cfg.opt.split(), "-g"]
    build(cfg, exe, flags)
    # main.c uses 16 threads when OMP_NUM_THREADS is unset; only the *omp versions start threads
    env = {"OMP_NUM_THREADS": str(threads)}
    repeat = 1
    if cfg.repeat:
        repeat, seconds = repeats_for(exe, work, env, min_time)
        print(f"== {cfg.name}: one run classifies in {seconds:.4f} s -> {repeat} runs per process")
        build(cfg, exe, flags, repeat=repeat)
        if "omp" not in cfg.version:  # only meaningful for a single thread
            env["KNN_PIN_CPU"] = str(cpu)

    for name, path in tools.items():
        print(f"== {cfg.name}: {name} ({cfg.opt} -g, OMP_NUM_THREADS={threads}, repeat={repeat})")
        (work / RAW_OUTPUT).unlink(missing_ok=True)  # the driver appends to it
        try:
            if name == "vtune":
                run_vtune(path, cfg, exe, work, interval, env)
            else:
                run_advisor(path, cfg, exe, work, env, advisor_interval, repeat)
        except subprocess.CalledProcessError as e:
            # keep going: one tool failing should not lose the other's results
            print(f"   {name} failed (exit {e.returncode}); see {work / f'{name}_collect.log'}")
    print(f"== done -> {cfg.out}", flush=True)


def main():
    def add_arguments(p):
        p.add_argument("--no-vtune", action="store_true")
        p.add_argument("--no-advisor", action="store_true")
        p.add_argument("--vtune", help="path to vtune executable")
        p.add_argument("--advisor", help="path to advisor executable")
        p.add_argument("--interval", type=float,
                       help="VTune sampling interval in ms (default: VTune's, ~10 ms)")
        p.add_argument("--threads", type=int, default=1,
                       help="OMP_NUM_THREADS for the *omp versions (default: 1)")
        p.add_argument("--advisor-interval", type=int,
                       help="Advisor survey sampling interval in ms (default: Advisor's, 10 ms)")
        p.add_argument("--repeat", action="store_true",
                       help="repeat the whole run in one process (results in <config>_rep folders)")
        p.add_argument("--min-time", type=float, default=2.0,
                       help="with --repeat: classification time to reach, in s (default: 2)")

        p.add_argument("--cpu", type=int, default=12,
                       help="with --repeat: logical CPU for the main thread (default: 12, a P-core)")

    configs, args = parse_args("Profile HAR-kNN with Intel VTune and Advisor.", add_arguments)
    if args.repeat:
        configs = [replace(c, repeat=True) for c in configs]

    tools = {}
    for name, skip, override in [("vtune", args.no_vtune, args.vtune),
                                 ("advisor", args.no_advisor, args.advisor)]:
        if skip:
            continue
        path = find_intel(name, override)
        if path:
            tools[name] = path
        else:
            print(f"== {name} not found, skipping (pass --{name} PATH)")
    if not tools:
        return

    for cfg in configs:
        profile(cfg, tools, args.interval, args.threads, args.advisor_interval, args.min_time, args.cpu)


if __name__ == "__main__":
    main()
