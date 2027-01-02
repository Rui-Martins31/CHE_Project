# Tasks

Checklist of the project steps from the statement ([docs/Project-kNN-M.EIC-CHE-2026-27.pdf](docs/Project-kNN-M.EIC-CHE-2026-27.pdf)) and, from checkpoint 2 onwards, the low-precision formats request ([docs/low-precision-requirements.md](docs/low-precision-requirements.md)).
Mark a task as done by changing `- [ ]` to `- [x]`.

Rules that apply to every step:

- The double and float versions must stay **exact**: classifications must match the original code (check against `key-READ1-k*.dat`).
  The low-precision versions (FP16, BF16, FP8, FP4) are not exact: report their accuracy and their agreement with the double version instead.
- Streaming scenario: instances to classify arrive one at a time.
- Report the important experiments even when they do not improve time, power or energy.

## Setup

- [x] Reorganize the repository layout (`knn/`, `data/`, `docs/`, `scripts/`, `results/`)
- [x] Makefile finds datasets in `../data` (no `JBSPATH` needed)
- [x] Document where to get the datasets ([README.md](README.md))
- [x] Script to run gprof and gcov ([scripts/profile_gnu.py](scripts/profile_gnu.py))
- [x] Script to run VTune and Advisor ([scripts/profile_intel.py](scripts/profile_intel.py))

## Checkpoint 1: multicore CPU (PC/desktop/laptop)

Use both scenarios: WISDM and PAMAP2 (K = 3, 5, 20; float and double).

### 1.1 Profile the original program

- [x] gprof: flat profile and call counts, 12 configurations ([results/README.md](results/README.md))
- [x] gcov: line execution counts, 12 configurations ([results/README.md](results/README.md))
- [x] Identify the hotspots (distance loop in `get_*_NN`; `select_k_nearest` for large k)
- [x] Call graph (text version in [results/README.md](results/README.md))
- [x] Intel VTune: hotspots analysis (compare with gprof) ([results/README.md](results/README.md))
- [x] Intel Advisor: roofline of the original code ([results/README.md](results/README.md#roofline-with-intel-advisor-checkpoint-11), [scripts/roofline.py](scripts/roofline.py))
- [x] Call graph as a figure for the report, decorated with calls and % time ([SVG](results/figures/call_graph_wisdm_k3_float.svg), [DOT source](results/figures/call_graph_wisdm_k3_float.dot))
- [x] Draw the task graph, decorated with data sizes and dependencies ([SVG](results/figures/task_graph_knn.svg), [DOT source](results/figures/task_graph_knn.dot))
- [x] Select and justify the code regions to migrate to a hardware accelerator ([results/README.md](results/README.md#code-regions-to-migrate-to-a-hardware-accelerator-checkpoint-11))

### 1.2 Characterize code versions with gcc flags

- [x] Describe the experimental setup (CPU, RAM, OS, gcc version, power measurement tool) ([results/README.md](results/README.md#experimental-setup))
- [x] Choose the gcc flag sets to compare: 7 levels (`-Os`, `-O1`, `-O2`, `-O3`, `-Ofast`, `-O3 -fno-tree-vectorize`, `-O3 -fno-inline`) × with/without `-march=native` × with/without `-flto` ([scripts/experiment.py](scripts/experiment.py))
- [x] Choose the code variants to compare: `K`, `DT`, `SPECIALIZED` (K = 3 only), with or without the square root ([scripts/experiment.py](scripts/experiment.py))
- [x] Measure execution time for each version
- [x] Measure power dissipation for each version
- [x] Measure energy consumption for each version
- [x] Compute the gains over the original code and plot them ([scripts/charts.py](scripts/charts.py))

### 1.3 Improve CPU performance

- [x] Code transformations in `knn_classifyinstance` (and helpers, if useful): fused top-k kept; local query copy and squared distance tried and reverted ([results/optimizations.csv](results/optimizations.csv))
- [x] Parallelization with OpenMP: per-instance threads (`KNN_OMP_THREADS`) do not pay off with MinGW libgomp on Windows (negative result, measured); OpenMP SIMD (`KNN_SIMD`) is 2.8-3.5× faster than the original at `-O2`, no gain at `-Ofast`. The fastest final version (`blocked`, `-Ofast`) uses neither: say so in the report (details under Final deliverables)
- [x] Verify results stay exact after each change ([scripts/verify.py](scripts/verify.py): compares every instance's class with the original code; re-run it after each new version)
- [x] Use VTune and Advisor on each new version (`python scripts/profile_intel.py wisdm 3 2 --version simd --opt "Ofast -march=native -flto"`; versions: original, blocked, simd, omp, simd_omp; results in `results/profiling/<config>_<version>[_<flags>]/`). Done 2026-12-12 for WISDM K = 3 float, PAMAP2 K = 3 float and double: blocked/simd at `-O2`, original/simd at `-O2 -march=native`, original/blocked/simd at `-Ofast -march=native -flto` (the original at `-O2` is the checkpoint 1.1 profile).
  - VTune: in the fast versions the per-instance `printf` ("class id:") shows a large share, but removing it (scratch test) changes the measured kNN time only within noise, so it is not a real bottleneck outside VTune.
  - Why `-march=native` slows down `-O2` 1.5-2×: `-mfma` alone reproduces it (WISDM K = 3 float, original: 0.36 → 0.61 s). gcc contracts `distance += diff*diff` into a scalar FMA, and the loop is one dependency chain on `distance`: FMA latency (≈4 cycles) is longer than FP add latency (≈2 cycles on these P-cores). `-ffp-contract=off` recovers part of it (0.50 s); the rest of the gap is not investigated.
- [x] Show the position of each version in the Roofline model (done 2026-12-27, results in [results/README.md](results/README.md#roofline-of-the-code-versions-checkpoint-13); `python scripts/roofline.py --all --repeat --version original --version blocked --version simd --opts O2 "O2 -march=native" "Ofast -march=native -flto"` → `results/figures/roofline_versions_*.svg`, `results/roofline_versions.csv`, `results/roofs_versions.csv`; the checkpoint 1.1 files are left as they are)
  - Problem (solved, see "Cause found and fixed" below): Advisor's time per loop is sampled, and the fast versions run the loop for only 20-50 ms, so several GFLOPS values are impossible (e.g. 126 GFLOPS for a double loop, above the 71 GFLOPS single-thread DP peak; > 1000 GB/s, above L1). The FLOP and byte counts (x axis) are exact; the y axis needs another time source. The guide asks to "use Intel VTune and Intel Advisor to help you (e.g., verify the positions in the Roofline model of the subsequent versions)", so the positions should come from Advisor itself, not from our own timings.
    - Tried: a shorter Advisor sampling interval (`profile_intel.py --advisor-interval 1`, default 10 ms). Not enough: three survey runs of the same binary (WISDM K = 3 float, blocked, `-Ofast`) gave a distance loop time of 0.026/0.045/0.030 s at 1 ms and 0.062/0.028/0.036 s at 10 ms (measured kNN time: 0.053 s).
    - Why the points are impossible (evidence for the report): Advisor's x axis (FLOP and bytes) is counted, but the loop time on the y axis is sampled (one sample every 10 ms). The committed points give the loop 1/2 to 1/8 of its real time. FLOP / measured kNN time is a lower bound for the loop's GFLOPS:

      | Config, version | FLOP | Advisor loop time | Advisor GFLOPS | Measured kNN time | FLOP / measured time | Roof |
      |---|---|---|---|---|---|---|
      | PAMAP2 float, blocked `-Ofast` | 1.715 G | 0.012 s | 144.5 | 0.025 s | ≥ 68 | 142 (SP FMA) |
      | PAMAP2 double, blocked `-Ofast` | 1.646 G | 0.013 s | 126.5 | 0.098 s | ≥ 17 | 71 (DP FMA) |
      | WISDM float, simd `-O2` | 3.011 G | 0.024 s | 123.3 | 0.104 s | ≥ 29 | 142 (SP FMA) |

    - Tried (2026-12-22): run the whole program R times in one process under Advisor, so the classification lasts at least 2 s and the loop gets about 70-100 samples instead of 1-5. Advisor still computes the roofline itself (FLOP and time both scale with R). **Result: more samples, but the time is still wrong.** Advisor's survey time for this loop is distorted by the tool itself, not only by the sample count.
      - Profiling-only driver [scripts/repeat_main.c](scripts/repeat_main.c): `main` calls the program's `main` (renamed `knn_main` with `-Dmain=knn_main`) `KNN_REPEAT` times. No file in `knn/src` changes, so it also works for the original version built from git (28c8116). Each pass re-reads the data and classifies the test set one instance at a time (`STREAMING=1`). R is a compile-time macro, so the program still takes no command-line arguments. Checked: with R = 3, every pass gives the same class for every instance as a normal run (WISDM K = 3 float blocked `-Ofast`; PAMAP2 K = 3 double original `-O2`).
      - `profile_intel.py --repeat [--min-time 2]` times one normal run and picks `R = ceil(2 s / time)` (R = 24-38 here), written to `advisor_settings.txt`. Results go to `results/profiling/<config>_rep/`; `roofline.py --repeat` reads them.
      - Reference time without any tool: the whole classification takes 52.5 ms per pass (CPU 12, high priority, 10 runs: 0.0523-0.0536 s). A scratch build without the per-instance `printf` takes the same (0.0519-0.0533 s), and selection is about 2-5 ms. So the distance loop takes about 45-50 ms per pass, i.e. about 63-70 GFLOPS (3.129 GFLOP per pass, Advisor's count).
      - Advisor (survey, 10 ms, WISDM K = 3 float, blocked `-Ofast`, R = 24-38, 3 runs each):

        | Setup | Loop time per pass | GFLOPS |
        |---|---|---|
        | not pinned | 22.7 / 30.1 / 32.2 ms | 97-138 |
        | pinned to the 6 P-cores (affinity mask 0x3C03) | 21.9 / 30.1 / 30.9 ms | 101-143 (`roofline.py`: 142.8 at AI 0.761) |
        | pinned to CPU 12 only | 8.7 / 10.1 / 11.3 ms | 277-360 |
        | scratch build without `printf`, not pinned (1 run) | 79.3 ms | 39 |
        | **no tool (reference above)** | **≈ 45-50 ms** | **≈ 63-70** |

      - So Advisor's loop time ranges from 0.2× to 1.7× the real one depending on the setup. Under the survey the classification itself takes 82-135 ms per pass instead of 52.5 ms, so the tool's overhead is of the same order as the loop. In the normal build the tool makes `printf` slow, and the loop gets too few of the samples; without `printf` the loop gets too many. When the sampler shares a single CPU with the program, the loop is almost never caught.
      - VTune shows the same effect. It also uses "User-mode sampling and tracing" here (no hardware sampling driver), and in the fast versions it gives `printf` (`_stdio_common_vfprintf`) 0.077 s and the code with the loop 0.020 s. Natively the `printf` costs nothing measurable.
      - The P-core and CPU 12 pinning were removed from `profile_intel.py` again. The repeat driver is kept so the experiment can be reproduced.
    - **Cause found and fixed (2026-12-27)**, full write-up in [results/README.md](results/README.md#roofline-of-the-code-versions-checkpoint-13). It replaces the conclusion above that the time is distorted by the tool itself:
      - Under Advisor and VTune the program's stdout is a Windows console, even when the tool's own output is redirected to a file. A `printf` then takes 17-27 µs instead of 0.1-0.2 µs. At about 20 µs, the 3163 "class id:" lines of WISDM cost about 63 ms per pass, more than the distance loop (≈ 45-50 ms).
      - Same binary, 40 passes, Advisor's time for the main loop: 0.60-1.25 s with the console, 1.83-2.14 s without it (program's own timer: 2.13-2.43 s).
      - Fix, in the profiling driver only ([scripts/repeat_main.c](scripts/repeat_main.c), nothing in `knn/src`): it sends stdout to a file, and pins only the main thread to CPU 12. The earlier pinning confined the whole process, including Advisor's own thread.
      - Check (WISDM K = 3 float, blocked, `-Ofast -march=native -flto`, 37 passes): Advisor gives the classification loop 1.935 s, the program's timer 1.983 s. Distance loop: 1.725 s = 46.6 ms per pass, about 67 GFLOPS (expected without tools: 63-70).
      - The driver's own stack frame made one build 9× slower (PAMAP2 double, blocked, `-Ofast -march=native -flto`: 0.88 s instead of 0.10 s): a 32-byte spill in the distance loop crossed a 4 KB page. The driver now keeps the stack offset of a normal run. Mention it in the report: the normal program avoids this only by chance.
      - Final result: 27 profiles; the program's time under Advisor agrees with [results/final_measurements.csv](results/final_measurements.csv) within 6% in 26 of them and 12% in the other, and no point is above its peak.
- [x] Fill the final table: throughput (inferences/s) and energy efficiency (inferences/mJ) for each scenario and K ([results/final_table.md](results/final_table.md), [results/final_measurements.csv](results/final_measurements.csv), written by [scripts/final_table.py](scripts/final_table.py); 2026-12-12, AC power, 10 runs each, all 108 versions exact)
  - Fastest everywhere and most energy-efficient in 10 of 12: `blocked` at `-Ofast -march=native -flto`. Float: 35-60 k inferences/s and 1.9-3.8 inferences/mJ vs 3.4-11.6 k inf/s and 0.22-0.62 inf/mJ for the original at `-O2`.
  - The 2 exceptions (PAMAP2 K = 3 and 20, double: `simd` slightly more efficient) are within the energy measurement noise: these runs last 25-100 ms and the RAPL counters refresh about every 8 ms.
  - PAMAP2 double is about 4× slower than float (about 10 k vs 40 k inf/s): its training set (6186 × 90 × 8 B = 4.5 MB) no longer fits the P-core L2 (3 MB), the float one (2.2 MB) does. Confirm with the roofline.

## Checkpoints 2 and 3: low-precision floating-point formats

New request from the professors (December 2026). These tasks **replace** the original checkpoints 2 and 3 of the statement (ARM + FPGA SoC, WISDM, K = 3, float); checkpoint 1 (1.1, 1.2, 1.3) is not affected.
Details, design decisions and open questions in [docs/low-precision-requirements.md](docs/low-precision-requirements.md).
Formats: FP16, BF16, FP8 (E4M3 and/or E5M2), FP4 (E2M1). Scenarios: WISDM and PAMAP2, K = 3, 5, 20.
The split below (checkpoint 2 = CPU, checkpoint 3 = FPGA) is our own.

### 2.1 Requirements and design

- [x] Record the request and derive the requirements ([docs/low-precision-requirements.md](docs/low-precision-requirements.md))
- [x] Decide the precision of each step: storage, difference/square, accumulation, selection. Both kernels are built, pure and mixed ([design decisions](docs/low-precision-requirements.md#design-decisions), 2026-12-27; to be confirmed with the professors, but every option they may choose is already there)
- [x] Decide rounding mode and overflow behaviour (nearest, ties to even; each library type's own overflow; same document)
- [ ] (On hold) Meet the professors and answer the [open questions](docs/low-precision-requirements.md#open-questions-for-the-professors)

### 2.2 Libraries

- [x] Survey C/C++ libraries for FP16, BF16, FP8 and FP4 (operations needed: conversion, subtraction, multiplication, addition, comparison) ([docs/low-precision-libraries.md](docs/low-precision-libraries.md))
- [x] Choose and justify the library (or own implementation) for each format ([docs/low-precision-libraries.md](docs/low-precision-libraries.md#recommendation), decided 2026-12-27): GCC `_Float16` for FP16, Eigen for BF16, ml_dtypes with lookup tables for FP8 and FP4

### 2.3 Implementation

- [x] Add the formats as code variants: `DT` = 3 to 7, `LP_KERNEL` = 1 (pure) or 2 (mixed) ([knn/src/lowprec.cpp](knn/src/lowprec.cpp), [README.md](README.md#building-and-running))
- [x] Convert the training and test data to each format
- [x] Compute the distances in each format, checked against the libraries and an independent Python implementation (`python scripts/lowprec_eval.py --check`: 280 of 280 passed)
- [x] Check that double and float are still exact (`scripts/verify.py`: 12 of 12 in each of 4 builds)

### 2.4 Evaluation on the CPU

Results in [results/README.md](results/README.md#low-precision-formats-checkpoints-23-and-24), measured by [scripts/lowprec_eval.py](scripts/lowprec_eval.py).

- [x] Accuracy and agreement with double for each format, scenario and K
- [x] Memory footprint of the training set for each format
- [x] Execution time, power and energy for each format

### 3.1 Evaluation on the FPGA

- [ ] Find out the hardware and tools: which FPGA board, and which Vitis HLS version (Rui; nothing else in 3.1 can start without it)
- [ ] Choose at least one format for the FPGA and justify it (accuracy vs. hardware cost)
- [ ] Report its FPGA resources, maximum clock frequency and latency

### Optional, if there is time at the end

- [x] Compare pure against mixed, and FP8 E4M3 against E5M2 (done as part of 2.4)
- [x] Features rescaled to the range of the format, for FP4 only (`LP_RESCALE=1`, off by default).
  - Why it is worth doing: in a throwaway prototype (2026-12-27, not in the repository, saturating arithmetic), K = 3 accuracy for PAMAP2 was 9.8% with pure FP4, 70.5% with mixed FP4 and 76.1% with mixed FP4 rescaled to [-6, 6], against 76.6% in float. The real implementation confirms all three (9.82%, 70.54% and 76.09%).
  - [x] Design documented ([FP4 with rescaled features](docs/low-precision-requirements.md#fp4-with-rescaled-features), 2027-01-02)
  - [x] Implemented: `LP_RESCALE` in the Makefile (which also adds `-fno-fast-math -ffp-contract=off` when it is 1), `params.h`, `lowprec.cpp` and `main.c`; with it off the program does not change
  - [x] Checked: library test and independent Python version with the option on (56 new checks), the existing 280 checks, no fused multiply-add in the measured builds, and double and float with `scripts/verify.py`
  - [x] Measured: WISDM and PAMAP2, K = 3, 5, 20, pure and mixed, with and without rescaling in the same session (`results/lowprec_rescale.csv`)
  - [x] Results written in [results/README.md](results/README.md#fp4-with-rescaled-features), and the change to the code added to the report notes below

## Final deliverables

- [ ] Technical report
  - [ ] Experimental setup described in detail
  - [ ] Results and their analysis
  - [ ] Optimizations not evaluated but expected to have significant impact
  - [ ] Report the OpenMP attempts (the guide asks for experiments that did not help, too). Tomás's version (fused top-k, OpenMP, batches of 256 instances) is in `knn/` from checkpoint 1.3 onwards. The batching breaks the streaming assumption (instances must be classified one at a time), so it has to be reworked, or reported only as an experiment that does not fit the scenario. The attempts are recorded in [results/optimizations.csv](results/optimizations.csv) (written by [scripts/tune_batch_threads.py](scripts/tune_batch_threads.py)). An unpinned run with one instance at a time was slower with more threads (16 threads about 2× slower than 1), so per-instance OpenMP does not pay off either; measure it properly before quoting numbers.
  - [ ] Report the changes made to the original code that are not optimizations:
    - `VERIFY=1` did not compile: `main.c` passed `new_known_points` (does not exist) to `verify_results`. Typo for `new_points`, fixed.
    - `main.c` included `key-READ4-k*.dat`, but the datasets only ship `key-READ1-k*.dat`. Changed the includes to `key-READ1`.
    - `VERIFY` only works with `STREAMING=0`: with `STREAMING=1` the inferred class is never stored in the point, so the check would compare the true labels with the key. This is the original design (see the comment in the classification loop). The Makefile now has `VERIFY ?= 0` and `STREAMING ?= 1`, so `make VERIFY=1 STREAMING=0` works.
    - The shipped keys do not match the original code (READ = 4, `-O2`, float and double alike): WISDM K = 3/5/20 differ in 25/8/12 instances; PAMAP2 K = 3 and K = 20 match. PAMAP2 `key-READ1-k5.dat` has 1050 values for 1008 test instances, so it belongs to another data set; it also has an empty entry (`,,`), so `VERIFY=1` does not compile for PAMAP2 K = 5. With READ = 1 the original also differs (WISDM 26/9/14). Exactness is therefore checked against the original program's own output ([scripts/verify.py](scripts/verify.py), reference commit 28c8116 at `-O2`); the key comparison is reported for information only.
    - Result (2026-12-12): the fused top-k + OpenMP + batching version is exact in all 12 configurations at `-O2` and at `-Ofast -march=native -flto`, with 16 threads and with 3 threads and batch 1.
  - [ ] OpenMP in the streaming scenario (checkpoint 1.3, 2026-12-12):
    - `main.c` is back to the original one-instance-at-a-time loop by default. Batching is kept only as an experiment (`KNN_BATCH > 1`, Makefile default now 1 instead of 256).
    - MinGW's libgomp does not support `OMP_PLACES`/`OMP_PROC_BIND` on Windows ("Affinity not supported on this configuration"), so threads are confined with a Windows process affinity mask ([scripts/omp_streaming.py](scripts/omp_streaming.py): `pcores` = CPUs 0, 1, 10-13).
    - Synchronisation cost of this toolchain (gcc 13 MinGW, libgomp over winpthreads), measured with an empty loop of 3163 iterations: an empty `omp parallel` region costs about 10 µs with 1 thread, 16-21 µs with 2, 33-43 µs with 6 and 68-74 µs with 16; a barrier + `single` inside one persistent region costs 2-3 µs (1 thread), 18-20 µs (2), 60-75 µs (6), 160-175 µs (16). `OMP_WAIT_POLICY` makes no real difference. One instance only needs about 16 µs (WISDM) to 22 µs (PAMAP2) of serial work, so with libgomp on Windows the per-instance parallel overhead is larger than the work itself.
    - Per-instance OpenMP (fused top-k, one parallel region per instance) is slower than the original in every case except PAMAP2 K = 5 with 1 thread: WISDM K = 3 best 0.143 s (4 P-cores) vs 0.068 s original; PAMAP2 K = 3 best 0.050 s vs 0.030 s ([results/openmp_streaming.csv](results/openmp_streaming.csv), attempt `omp_per_instance`). Even with 1 thread it is 2-3× slower than the same code compiled without the parallel pragmas (0.18 s vs 0.05 s, WISDM K = 3), which is the region-entry cost above. All runs exact. Even a serialized region (`parallel if(0)` or `num_threads(1)`) costs 4-10 µs, so no clause makes per-instance threads cheap with this runtime.
    - Thread-level variants not pursued: hand-written atomic synchronisation inside one persistent region (not directive-driven, which the guide asks for); another OpenMP runtime (LLVM libomp, Linux libgomp), out of scope because we stay on Windows/MinGW — mention as "not evaluated".
  - [ ] OpenMP SIMD (checkpoint 1.3, 2026-12-12): new macros in [knn.h](knn/src/knn.h) / [Makefile](knn/Makefile), default = previous behaviour:
    - `KNN_OMP_THREADS` (default 1): 1 keeps the per-instance `omp parallel` + `omp for` + `critical` merge; 0 builds the same code without them (serial).
    - `KNN_SIMD` (default 0): 1 stores a transposed copy of the training set (`train_t[feature][point]`, rows padded to 16, built once by `knn_init_training` before the timer) and computes the distances of a block of points with the feature loop outside and `#pragma omp simd` over the points inside. Each point still accumulates its features in the original order, so it is exact by construction (no reassociation).
    - `KNN_BLOCK` (default 256): points per block. Both `get_3_NN` and `get_k_NN` now loop over blocks and call one shared `distances_block` helper; with `KNN_SIMD=0` it is the original per-point loop. The class of a training point is now read only when it enters the top-k (needed so the SIMD version does not touch the original array of structs for every point).
    - Exact (verify.py) in all 12 configurations for all 4 macro combinations at `-O2`, `-O2 -march=native` and `-Ofast -march=native -flto`.
    - Times, 1 thread, P-cores ([results/openmp_streaming.csv](results/openmp_streaming.csv)): at `-O2` SIMD is 2.8× (WISDM K = 3: 0.285 → 0.103 s) and 3.5× (PAMAP2 K = 3: 0.186 → 0.052 s) faster than the original. At `-Ofast -march=native -flto` it gives nothing over the scalar fused top-k (WISDM 0.057 vs 0.054 s; PAMAP2 0.030 vs 0.026 s): there gcc already vectorises the feature reduction (allowed by `-ffast-math`), and the loop runs at about 75 GB/s through the 1.3 MB training set, i.e. likely L2-bandwidth-bound (check with Advisor's roofline).
    - SIMD + per-instance threads is still slower than serial (best 0.16 s WISDM, 0.065 s PAMAP2 at `-Ofast`).
    - Sweep of the 12 configurations × 3 flag sets (1 thread, P-cores, all exact; `results/openmp_streaming.csv`, notes "Sweep 12 configs"): fastest everywhere is `blocked` (`KNN_SIMD=0 KNN_OMP_THREADS=0`) at `-Ofast -march=native -flto`, 1.03-8.5× faster than the original at the same flags (gain grows with K: K = 20 float WISDM 0.520 → 0.061 s). The fastest version that is exact by construction is `simd` at `-O2 -march=native`: 3.6-11.2× over the original at those flags, about 1.7× slower than `-Ofast`. Odd: at `-O2`, adding `-march=native` makes the original and `blocked` 1.5-2× slower (WISDM K = 3 float 0.279 → 0.489 s); check against checkpoint 1.2 and explain in the report.
    - Tried and dropped (scratch experiment, not in the code): `omp simd` on the loop over points with the original loop order (outer-loop vectorisation): 3-5× slower than the interchanged loop. Block sizes 16/32/64/128/256: larger is better, 16 is about 2× slower than 256.
  - [ ] Low-precision versions (checkpoint 2.3, 2026-12-27). Changes to the code; with `DT` = 1 or 2 the arithmetic is the same as before:
    - New file `lowprec.cpp` (C++, only compiled for `DT` >= 3) with the kernels, and `lowprec.h`. `distances_block` in `knn.c` calls it.
    - `params.h`: `DT` = 3 to 7 and `LP_KERNEL`. The files are read and normalized in float (`DATA_TYPE`), and the new `DIST_TYPE` is the type of the distances that the selection compares (equal to `DATA_TYPE` in double and float).
    - The neighbour selection in `knn.c` uses `DIST_TYPE`. The kernels return the bit pattern of the distance, whose integer order is the order of the values.
    - Fixed after a second review: the mixed kernels first returned float distances, and an infinite or NaN one was never selected. With fewer than K finite distances the empty places voted for class 0. The normalized data never overflows, so no result changed, but rescaled features could have triggered it. The same edit moved the running sum of mixed BF16 to a local array, which is probably why it became 7-15 % faster (a small separate test, data not kept, points to the array and not to the bit patterns).
    - The square root is never computed for these formats, and the batching experiment (`KNN_BATCH > 1`) is not available for them.
    - The program prints one more line, the size of the training features.
    - `lowprec.cpp` always has `-fno-fast-math -ffp-contract=off -fexcess-precision=16` in the Makefile: otherwise GCC skips roundings and the classes would depend on the flags.
    - Makefile: `make run` and `make all` now always rebuild. Before, changing only `K`, `DT` or `SCENARIO` ran the previous program (all the scripts already used `make comp`, so no result was affected). `comp` is now in `.PHONY`, so a file with that name does not stop the build.
    - Two problems found in review and fixed in the Makefile for `DT` >= 3: linking with `-Ofast` makes the program treat subnormals as zero (`-mno-daz-ftz`), and MinGW may save AVX registers to a misaligned stack, which crashed at `-O0 -march=native` (`-Wa,-muse-unaligned-vector-move`).
    - Tried and replaced: Eigen's own BF16 operations in the pure kernel were about 4× slower than rounding with integer operations (single unpinned runs); GCC does not vectorise `_Float16` on this CPU, so FP16 uses F16C instructions directly; reading the FP8 mixed table without gather was about 1.5× slower.
    - Option `LP_RESCALE=1` (2027-01-02, FP4 only, off by default): FP4 has only 3 values in [0, 1], so `encode()` in `lowprec.cpp` maps the features to [-6, 6] (`12 * x - 6`) before the conversion, for the training set and the test instances. The kernels are the same. `params.h` rejects the option with other formats, and `main.c` prints that the features were rescaled.
      - Compiler flags: with the option on, the Makefile adds `-fno-fast-math -ffp-contract=off` to every file and to the link, because some rescaled values fall exactly halfway between two FP4 values and the last bit of the normalization then decides the result. Seen with WISDM, K = 3, mixed, `-Ofast -march=native -flto`: without these flags test instance 3143 gets class 4 instead of 5; with only `-fno-fast-math`, GCC uses two fused multiply-adds (no class changes). With both there are none, and the classes are the same as at `-O2`.
      - With the option off, 96 versions (all formats, K = 3 and 5, two flag sets) have the same machine code and output as before the change.
      - `lowprec_test.cpp` also tests the conversion alone, because a mistake in it may not change any class. It fails if the map is fused or written as `12 * (x - 0.5)`.
      - Result ([results/README.md](results/README.md#fp4-with-rescaled-features)): mixed FP4 goes from 64-71 % to 74.7-78.2 % accuracy, within 1.9 points of double, at the same speed and memory. Pure FP4 gets worse, because its sum saturates at 6 (negative result, report it too).
  - [ ] Low-precision optimizations not evaluated but expected to matter: a vectorised pure FP8 kernel (the features only use 57 of the 256 E4M3 codes, so smaller tables could fit in vector registers), and FP8 mixed with 16-bit integer arithmetic instead of tables.
  - [ ] WISDM size: say in the report that we use n = 7383, m = 3163. The official documents are not consistent: the statement's tables (pages 2 and 4) and slides 9 and 18 say n = 4336, m = 1082, but the sample output in the statement (page 2) and slide 11 show n = 7383, m = 3163, the same as the data files we were given and all our results.
- [ ] Presentation and discussion
