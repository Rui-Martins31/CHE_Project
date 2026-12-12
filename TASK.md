# Tasks

Checklist of the project steps from the statement ([docs/Project-kNN-M.EIC-CHE-2026-27.pdf](docs/Project-kNN-M.EIC-CHE-2026-27.pdf)).
Mark a task as done by changing `- [ ]` to `- [x]`.

Rules that apply to every step:

- The kNN must stay **exact**: classifications must match the original code (check against `key-READ1-k*.dat`).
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
- [ ] Show the position of each version in the Roofline model (`python scripts/roofline.py --all --version original --version blocked --version simd --opts O2 "O2 -march=native" "Ofast -march=native -flto"` → `results/figures/roofline_versions_*.svg`, `results/roofline_versions.csv`, `results/roofs_versions.csv`; the checkpoint 1.1 files are left as they are)
  - Problem: Advisor's time per loop is sampled, and the fast versions run the loop for only 20-50 ms, so several GFLOPS values are impossible (e.g. 126 GFLOPS for a double loop, above the 71 GFLOPS single-thread DP peak; > 1000 GB/s, above L1). The FLOP and byte counts (x axis) are exact; the y axis needs another time source. Decide how (see the conversation of 2026-12-12).
- [x] Fill the final table: throughput (inferences/s) and energy efficiency (inferences/mJ) for each scenario and K ([results/final_table.md](results/final_table.md), [results/final_measurements.csv](results/final_measurements.csv), written by [scripts/final_table.py](scripts/final_table.py); 2026-12-12, AC power, 10 runs each, all 108 versions exact)
  - Fastest everywhere and most energy-efficient in 10 of 12: `blocked` at `-Ofast -march=native -flto`. Float: 35-60 k inferences/s and 1.9-3.8 inferences/mJ vs 3.4-11.6 k inf/s and 0.22-0.62 inf/mJ for the original at `-O2`.
  - The 2 exceptions (PAMAP2 K = 3 and 20, double: `simd` slightly more efficient) are within the energy measurement noise: these runs last 25-100 ms and the RAPL counters refresh about every 8 ms.
  - PAMAP2 double is about 4× slower than float (about 10 k vs 40 k inf/s): its training set (6186 × 90 × 8 B = 4.5 MB) no longer fits the P-core L2 (3 MB), the float one (2.2 MB) does. Confirm with the roofline.

## Checkpoint 2: ARM + FPGA SoC (baseline)

Scenario: WISDM, K = 3, float.

### 2.1 Offload to the FPGA

- [ ] Analyze alternatives to offload computations to the FPGA
- [ ] Characterize and optimize the selected code with Vitis HLS
- [ ] 2.1.1 Report FPGA resources used, maximum clock frequency, and latency (clock cycles)
- [ ] 2.1.2 Report execution times: SW only (ARM CPU) and HW/SW (ARM CPU + FPGA)

### 2.2 Evaluate the system

- [ ] Overall speedup: CPU + accelerator vs. CPU only

## Checkpoint 3: FPGA optimizations

Scenario: WISDM, K = 3, float.

- [ ] 3.1 Report the selected versions to evaluate
- [ ] 3.2 Analyze the optimizations and discuss possible extensions
- [ ] 3.3 Compare the SW version on the CPU with the HW/SW version (CPU + FPGA)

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
    - The shipped keys do not match the original code (READ = 4, `-O2`, float and double alike): WISDM K = 3/5/20 differ in 25/8/12 instances; PAMAP2 K = 3 and K = 20 match. PAMAP2 `key-READ1-k5.dat` has 1050 values for 1008 test instances, so it belongs to another data set. With READ = 1 the original also differs (WISDM 26/9/14). Exactness is therefore checked against the original program's own output ([scripts/verify.py](scripts/verify.py), reference commit 28c8116 at `-O2`); the key comparison is reported for information only.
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
  - [ ] WISDM size: the statement's table says n = 4336, m = 1082, but the data and all results use n = 7383, m = 3163. Ask the professor.
- [ ] Presentation and discussion
