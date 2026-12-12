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

- [ ] Code transformations in `knn_classifyinstance` (and helpers, if useful)
- [ ] Parallelization with OpenMP
- [ ] Verify results stay exact after each change
- [ ] Use VTune and Advisor on each new version
- [ ] Show the position of each version in the Roofline model
- [ ] Fill the final table: throughput (inferences/s) and energy efficiency (inferences/mJ) for each scenario and K

## Change of objectives: low-precision floating-point formats (checkpoint 2 onwards)

New request from the professors (December 2026). It changes the objectives from checkpoint 2 onwards; checkpoint 1 (1.1, 1.2, 1.3) is not affected.
Details, design decisions and open questions in [docs/low-precision-requirements.md](docs/low-precision-requirements.md).
Formats: FP16, BF16, FP8 (E4M3 and/or E5M2), FP4 (E2M1). Scenarios: WISDM and PAMAP2, K = 3, 5, 20.

### Requirements and design

- [x] Record the request and derive the requirements ([docs/low-precision-requirements.md](docs/low-precision-requirements.md))
- [ ] Meet the professors and answer the open questions (which parts of checkpoints 2 and 3 change, mixed precision, FP8 variant, rescaling, emulation)
- [ ] Decide the precision of each step: storage, difference/square, accumulation, selection
- [ ] Decide rounding mode and overflow behaviour

### Libraries

- [ ] Survey C/C++ libraries for FP16, BF16, FP8 and FP4 (operations needed: conversion, subtraction, multiplication, addition, comparison)
- [ ] Choose and justify the library (or own implementation) for each format

### Implementation

- [ ] Add the formats as code variants (`DT` values, separate storage and accumulator types)
- [ ] Convert the training and test data to each format
- [ ] Compute the distances in each format
- [ ] Check that double and float are still exact

### Evaluation on the CPU

- [ ] Accuracy and agreement with double for each format, scenario and K
- [ ] Memory footprint of the training set for each format
- [ ] Execution time, power and energy for each format

### Evaluation on the FPGA

- [ ] Choose at least one format for the FPGA and justify it (accuracy vs. hardware cost)
- [ ] Report its FPGA resources, maximum clock frequency and latency

## Checkpoint 2: ARM + FPGA SoC (baseline)

Scenario: WISDM, K = 3, float (to be revised with the low-precision request above).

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
  - [ ] WISDM size: the statement's table says n = 4336, m = 1082, but the data and all results use n = 7383, m = 3163. Ask the professor.
- [ ] Presentation and discussion
