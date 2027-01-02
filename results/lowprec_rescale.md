# FP4 with rescaled features on the CPU (checkpoint 2.4)

Written by scripts/lowprec_eval.py. Measured 2027-01-02 (AC 29%), medians of 10 runs of the kNN loop on one P-core; energy is the RAPL package energy. Analysis in [README.md](README.md#fp4-with-rescaled-features).

- Agreement: share of the test instances with the same class as the original program in double.
- Training set: features only, without the labels (1 byte per instance in every version) and the padding.
- Speedup and energy gain: against the best float version (`blocked` or `simd`) of the same table.
- `pure_rescaled` and `mixed_rescaled`: features mapped from [0, 1] to [-6, 6] before the conversion to FP4 (`LP_RESCALE=1`).

## WISDM, K = 3

| Format | Version | Accuracy (%) | Agreement (%) | Training set (KiB) | Time (ms) | Power (W) | Energy (J) | inf/s | inf/mJ | Speedup vs float | Energy gain vs float |
|---|---|---|---|---|---|---|---|---|---|---|---|
| float | blocked | 74.99 | 100.00 | 1240 | 51.8 | 14.3 | 0.75 | 61062 | 4.24 | 1.00 | 1.00 |
| float | simd | 74.99 | 100.00 | 1240 | 53.7 | 15.9 | 0.88 | 58901 | 3.61 | 0.96 | 0.85 |
| FP4 E2M1 | pure | 31.36 | 31.49 | 155 | 48.0 | 14.6 | 0.70 | 65896 | 4.51 | 1.08 | 1.06 |
| FP4 E2M1 | mixed | 63.90 | 69.68 | 155 | 63.2 | 13.0 | 0.83 | 50008 | 3.82 | 0.82 | 0.90 |
| FP4 E2M1 | pure_rescaled | 30.41 | 30.29 | 155 | 47.0 | 15.3 | 0.72 | 67298 | 4.40 | 1.10 | 1.04 |
| FP4 E2M1 | mixed_rescaled | 74.68 | 88.11 | 155 | 59.2 | 13.6 | 0.85 | 53429 | 3.73 | 0.88 | 0.88 |

## WISDM, K = 5

| Format | Version | Accuracy (%) | Agreement (%) | Training set (KiB) | Time (ms) | Power (W) | Energy (J) | inf/s | inf/mJ | Speedup vs float | Energy gain vs float |
|---|---|---|---|---|---|---|---|---|---|---|---|
| float | blocked | 75.91 | 100.00 | 1240 | 52.5 | 16.6 | 0.88 | 60190 | 3.60 | 1.00 | 0.98 |
| float | simd | 75.91 | 100.00 | 1240 | 53.0 | 16.6 | 0.86 | 59679 | 3.67 | 0.99 | 1.00 |
| FP4 E2M1 | pure | 31.39 | 32.03 | 155 | 48.5 | 13.1 | 0.64 | 65216 | 4.97 | 1.08 | 1.36 |
| FP4 E2M1 | mixed | 65.79 | 71.96 | 155 | 64.7 | 13.6 | 0.92 | 48887 | 3.43 | 0.81 | 0.94 |
| FP4 E2M1 | pure_rescaled | 30.38 | 30.79 | 155 | 47.3 | 15.3 | 0.73 | 66871 | 4.35 | 1.11 | 1.19 |
| FP4 E2M1 | mixed_rescaled | 75.69 | 90.55 | 155 | 62.7 | 14.3 | 0.98 | 50447 | 3.22 | 0.84 | 0.88 |

## WISDM, K = 20

| Format | Version | Accuracy (%) | Agreement (%) | Training set (KiB) | Time (ms) | Power (W) | Energy (J) | inf/s | inf/mJ | Speedup vs float | Energy gain vs float |
|---|---|---|---|---|---|---|---|---|---|---|---|
| float | blocked | 75.66 | 100.00 | 1240 | 59.9 | 15.4 | 0.93 | 52805 | 3.42 | 1.00 | 0.91 |
| float | simd | 75.66 | 100.00 | 1240 | 62.9 | 13.5 | 0.84 | 50286 | 3.76 | 0.95 | 1.00 |
| FP4 E2M1 | pure | 48.37 | 50.30 | 155 | 50.0 | 13.3 | 0.66 | 63197 | 4.77 | 1.20 | 1.27 |
| FP4 E2M1 | mixed | 68.54 | 75.47 | 155 | 68.7 | 13.6 | 0.93 | 46074 | 3.39 | 0.87 | 0.90 |
| FP4 E2M1 | pure_rescaled | 38.95 | 40.94 | 155 | 48.1 | 15.9 | 0.74 | 65691 | 4.25 | 1.24 | 1.13 |
| FP4 E2M1 | mixed_rescaled | 76.04 | 93.01 | 155 | 70.5 | 14.6 | 1.03 | 44865 | 3.08 | 0.85 | 0.82 |

## PAMAP2, K = 3

| Format | Version | Accuracy (%) | Agreement (%) | Training set (KiB) | Time (ms) | Power (W) | Energy (J) | inf/s | inf/mJ | Speedup vs float | Energy gain vs float |
|---|---|---|---|---|---|---|---|---|---|---|---|
| float | blocked | 76.59 | 100.00 | 2175 | 25.2 | 13.9 | 0.37 | 40000 | 2.74 | 1.00 | 1.00 |
| float | simd | 76.59 | 100.00 | 2175 | 29.0 | 13.2 | 0.39 | 34759 | 2.59 | 0.87 | 0.95 |
| FP4 E2M1 | pure | 9.82 | 10.02 | 272 | 25.2 | 12.6 | 0.32 | 40000 | 3.17 | 1.00 | 1.16 |
| FP4 E2M1 | mixed | 70.54 | 73.21 | 272 | 32.4 | 12.5 | 0.43 | 31111 | 2.34 | 0.78 | 0.86 |
| FP4 E2M1 | pure_rescaled | 8.73 | 8.43 | 272 | 25.1 | 12.4 | 0.31 | 40159 | 3.26 | 1.00 | 1.19 |
| FP4 E2M1 | mixed_rescaled | 76.09 | 91.57 | 272 | 32.2 | 12.3 | 0.40 | 31256 | 2.55 | 0.78 | 0.93 |

## PAMAP2, K = 5

| Format | Version | Accuracy (%) | Agreement (%) | Training set (KiB) | Time (ms) | Power (W) | Energy (J) | inf/s | inf/mJ | Speedup vs float | Energy gain vs float |
|---|---|---|---|---|---|---|---|---|---|---|---|
| float | blocked | 78.57 | 100.00 | 2175 | 25.6 | 12.2 | 0.31 | 39375 | 3.21 | 1.00 | 1.00 |
| float | simd | 78.57 | 100.00 | 2175 | 29.6 | 12.5 | 0.36 | 34054 | 2.83 | 0.86 | 0.88 |
| FP4 E2M1 | pure | 9.82 | 10.71 | 272 | 25.2 | 11.6 | 0.29 | 39921 | 3.43 | 1.01 | 1.07 |
| FP4 E2M1 | mixed | 69.84 | 73.51 | 272 | 33.3 | 13.3 | 0.44 | 30270 | 2.30 | 0.77 | 0.72 |
| FP4 E2M1 | pure_rescaled | 8.73 | 8.33 | 272 | 25.2 | 15.3 | 0.39 | 40000 | 2.61 | 1.02 | 0.81 |
| FP4 E2M1 | mixed_rescaled | 76.69 | 91.87 | 272 | 33.0 | 12.5 | 0.41 | 30546 | 2.44 | 0.78 | 0.76 |

## PAMAP2, K = 20

| Format | Version | Accuracy (%) | Agreement (%) | Training set (KiB) | Time (ms) | Power (W) | Energy (J) | inf/s | inf/mJ | Speedup vs float | Energy gain vs float |
|---|---|---|---|---|---|---|---|---|---|---|---|
| float | blocked | 78.47 | 100.00 | 2175 | 28.2 | 12.9 | 0.39 | 35808 | 2.61 | 1.00 | 1.00 |
| float | simd | 78.47 | 100.00 | 2175 | 32.8 | 12.7 | 0.44 | 30779 | 2.31 | 0.86 | 0.89 |
| FP4 E2M1 | pure | 10.32 | 11.41 | 272 | 26.1 | 15.6 | 0.41 | 38621 | 2.47 | 1.08 | 0.95 |
| FP4 E2M1 | mixed | 66.96 | 72.92 | 272 | 35.2 | 16.6 | 0.58 | 28596 | 1.73 | 0.80 | 0.67 |
| FP4 E2M1 | pure_rescaled | 8.73 | 8.04 | 272 | 25.6 | 12.7 | 0.33 | 39375 | 3.10 | 1.10 | 1.19 |
| FP4 E2M1 | mixed_rescaled | 78.17 | 94.94 | 272 | 35.9 | 11.9 | 0.42 | 28117 | 2.38 | 0.79 | 0.91 |

Flags of every version: `-Ofast -march=native -flto`. The kernels of the low-precision formats (`lowprec.cpp`) add `-fno-fast-math -ffp-contract=off -fexcess-precision=16`. The rescaled versions are built with `-fno-fast-math -ffp-contract=off` in every file, not only in `lowprec.cpp`. This also lets GCC inline the kernels, so a small time difference from the other FP4 versions is not necessarily caused by the rescaling.
