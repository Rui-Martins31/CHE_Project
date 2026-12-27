# Low-precision floating-point formats: requirements

New assignment from the professors (December 2026), replacing the original checkpoints 2 and 3 of the project statement (checkpoint 1 is not affected).
This document records what was asked, what it means for the project and what is still to be confirmed.
The task checklist is in [TASK.md](../TASK.md#checkpoints-2-and-3-low-precision-floating-point-formats).
The candidate libraries are compared in [low-precision-libraries.md](low-precision-libraries.md).

## Summary

The professors suggested building versions of the kNN that use 16, 8 and 4-bit floating-point formats (FP16, BF16, FP8 and FP4), using existing C/C++ libraries for the formats and their operations.
For each format, the training and test data are converted, the computation is done in that format, and the accuracy (WISDM and PAMAP2) and CPU performance are measured.
At least one format is then evaluated on the FPGA for performance and resources.
The professors offered an online meeting to discuss the request.

References for the formats: [FP16](https://en.wikipedia.org/wiki/Half-precision_floating-point_format), [BF16](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format), [FP8 and FP4 (minifloats)](https://en.wikipedia.org/wiki/Minifloat).

## Requirements

| ID | Requirement | Source |
|---|---|---|
| LP-1 | Versions of the kNN using 16-bit (FP16, BF16), 8-bit (FP8) and 4-bit (FP4) floating-point formats | Request |
| LP-2 | Find C/C++ libraries that implement these formats and the operations the kNN needs; justify the choice | Request |
| LP-3 | Convert the training and test data to each format | Request |
| LP-4 | Perform the kNN operations (at least the distance computation) in each format | Request |
| LP-5 | Report the accuracy for WISDM and PAMAP2 with each format | Request |
| LP-6 | Evaluate the CPU performance of each format | Request |
| LP-7 | Choose at least one format and evaluate its performance and resources on the FPGA | Request |
| LP-8 | Keep the existing configurations: K = 3, 5, 20; double and float remain the reference versions | Project statement |

## Formats

| Format | Sign-exponent-mantissa bits | Largest finite value | Spacing of values just above 1.0 | Notes |
|---|---|---|---|---|
| FP16 (IEEE 754 half) | 1-5-10 | 65504 | 2⁻¹⁰ ≈ 0.001 | |
| BF16 | 1-8-7 | ≈ 3.4 × 10³⁸ | 2⁻⁷ ≈ 0.008 | Same range as float, less precision |
| FP8 E4M3 | 1-4-3 | 448 | 2⁻³ = 0.125 | Common FP8 variant (no infinities in the OCP definition) |
| FP8 E5M2 | 1-5-2 | 57344 | 2⁻² = 0.25 | The other common FP8 variant |
| FP4 E2M1 | 1-2-1 | 6 | 0.5 | Only ±{0, 0.5, 1, 1.5, 2, 3, 4, 6} |

## What this means for the kNN

- **Results are no longer exact.**
  The original rule (classifications must match `key-READ1-k*.dat`) applies only to the double and float versions.
  For the low-precision versions we report:
  - the accuracy against the true labels (already printed by the program, `ACCURACY=1`);
  - the agreement with the double version (share of test instances given the same class).
- **Normalized training features lie in [0, 1]; a few test values fall outside.**
  The test data is normalized with the training minimum and maximum, so it ranges from -0.07 to 1.36 in WISDM (74 values) and from -0.48 to 1.50 in PAMAP2 (69 values).
  With few mantissa bits the features collapse into a handful of values (in FP4 the training features are only 0, 0.5 or 1), so a large accuracy loss is expected for FP8 and FP4.
  That is a valid result and must be reported.
- **The distance sum can stagnate in the format.**
  The squared Euclidean distance sums 43 (WISDM) or 90 (PAMAP2) small terms. In FP8 and FP4 the sum stops growing when the next term is less than half the spacing at that size, so many training points can end up with the same distance.
  Overflow is not a problem in the 16-bit and 8-bit formats with the current normalization (the largest pure E4M3 distance is 16, against a maximum of 448), but it can be if the features are rescaled.
  In pure FP4 the sum does reach the maximum: it saturates at 6 in 2 of the 23.4 million WISDM distances and 5246 of the 6.2 million PAMAP2 ones (3 test instances in total). No class changes, because those points are far from being the nearest.
  The precision of each step must therefore be stated explicitly:

  | Step | Options |
  |---|---|
  | Storage of training and test features | low-precision format |
  | Normalization of the test instance | float, then convert (test data arrives not normalized) |
  | Difference and square | low-precision format, or converted to a wider type |
  | Accumulation of the distance | low-precision format, or a wider type (FP16/FP32) |
  | Comparison and k-nearest selection | type of the accumulator |

  "Pure" (every operation in the format) and "mixed" (low-precision storage, wider accumulator) versions can both be evaluated; mixed precision is how ML hardware normally uses FP8 and FP4.
- **The square root is not needed** (`USE_SQRT=0`): it does not change which neighbours are nearest, and low-precision libraries rarely provide it.
- **Rounding and overflow behaviour** (round to nearest even vs truncation; saturate vs infinity) must be chosen and documented, since they affect accuracy.
- **The CPU has no native FP16/BF16/FP8/FP4 arithmetic** (Intel Core Ultra 7 265H: only fast FP16/BF16 conversion through F16C and AVX-NE-CONVERT).
  Arithmetic is emulated, so the low-precision versions may well be slower than float on this CPU; the gain to look for is the smaller memory footprint.
  This is exactly why the FPGA, where custom-width arithmetic is cheap, is the interesting target.

## Design decisions

Decided on 2026-12-27, before the implementation. The professors' answers (questions 2, 3 and 4 below) may still change which results the report puts first, but not the code: every option they may choose is built.

**Both kernels are built, for every format.** "Pure" is the literal reading of the request ("the computation is done in that format"); "mixed" is what ML hardware does, and the only one expected to keep the accuracy of FP8 and FP4.
Both FP8 variants are built, because they cost nothing extra: only the table contents change.

| Step | Pure (`LP_KERNEL=1`) | Mixed (`LP_KERNEL=2`) |
|---|---|---|
| Reading the files, normalizing the test instance | float | float |
| Storage of the training and test features | format | format |
| `diff = test - train` | rounded to the format | float |
| `sq = diff * diff` | rounded to the format | float |
| `acc = acc + sq`, features in order 0 .. d-1, starting at 0 | rounded to the format | float |
| Comparison and k-nearest selection | value in the format | float |

- **Rounding:** to nearest, ties to even, with subnormals, in every conversion and operation. It is the IEEE 754 default and the mode the OCP MX specification requires for FP4.
  Each operation is rounded on its own, with no fused multiply-add in either kernel (`-ffp-contract=off`), so the result does not depend on the compiler flags.
- **Overflow:** the behaviour of each library type is kept (infinity in FP16, BF16 and E5M2, NaN in E4M3, 6 in E2M1). An infinite or NaN distance counts as farther than every finite one, but it can still be chosen when there are fewer than K finite ones, so K neighbours always vote.
  With the current normalization only pure FP4 reaches its maximum: see [above](#what-this-means-for-the-knn). The FPGA version must saturate too, to give the same distances.
- **Ties:** the training point with the lowest index wins, as in the original code. This matters here, because low-precision distances are often equal.
- **Square root:** never computed (`USE_SQRT` is ignored). It does not change the order of the distances.
- **Vote:** unchanged, `plurality_voting_3` for K = 3 and `plurality_voting` otherwise.
- **FP4 storage:** two values per byte. One value per byte would use as much memory as FP8 and hide the only advantage of the format.
- **Features are not rescaled.** Rescaling stays an optional experiment (question 4).

| `DT` | Format | Type |
|---|---|---|
| 1, 2 | double, float | unchanged, exact |
| 3 | FP16 | `_Float16` |
| 4 | BF16 | `Eigen::bfloat16` |
| 5 | FP8 E4M3 | `ml_dtypes::float8_e4m3fn` |
| 6 | FP8 E5M2 | `ml_dtypes::float8_e5m2` |
| 7 | FP4 E2M1 | `ml_dtypes::float4_e2m1fn` |

## Relation to the existing checkpoints

| Checkpoint | Status |
|---|---|
| 1.1 Profiling | Not affected; its hotspot (distance loop in `get_*_NN`) is the code to convert |
| 1.2 Code versions × gcc flags | Not affected (double and float only) |
| 1.3 CPU optimizations | Not affected (double and float only); the CPU evaluation of the formats is part of the checkpoint 2 work |
| 2 and 3 ARM + FPGA | Replaced by the low-precision tasks. The FPGA is still used for one format (LP-7); we assume a Vitis HLS evaluation (resources, latency, clock) of the distance kernel is enough, without the full ARM + FPGA system (question 1 below) |

## Metrics per format, scenario and K

- Accuracy (%) and agreement with double (%)
- Execution time and throughput (inferences/s)
- Power, energy, energy efficiency (inferences/mJ)
- Memory footprint of the training set (bytes)
- FPGA, for the chosen format: resources (LUT, FF, DSP, BRAM), maximum clock frequency, latency (clock cycles)

## Open questions for the professors

On hold: the meeting has not happened yet (2026-12-27).

1. Is a Vitis HLS evaluation of the distance kernel (resources, latency, clock) enough for LP-7, or is the full ARM + FPGA system still expected?
2. Is mixed precision (low-precision storage, wider accumulator) acceptable, or must every operation be in the target format?
3. Which FP8 variant: E4M3, E5M2, or both?
4. If FP4 (or FP8) loses most of the accuracy, is it acceptable to rescale or re-center the features to make better use of the format?
5. Is emulated arithmetic acceptable for the CPU performance results, given the CPU has no native support for these formats?
