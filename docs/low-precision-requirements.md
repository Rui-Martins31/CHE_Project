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
  The test data is normalized with the training minimum and maximum, so it ranges from -0.07 to 1.36 in WISDM (74 values outside [0, 1]) and from -0.48 to 1.50 in PAMAP2 (69 values).
  With few mantissa bits the features collapse into a handful of values (in FP4 the training features are only 0, 0.5 or 1), so a large accuracy loss is expected for FP8 and FP4.
  That is a valid result and must be reported.
  An option rescales the features for FP4: see [below](#fp4-with-rescaled-features).
- **The distance sum can stagnate in the format.**
  The squared Euclidean distance sums 43 (WISDM) or 90 (PAMAP2) small terms. In FP8 and FP4 the sum stops growing when the next term is less than half the spacing at that size, so many training points can end up with the same distance.
  Overflow is not a problem in the 16-bit and 8-bit formats with the current normalization (the largest pure E4M3 distance is 16, against a maximum of 448).
  In pure FP4, without rescaling, the sum does go over the maximum: it saturates at 6 in 2 of the 23.4 million WISDM distances and 5246 of the 6.2 million PAMAP2 ones (3 test instances in total). No class changes, because those points are far from being the nearest.
  With rescaled features almost every pure FP4 distance saturates.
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
  Each operation is rounded on its own, with no fused multiply-add in either kernel (`-ffp-contract=off`), so the kernels give the same result with any compiler flags.
  The normalization before the conversion is not covered: with `-Ofast` it can change the last bits of a test feature. That changes no class in these versions, but it matters [with rescaled features](#compiler-flags).
- **Overflow:** the behaviour of each library type is kept (infinity in FP16, BF16 and E5M2, NaN in E4M3, 6 in E2M1). An infinite or NaN distance counts as farther than every finite one, but it can still be chosen when there are fewer than K finite ones, so K neighbours always vote.
  With the current normalization only pure FP4 reaches its maximum: see [above](#what-this-means-for-the-knn).
  With rescaled features the conversion of a few FP4 test values also saturates, in both kernels. The FPGA version must saturate too, to give the same distances.
- **Ties:** the training point with the lowest index wins, as in the original code. This matters here, because low-precision distances are often equal.
- **Square root:** never computed (`USE_SQRT` is ignored). It does not change the order of the distances.
- **Vote:** unchanged, `plurality_voting_3` for K = 3 and `plurality_voting` otherwise.
- **FP4 storage:** two values per byte. One value per byte would use as much memory as FP8 and hide the only advantage of the format.
- **Features are not rescaled by default.** FP4 has an option to rescale them, `LP_RESCALE=1`, designed in the [next section](#fp4-with-rescaled-features). The other formats do not.

| `DT` | Format | Type |
|---|---|---|
| 1, 2 | double, float | unchanged, exact |
| 3 | FP16 | `_Float16` |
| 4 | BF16 | `Eigen::bfloat16` |
| 5 | FP8 E4M3 | `ml_dtypes::float8_e4m3fn` |
| 6 | FP8 E5M2 | `ml_dtypes::float8_e5m2` |
| 7 | FP4 E2M1 | `ml_dtypes::float4_e2m1fn` |

## FP4 with rescaled features

Decided on 2027-01-02, before the implementation. This section is the specification of the option.
Implemented, checked and measured on the same day: see the [results](../results/README.md#fp4-with-rescaled-features).
The numbers describing the features were computed from the data files. Those marked "prototype" come from throwaway scripts, not in the repository: they are expectations, not results.

### Purpose

The normalized training features lie in [0, 1], where FP4 only has the values 0, 0.5 and 1, although it can represent 15 different values from -6 to 6.
Mapping [0, 1] to [-6, 6] before the conversion uses all of them, with the same 4 bits per feature.
Only FP4 is rescaled. The other formats, the FPGA and new optimizations of the kernels are out of scope.

### Build option

| `LP_RESCALE` | Meaning |
|---|---|
| 0 (default) | No rescaling: the program is the same as before |
| 1 | Features rescaled to [-6, 6] before the conversion to FP4, for both values of `LP_KERNEL` |

- It is a Makefile variable (`LP_RESCALE ?= 0`) passed as `-D LP_RESCALE=$(LP_RESCALE)`, with the same default in `params.h`.
- `params.h` stops the build with `#error` if `LP_RESCALE` is not 0 or 1, or if it is 1 and `DT` is not 7. It is checked there because `lowprec.cpp` is not compiled for double and float.
- With `LP_RESCALE=1` the Makefile adds `-fno-fast-math -ffp-contract=off` at the end of `CFLAGS`, for the reasons given [below](#compiler-flags).
- With `LP_RESCALE=1` the program prints `kNN: data type used = FP4 E2M1, mixed kernel, features rescaled to [-6, 6]` (or `pure kernel`).
- With 0 the code and the output do not change: the map is removed at compile time (`#if LP_RESCALE == 1`), so the measurements in `results/lowprec.csv` stay valid.

### Formula

For each normalized feature `x` (float), of the training set and of the test instance alike:

```c
float scaled = 12.0f * x - 6.0f;   // two float operations, each rounded to nearest, ties to even
```

1. `p = 12 * x`, rounded to float.
2. `scaled = p - 6`, rounded to float. No fused multiply-add, no double, and not `12 * (x - 0.5)`.
3. `scaled` is rounded to the nearest FP4 value. Ties go to the value with an even code.
   The codes 0 to 7 are 0, 0.5, 1, 1.5, 2, 3, 4, 6, so the ties go: 0.25 to 0, 0.75 to 1, 1.25 to 1, 1.75 to 2, 2.5 to 2, 3.5 to 4 and 5 to 4. Negative values are symmetric.
4. Values above 6 become 6, and values below -6 become -6.

A negative value that rounds to zero is stored as -0 (code 8). It behaves as 0 in every operation, so stored features are compared by value, not by code.

The order of the operations matters, because `scaled` can fall on a tie.
In the data it changes one stored value: WISDM test instance 789, feature 22 (both counted from 0), `x = 0.47916666f`. The steps above give -0.25, a tie that goes to 0. A fused multiply-add, or `12 * (x - 0.5)`, gives -0.25000012, which goes to -0.5.
In the prototype no class changes, so comparing classes does not reveal this mistake. The conversion is tested on its own, with these values:

| `x` (float) | `scaled` | FP4 | Case |
|---|---|---|---|
| -0.48 | -11.76 | -6 | saturates |
| 0 | -6 | -6 | |
| 0.0625 | -5.25 | -6 | |
| 0.1 | -4.8 | -4 | |
| 0.25 | -3 | -3 | exact |
| 0.4375 | -0.75 | -1 | tie |
| 0.47916666 | -0.25 | 0 | tie only with the order above |
| 0.5 | 0 | 0 | |
| 0.5625 | 0.75 | 1 | tie |
| 0.75 | 3 | 3 | exact |
| 0.9 | 4.8 | 4 | |
| 0.95 | 5.4 | 6 | |
| 1 | 6 | 6 | |
| 1.36 | 10.32 | 6 | saturates |

### Where it is applied

- In `encode()` of `lowprec.cpp`, just before the conversion. `set_train` and `lp_set_query` both use it, so the two sets cannot be treated differently.
- The normalization code does not change, and neither do the float features in the `Point` structures.
- The training set is rescaled once, before the timer starts. The test instance is rescaled inside the timed loop, as part of its conversion.
- The tables are indexed by FP4 codes and already cover every pair of codes.
- **The kernels do not change.** The mixed AVX2 kernel adds squares in 16-bit integers that count quarters. The largest difference is 6 - (-6) = 12, so the largest square is 144, or 576 quarters, and the largest sum is 90 × 576 = 51840 (PAMAP2), below 65535. The `static_assert` in the code already uses this bound.

#### Compiler flags

`x` must be the result of `(value - min) / (max - min)` with each of the three float operations rounded to nearest, and steps 1 and 2 must not be fused.
With rescaling the last bit of `x` matters, because 375 WISDM test values fall exactly on a tie.
The flags of `lowprec.cpp` are not enough with the flags used for the measurements, `-Ofast -march=native -flto`. Two problems appeared in prototype builds:

- `-Ofast` includes `-ffast-math`, which lets GCC compute the division in `features.c` in another way. One class was then different from `-O2` (WISDM, K = 3, mixed kernel, test instance 3143: class 4 instead of 5).
- With only `-fno-fast-math` added to the C files, the program linked with `-flto` used a fused multiply-add for the map, although `lowprec.cpp` has `-ffp-contract=off`. No class changed, but the value of instance 789 above was stored wrongly.

So with `LP_RESCALE=1` the Makefile adds `-fno-fast-math -ffp-contract=off` to `CFLAGS`, after `OPT`, for every file and for the link.
With both flags, the prototype stores the values and gives the classes of this specification.
The only float arithmetic outside `lowprec.cpp` in the timed loop of an FP4 build is the normalization, so the time should not change noticeably.
The flags do let GCC inline the kernels into `main`, so a small time difference from FP4 without rescaling is not necessarily caused by the rescaling.
The flags are not added when `LP_RESCALE` is 0, to leave those versions as they are.

### Effect on the features

The training features are all inside [0, 1], so none of them saturates.
Test values outside [0, 1] saturate, so how far outside they are is lost:

| | Test values outside [0, 1] | Below 0 | Above 1 | Share of the test values | Test instances with at least one |
|---|---|---|---|---|---|
| WISDM | 74 | 11 | 63 | 0.05 % of 136009 | 63 of 3163 (2.0 %) |
| PAMAP2 | 69 | 23 | 46 | 0.08 % of 90720 | 40 of 1008 (4.0 %) |

Without rescaling they do not saturate, but most are rounded to 0 or 1 anyway: only 4 (WISDM) and 9 (PAMAP2) are stored as -0.5 or 1.5.

FP4 values are not evenly spaced: neighbouring values are 1/24 apart in `x` around 0.5, but 1/6 apart next to 0 and 1.
The data does not match this well. The values -6 and -4 (`x` up to 0.208) hold 62.8 % of the WISDM training features and 27.7 % of the PAMAP2 ones.
It is still much finer than the 3 values, 0.5 apart, used without rescaling.

Share of the training features stored as each value, in %:

| | -6 | -4 | -3 | -2 | -1.5 | -1 | -0.5 | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WISDM | 33.6 | 29.2 | 10.5 | 6.3 | 3.6 | 3.2 | 2.6 | 1.8 | 1.4 | 1.1 | 0.9 | 1.3 | 1.4 | 2.5 | 0.6 |
| PAMAP2 | 16.0 | 11.7 | 6.5 | 5.3 | 4.1 | 6.5 | 6.9 | 8.4 | 7.0 | 6.2 | 4.4 | 5.1 | 4.8 | 5.1 | 1.7 |

Without rescaling, the values 0, 0.5 and 1 hold 68.7, 27.5 and 3.8 % in WISDM and 31.1, 59.8 and 9.1 % in PAMAP2.

### Expected results (prototype)

Written before the implementation. The measured accuracy and agreement are equal to the ones below in all 12 cases, and the time is about the same, as expected.

In exact arithmetic the map multiplies every squared distance by 12² = 144 and the neighbours stay the same, so the distances are not divided afterwards.
The classes change only because the features are rounded to a different and finer set of values.

**Mixed kernel.** The sum is exact, so the finer features should bring the accuracy close to float:

| | WISDM K = 3 | K = 5 | K = 20 | PAMAP2 K = 3 | K = 5 | K = 20 |
|---|---|---|---|---|---|---|
| Accuracy (%) | 74.68 | 75.69 | 76.04 | 76.09 | 76.69 | 78.17 |
| Agreement with double (%) | 88.1 | 90.5 | 93.0 | 91.6 | 91.9 | 94.9 |

- Different distances per test instance (median): 1591 in WISDM and 2726 in PAMAP2, against 27 and 63 without rescaling.
- Instances with a tie between neighbours 3 and 4: 7.8 % and 3.7 %, against 84.7 % and 75.5 %.

**Pure kernel.** Rescaling should make it worse, not better:

- The features are 12 times larger, but the sum still cannot pass 6. A single stored difference of 3 or more (0.25 in `x`) already gives the largest distance, because 3² = 9 saturates.
- All but 10 of the 23.4 million WISDM distances, and all but 743 of the 6.2 million PAMAP2 ones, end at 6. Nearly every instance then gets the first K points of the training file as neighbours.
- Every test instance gets the same class (WISDM K = 3: one of two classes). Accuracy for K = 3, 5 and 20: 30.41, 30.38 and 38.95 % in WISDM, and 8.73 % in PAMAP2 for every K. Agreement with double: 30.3, 30.8 and 40.9 %, and 8.4, 8.3 and 8.0 %.

It is still built and measured, because it shows that rescaling alone is not enough: it also needs a wider accumulator.

**Time and memory.** The memory is the same. The timed loop has one more multiplication and subtraction per feature of the test instance, so the time should be about the same.

### Checks

All must pass before anything is measured.

| Check | What must hold |
|---|---|
| Build errors | `DT=2 LP_RESCALE=1`, `DT=5 LP_RESCALE=1` and `DT=7 LP_RESCALE=2` do not build; `DT=7 LP_RESCALE=1` builds with both kernels |
| Library test ([lowprec_test.cpp](../scripts/lowprec_test.cpp)), both data sets, both kernels, `-O2` and `-Ofast -march=native` | Every row of the [test values](#formula) and all 14 ties (±0.25 to ±5) are stored correctly, as training and as test features. Every distance is equal, bit by bit, to the one computed with the operators of ml_dtypes. 8 new builds |
| Independent Python version ([lowprec_oracle.py](../scripts/lowprec_oracle.py)), both data sets, both kernels, K = 3, 5, 20, at `-O2`, `-O2 -march=native` and `-Ofast -march=native -flto` with one thread, and at `-O2` with `KNN_OMP_THREADS=1` and 4 threads | The class of every test instance is identical: 48 new comparisons |
| No fused operations | `objdump -d` of the program built with `LP_RESCALE=1` and `-Ofast -march=native -flto` shows no `vfmadd`, `vfmsub`, `vfnmadd` or `vfnmsub`, for both data sets, both kernels and K = 3, 5, 20. The library test is built without `-flto`, and equal classes do not prove it |
| Option off | The existing 280 checks still pass |
| Double and float (`scripts/verify.py`) | 12 of 12 exact in each of the 4 builds used before: `-O2`, `-O2 -march=native`, `-Ofast -march=native -flto`, and the last one with `KNN_SIMD=1` |

`python scripts/lowprec_eval.py --check` runs the library test and the Python comparison with the option off and on: 280 + 56 = 336 checks.

Library test with the option on:
- The reference applies steps 1 to 4 itself. It must not call `encode()`.
- The random values `y` are drawn as now, in the range of the format, and the feature given to the kernel is `(y + 6.0f) / 12.0f` in float. Drawing `x` directly would make almost every value saturate. The 14 ties are reached exactly this way.

Python version with the option on:
- It is written from this document, not from the C++ code.
- Interface: `classes(scenario, "e2m1", kernel, rescale=True)`, and `--rescale` on the command line. The default is `False`, and `True` with another format is an error.
- The map is done on float32 arrays with float32 constants, in two steps.
- The conversion must saturate (the current script stops at a feature above the largest value). In the pure kernel it is enough to limit the final sum to 6, as now: the sum never decreases, and a difference or square above 6 already takes it there.
- The cached results need their own name, which the clean-up of the old ones does not match, such as `wisdm_e2m1-rescaled_pure_...`.

### Measurements and results

The existing files `results/lowprec.csv`, `lowprec.md` and `lowprec_previous.csv` are not changed: times from different sessions should not be mixed in one table.

- Command: `python scripts/lowprec_eval.py --rescale`, with the same method as before (one P-core, AC power, `-Ofast -march=native -flto`, 2 rounds of 5 runs in random order).
- Output: `results/lowprec_rescale.csv` and `results/lowprec_rescale.md`, with the same columns as the existing ones. `--rescale` must refuse to write to `lowprec`. The `.md` says that the rescaled versions are built with `-fno-fast-math -ffp-contract=off` in every file.
- Versions, all measured in the same session, for both data sets and K = 3, 5, 20 (36 in total):

  | `format` | `version` |
  |---|---|
  | `float` | `blocked`, `simd` |
  | `e2m1` | `pure`, `mixed` |
  | `e2m1` | `pure_rescaled`, `mixed_rescaled` |

- Reported: accuracy, agreement with double, memory, time, power and energy. Speedups are against the best float version of the same file.
- The accuracy and agreement of `float`, `pure` and `mixed` must be equal to those in `lowprec.csv`. A difference means an error.
- In the earlier measurements, repeated medians differed by up to 9 % in time and 31 % in energy. Smaller differences than these are not reported as gains or losses.
- Analysis: a new subsection, "FP4 with rescaled features", in the low-precision section of [results/README.md](../results/README.md#low-precision-formats-checkpoints-23-and-24). The existing FP4 rows keep their values, and the limitation that says rescaling was not evaluated is replaced by a link to it.
- The option is also added to the build instructions in the main [README.md](../README.md#building-and-running).

### Still open

- Whether the professors accept rescaled features ([question 4](#open-questions-for-the-professors)).
- Whether another map would suit the data better, since most WISDM features are near 0, where this one is coarsest. Not planned.
- Whether the FPGA version, if it uses FP4, would rescale. The map must then also be computed there, or before sending the data.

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
   Until this is answered, FP4 without rescaling stays the main result, and FP4 [with rescaling](#fp4-with-rescaled-features) is reported separately.
5. Is emulated arithmetic acceptable for the CPU performance results, given the CPU has no native support for these formats?
