# Low-precision floating-point formats: library survey

Survey of C/C++ libraries for the formats in [low-precision-requirements.md](low-precision-requirements.md) (requirement LP-2), done on 2026-12-27 and corrected the same day after two independent reviews.
The kNN needs five operations: conversion from and to float, subtraction, multiplication, addition and comparison.

## Recommendation

Accepted on 2026-12-27.

| Format | Type | Pure kernel (every operation in the format) | Mixed kernel (arithmetic in float) |
|---|---|---|---|
| FP16 | GCC `_Float16`, always with `-fexcess-precision=16` | computed in float, rounded to FP16 after each operation (F16C instructions) | convert to float |
| BF16 | `Eigen::bfloat16` | computed in float, rounded to BF16 after each operation (integer operations) | convert to float |
| FP8 E4M3, E5M2 | `ml_dtypes::float8_e4m3fn`, `float8_e5m2` | lookup tables built from the library | table of squared differences in float |
| FP4 E2M1 | `ml_dtypes::float4_e2m1fn` | lookup tables built from the library | table of squared differences in float |

The pure FP16 and BF16 kernels do not use the operators of the types, because rounding this way is faster. The distances are the same, bit by bit, as with the operators of `Eigen::half` and `Eigen::bfloat16` ([lowprec_test.cpp](../scripts/lowprec_test.cpp)).

- **[ml_dtypes](https://github.com/jax-ml/ml_dtypes)** defines the FP8 and FP4 arithmetic: it converts the data, fills the tables and is the reference for the tests. Its operators are too slow for the inner loop.
- **Lookup tables:** an 8-bit format has only 256 values, so two 256 × 256 byte tables (squared difference, and addition) cover the whole pure distance. They gave the same distances as the library, about 50-65× faster for FP8 and 18-40× for FP4 with the points in the inner loop.
- **[Eigen](https://gitlab.com/libeigen/eigen)** is needed by ml_dtypes anyway, and its BF16 is the fastest one when the points are in the inner loop.
- **`_Float16`** needs no library, works in C and is faster than `Eigen::half` in the pure kernel. `Eigen::half` is equally correct and can be used as a cross-check.

Both kernels are built for every format: see the [design decisions](low-precision-requirements.md#design-decisions).
Download the libraries, at the commits used, with `python scripts/get_lowprec_libs.py`.

## Candidates

| Library | Language, licence | Last commit seen | FP16 | BF16 | FP8 | FP4 | Verdict |
|---|---|---|---|---|---|---|---|
| GCC 13.2 built-in types | C and C++ | - | yes | yes | no | no | **Recommended** (FP16), with `-fexcess-precision=16` |
| [Eigen](https://gitlab.com/libeigen/eigen) | C++, header-only, MPL-2.0 | active | yes | yes | no | no | **Recommended** (BF16) |
| [ml_dtypes](https://github.com/jax-ml/ml_dtypes) | C++17, header-only (needs Eigen), Apache-2.0 | 2026-12-21 | through Eigen | through Eigen | yes | yes | **Recommended** (FP8, FP4), with lookup tables in the kernel |
| [Universal](https://github.com/stillwater-sc/universal) | C++20, header-only, MIT | 2026-12-26 | not tested | not tested | yes | yes | Correct, but slower than ml_dtypes (about 7× in FP8, 2.5× in FP4) |
| [CPFloat](https://github.com/north-numerical-computing/cpfloat) | C, header-only, LGPL-2.1 | 2026-12-14 | yes | yes | yes | yes | Correct, but values stay stored as float |
| [FloatX](https://github.com/oprecomp/FloatX) | C++, header-only, Apache-2.0 | 2020-01-24 | not tested | yes | no (not OCP) | no (not OCP) | Rejected |
| [FlexFloat](https://github.com/oprecomp/flexfloat) | C with a C++ wrapper, Apache-2.0 | 2023-04-02 | - | - | - | - | Not tested: FloatX's README describes itself as a superset of it |
| [Berkeley SoftFloat 3](https://github.com/ucb-bar/berkeley-softfloat-3) | C | 2026-12-18 | - | - | - | - | Not tested: an IEEE 754 implementation, without the OCP FP8 and FP4 formats |
| [Maratyszcza/FP16](https://github.com/Maratyszcza/FP16) | C, header-only, MIT | 2026-06-20 | - | - | - | - | Not tested: conversion only, no arithmetic |

## Tests

Each tested library was built with the project's compiler (GCC 13.2, MinGW-w64), with `-march=native` at `-O2` and `-Ofast`:

- **Conversion:** 6002 values between -9 and 9, compared with an independent reference (round to nearest, ties to even, with subnormals, saturating).
- **Pure distance:** 20480 squared distances of 43 features, with every subtraction, multiplication and addition rounded to the format, compared with the same reference.
- **Independent re-test:** a reviewer wrote new tests from scratch. All pairs of FP8 and FP4 values were exact in every operation, and so were 150,000 random pairs per operation in the 16-bit types.
- **Speed:** time per feature of the pure kernel, and of a mixed kernel (features stored in the format, converted to float, arithmetic in float).

Versions tested: ml_dtypes `2bccc31`, with the newest Eigen of that day instead of the one ml_dtypes pins (`e705485`). Use the pinned one in the project.
All tests ran outside the repository. The times are only good for comparing libraries, not for the report.

### Correctness and storage

| Type | Bytes per value | Conversion errors | Pure distance errors | Largest value | 4 × the largest value becomes |
|---|---|---|---|---|---|
| GCC `_Float16` | 2 | 0 | 0 | 65504 | infinity |
| GCC `__bf16` | 2 | 0 | 0 | 3.39 × 10³⁸ | infinity (tested with infinity as input) |
| `Eigen::half` | 2 | 0 | 0 | 65504 | infinity |
| `Eigen::bfloat16` | 2 | 0 | 0 | 3.39 × 10³⁸ | infinity (tested with infinity as input) |
| ml_dtypes `float8_e4m3fn` | 1 | 0 | 0 | 448 | **NaN** |
| ml_dtypes `float8_e5m2` | 1 | 0 | 0 | 57344 | infinity |
| ml_dtypes `float4_e2m1fn` | 1 | 0 | 0 | 6 | 6 (saturates) |
| Universal `e4m3_saturating`, `e5m2_saturating`, `e2m1` | 1 | 0 | 0 | 448, 57344, 6 | saturates |
| CPFloat, all five formats | 4 (float) | 0 | 0 | as configured | saturates (configurable) |
| FloatX `floatx<4,3>` (double backend) | 8 | 0 | 0 | below 448 | infinity (448 already overflows) |
| FloatX `floatx<2,1>` (double backend) | 8 | **1834 of 6002** | **17194 of 20480** | below 6 | infinity (6 already overflows) |

The results were the same at `-O2` and `-Ofast`.
The GCC types are only exact here because the test rounds each operation in its own statement; see "Traps" below.

### Speed (ns per feature)

WISDM data, pinned to one P-core, median of 11 repetitions, `-Ofast -march=native`.
"Row" has the features in the inner loop, like the original code; "column" has the points in the inner loop, like `KNN_SIMD=1`.

| Type | Pure, row | Pure, column | Mixed, row | Mixed, column |
|---|---|---|---|---|
| float (reference) | 0.06 | 0.04 | 0.06 | 0.04 |
| GCC `_Float16` | 3.0 | 2.2 | 0.73 | 0.36 |
| `Eigen::half` | 5.2 | 3.0 | 0.73 | 0.38 |
| GCC `__bf16` | 1.6 | 4.4 | 0.68 | 1.6 |
| `Eigen::bfloat16` | 3.5 | 0.22 | 0.08 | 0.055 |
| ml_dtypes E4M3 / E5M2 | 20 / 18 | 19 / 17 | 2.3 / 2.0 | 1.7 / 1.4 |
| ml_dtypes E2M1 | 7.6 | 5.9 | 1.7 | 1.0 |
| **Lookup table, FP8 and FP4** | 0.84 | **0.32-0.35** | 0.27 | not measured |
| Own vectorised decoder | not measured | 0.69 | 0.36 | 0.16 |
| CPFloat | not measured | 5.0-7.7 | not measured | not measured |

A second run of the pure column kernel on synthetic data gave 0.29-0.33 for the tables and 19, 17 and 13 for ml_dtypes E4M3, E5M2 and E2M1. The E2M1 time (13 against 5.9) was not explained.

The first version of this survey had an unpinned speed table with unequal repetitions, features in the inner loop for most libraries, and no lookup tables. It made CPFloat and FP8 look worse than they are, and has been replaced.

## What this means for the project

- **No low-precision version tested in this survey was faster than float.** The arithmetic is emulated, as the requirements document expected. Mixed BF16 comes close; the pure FP8 and FP4 tables are about 7× slower than float, instead of hundreds of times slower with the library's operators.
  The final kernels are faster than these prototypes: see [results/README.md](../results/README.md#time-and-energy).
- **Do not use FloatX for FP8 and FP4.** It reserves the highest exponent for infinity and NaN, as IEEE 754 does, so its E4M3 and E2M1 are not the OCP formats. It also stores each value in its backend type (8 bytes here), and its `float` backend stopped with a failed assertion in every format tried.
- **FP4 takes 1 byte per value in every library tested.** Reaching 4 bits means packing two values per byte ourselves; otherwise FP4 uses as much memory as FP8.
- **In the pure kernels the problem is stagnation, not overflow.** The running sum stops growing once the terms are smaller than half its spacing: adding ones stops at 16 in E4M3, 8 in E5M2 and 4 in FP4. On the real data no E4M3 distance exceeded 16 in the pure kernel (26.6 with exact arithmetic), far below 448.
- **In FP8, overflow only matters if the features are rescaled.** ml_dtypes turns an E4M3 overflow into NaN, and comparisons with NaN are false, so with float comparisons that training point would never be chosen as a neighbour. The final kernels compare bit patterns instead, which puts it after every finite distance. FP4 saturates at 6. The [OCP MX specification](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf) requires support for rounding to nearest even in FP4 and for saturation; for FP8 it requires both a saturating and a non-saturating mode.
- **The libraries are C++, the kNN is C.** The current sources build with `g++ -x c++ -fpermissive` and gave the same class as the original for every instance (WISDM, K = 3, float). Without `-fpermissive`, the build stops at an uncast `malloc` in `timer.c`. The alternative is to keep the project in C and put only the low-precision kernel in a C++ file.
- **CPFloat is the fallback if the code must stay in C.** It works on arrays, so it needs the points in the inner loop, as in `KNN_SIMD=1`. Its parameter check rejected the E2M1 settings (code 3, invalid `emax`), although the results were correct.
- **FPGA:** these libraries are for the CPU, and Vitis HLS's own type does not cover every format. According to [UG1399 2026.2](https://docs.amd.com/r/en-US/ug1399-vitis-hls/Arbitrary-Precision-Floating-Point-Library-ap_float-int-W-int-E), `ap_float<W, E>` ([since version 2024.2](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/vitis/vitis-hls.html)) needs 4 to 16 exponent bits and 4 to 64 mantissa bits, rounds subnormals to 0, and lists only Versal and UltraScale+ devices:

  | Format | `ap_float` |
  |---|---|
  | FP16, BF16 | Fits, without subnormals |
  | FP8 E4M3 | Unclear: fits only if the mantissa limit counts the implicit bit. No subnormals |
  | FP8 E5M2 | Does not fit (mantissa too small) |
  | FP4 E2M1 | Does not fit (exponent too small); its value 0.5 is also a subnormal |

  The other formats need our own operators or tables, checked against ml_dtypes, or another HLS library. Found but not tested: [CuFP](https://github.com/FahimeHajizadeh/Custom-Float-HLS), [template-hls-float](https://github.com/template-hls/template-hls-float) and [ac_types](https://github.com/hlslibs/ac_types).

## Traps

- **GCC's 16-bit types skip a rounding by default.** In `acc += diff * diff`, the pattern used in `knn.c`, the product is kept in float. About a third of the pure distances then differ from true FP16 or BF16. With `-fexcess-precision=16`, none did.
- **`-D K=3` breaks the Eigen headers**, because Eigen uses `K` as a template parameter name. Wrapping the includes in `#pragma push_macro("K")`, `#undef K` and `#pragma pop_macro("K")` fixes it.
- **`-Ofast` disables NaN checks** such as `x != x` for float and the GCC types. The `<` comparisons of the neighbour selection still worked in every type tested.
