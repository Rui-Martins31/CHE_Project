# Final table (checkpoint 1.3)

Measured 2026-12-12 with scripts/final_table.py (AC 75%). Time and energy are medians of the kNN loop (Intel RAPL package energy, measure.ps1, one P-core). Every version listed is exact: same class as the original code for every instance.

## Best version per scenario and K

| Benchmark | K | Type | Fastest version | Throughput (inferences/s) | Most energy-efficient version | Energy efficiency (inferences/mJ) | Original -O2 (inf/s, inf/mJ) |
|---|---|---|---|---|---|---|---|
| kNN - WISDM | 3 | double | blocked `-Ofast -march=native -flto` | 40734 | blocked `-Ofast -march=native -flto` | 2.38 | 10401, 0.57 |
| kNN - WISDM | 3 | float | blocked `-Ofast -march=native -flto` | 60076 | blocked `-Ofast -march=native -flto` | 3.76 | 11648, 0.62 |
| kNN - WISDM | 5 | double | blocked `-Ofast -march=native -flto` | 40892 | blocked `-Ofast -march=native -flto` | 1.95 | 8147, 0.52 |
| kNN - WISDM | 5 | float | blocked `-Ofast -march=native -flto` | 59232 | blocked `-Ofast -march=native -flto` | 3.70 | 8714, 0.59 |
| kNN - WISDM | 20 | double | blocked `-Ofast -march=native -flto` | 42005 | blocked `-Ofast -march=native -flto` | 2.14 | 4373, 0.29 |
| kNN - WISDM | 20 | float | blocked `-Ofast -march=native -flto` | 51895 | blocked `-Ofast -march=native -flto` | 3.28 | 4515, 0.32 |
| kNN - PAMAP2 | 3 | double | blocked `-Ofast -march=native -flto` | 10338 | simd `-Ofast -march=native -flto` | 0.56 | 5262, 0.30 |
| kNN - PAMAP2 | 3 | float | blocked `-Ofast -march=native -flto` | 39842 | blocked `-Ofast -march=native -flto` | 2.56 | 5432, 0.35 |
| kNN - PAMAP2 | 5 | double | blocked `-Ofast -march=native -flto` | 10386 | blocked `-Ofast -march=native -flto` | 0.57 | 4654, 0.26 |
| kNN - PAMAP2 | 5 | float | blocked `-Ofast -march=native -flto` | 39222 | blocked `-Ofast -march=native -flto` | 2.76 | 4886, 0.31 |
| kNN - PAMAP2 | 20 | double | blocked `-Ofast -march=native -flto` | 10070 | simd `-O2 -march=native` | 0.52 | 3275, 0.22 |
| kNN - PAMAP2 | 20 | float | blocked `-Ofast -march=native -flto` | 35493 | blocked `-Ofast -march=native -flto` | 1.93 | 3407, 0.22 |

## All measurements

| Scenario | K | Type | Version | Flags | Time (s) | Energy (J) | Power (W) | inf/s | inf/mJ | Speedup vs original -O2 | Exact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| wisdm | 3 | float | original | `-O2` | 0.2716 | 5.062 | 18.7 | 11648 | 0.62 | 1.00 | yes |
| wisdm | 3 | float | original | `-O2 -march=native` | 0.4782 | 6.997 | 14.6 | 6615 | 0.45 | 0.57 | yes |
| wisdm | 3 | float | original | `-Ofast -march=native -flto` | 0.0677 | 1.067 | 15.7 | 46721 | 2.96 | 4.01 | yes |
| wisdm | 3 | float | blocked | `-O2` | 0.3575 | 5.730 | 16.0 | 8848 | 0.55 | 0.76 | yes |
| wisdm | 3 | float | blocked | `-O2 -march=native` | 0.4625 | 7.083 | 15.2 | 6840 | 0.45 | 0.59 | yes |
| wisdm | 3 | float | blocked | `-Ofast -march=native -flto` | 0.0527 | 0.840 | 15.9 | 60076 | 3.76 | 5.16 | yes |
| wisdm | 3 | float | simd | `-O2` | 0.1036 | 1.869 | 17.9 | 30531 | 1.69 | 2.62 | yes |
| wisdm | 3 | float | simd | `-O2 -march=native` | 0.0903 | 1.381 | 16.1 | 35008 | 2.29 | 3.01 | yes |
| wisdm | 3 | float | simd | `-Ofast -march=native -flto` | 0.0529 | 0.954 | 17.5 | 59792 | 3.32 | 5.13 | yes |
| wisdm | 3 | double | original | `-O2` | 0.3041 | 5.552 | 17.7 | 10401 | 0.57 | 1.00 | yes |
| wisdm | 3 | double | original | `-O2 -march=native` | 0.4967 | 7.471 | 15.1 | 6368 | 0.42 | 0.61 | yes |
| wisdm | 3 | double | original | `-Ofast -march=native -flto` | 0.0965 | 1.768 | 16.3 | 32760 | 1.79 | 3.15 | yes |
| wisdm | 3 | double | blocked | `-O2` | 0.2853 | 5.383 | 18.8 | 11088 | 0.59 | 1.07 | yes |
| wisdm | 3 | double | blocked | `-O2 -march=native` | 0.4824 | 6.727 | 14.0 | 6556 | 0.47 | 0.63 | yes |
| wisdm | 3 | double | blocked | `-Ofast -march=native -flto` | 0.0776 | 1.332 | 16.4 | 40734 | 2.38 | 3.92 | yes |
| wisdm | 3 | double | simd | `-O2` | 0.2084 | 3.406 | 16.1 | 15174 | 0.93 | 1.46 | yes |
| wisdm | 3 | double | simd | `-O2 -march=native` | 0.1338 | 2.494 | 18.1 | 23649 | 1.27 | 2.27 | yes |
| wisdm | 3 | double | simd | `-Ofast -march=native -flto` | 0.1059 | 1.972 | 18.6 | 29868 | 1.60 | 2.87 | yes |
| wisdm | 5 | float | original | `-O2` | 0.3630 | 5.355 | 14.7 | 8714 | 0.59 | 1.00 | yes |
| wisdm | 5 | float | original | `-O2 -march=native` | 0.5730 | 8.144 | 14.2 | 5520 | 0.39 | 0.63 | yes |
| wisdm | 5 | float | original | `-Ofast -march=native -flto` | 0.1588 | 2.482 | 15.6 | 19912 | 1.27 | 2.29 | yes |
| wisdm | 5 | float | blocked | `-O2` | 0.2589 | 4.555 | 17.6 | 12217 | 0.69 | 1.40 | yes |
| wisdm | 5 | float | blocked | `-O2 -march=native` | 0.4629 | 7.054 | 15.2 | 6833 | 0.45 | 0.78 | yes |
| wisdm | 5 | float | blocked | `-Ofast -march=native -flto` | 0.0534 | 0.855 | 16.1 | 59232 | 3.70 | 6.80 | yes |
| wisdm | 5 | float | simd | `-O2` | 0.1062 | 1.964 | 18.2 | 29769 | 1.61 | 3.42 | yes |
| wisdm | 5 | float | simd | `-O2 -march=native` | 0.0783 | 1.581 | 18.7 | 40422 | 2.00 | 4.64 | yes |
| wisdm | 5 | float | simd | `-Ofast -march=native -flto` | 0.0534 | 0.928 | 17.5 | 59177 | 3.41 | 6.79 | yes |
| wisdm | 5 | double | original | `-O2` | 0.3882 | 6.128 | 15.8 | 8147 | 0.52 | 1.00 | yes |
| wisdm | 5 | double | original | `-O2 -march=native` | 0.5893 | 8.278 | 14.1 | 5367 | 0.38 | 0.66 | yes |
| wisdm | 5 | double | original | `-Ofast -march=native -flto` | 0.1847 | 2.647 | 14.3 | 17130 | 1.19 | 2.10 | yes |
| wisdm | 5 | double | blocked | `-O2` | 0.2833 | 4.861 | 16.8 | 11165 | 0.65 | 1.37 | yes |
| wisdm | 5 | double | blocked | `-O2 -march=native` | 0.4829 | 6.975 | 14.4 | 6549 | 0.45 | 0.80 | yes |
| wisdm | 5 | double | blocked | `-Ofast -march=native -flto` | 0.0774 | 1.620 | 21.0 | 40892 | 1.95 | 5.02 | yes |
| wisdm | 5 | double | simd | `-O2` | 0.2056 | 3.674 | 17.9 | 15380 | 0.86 | 1.89 | yes |
| wisdm | 5 | double | simd | `-O2 -march=native` | 0.1672 | 2.786 | 19.0 | 18918 | 1.14 | 2.32 | yes |
| wisdm | 5 | double | simd | `-Ofast -march=native -flto` | 0.1058 | 2.153 | 20.9 | 29896 | 1.47 | 3.67 | yes |
| wisdm | 20 | float | original | `-O2` | 0.7005 | 9.897 | 14.2 | 4515 | 0.32 | 1.00 | yes |
| wisdm | 20 | float | original | `-O2 -march=native` | 0.9233 | 12.517 | 13.6 | 3426 | 0.25 | 0.76 | yes |
| wisdm | 20 | float | original | `-Ofast -march=native -flto` | 0.5040 | 7.039 | 13.9 | 6276 | 0.45 | 1.39 | yes |
| wisdm | 20 | float | blocked | `-O2` | 0.2682 | 4.461 | 16.8 | 11791 | 0.71 | 2.61 | yes |
| wisdm | 20 | float | blocked | `-O2 -march=native` | 0.4743 | 7.118 | 14.9 | 6668 | 0.44 | 1.48 | yes |
| wisdm | 20 | float | blocked | `-Ofast -march=native -flto` | 0.0609 | 0.965 | 15.9 | 51895 | 3.28 | 11.49 | yes |
| wisdm | 20 | float | simd | `-O2` | 0.1128 | 1.877 | 16.7 | 28041 | 1.69 | 6.21 | yes |
| wisdm | 20 | float | simd | `-O2 -march=native` | 0.0856 | 1.386 | 16.2 | 36972 | 2.28 | 8.19 | yes |
| wisdm | 20 | float | simd | `-Ofast -march=native -flto` | 0.0638 | 1.037 | 15.7 | 49616 | 3.05 | 10.99 | yes |
| wisdm | 20 | double | original | `-O2` | 0.7234 | 10.799 | 14.9 | 4373 | 0.29 | 1.00 | yes |
| wisdm | 20 | double | original | `-O2 -march=native` | 0.9292 | 14.105 | 15.2 | 3404 | 0.22 | 0.78 | yes |
| wisdm | 20 | double | original | `-Ofast -march=native -flto` | 0.5263 | 6.742 | 12.8 | 6009 | 0.47 | 1.37 | yes |
| wisdm | 20 | double | blocked | `-O2` | 0.2910 | 5.134 | 17.7 | 10869 | 0.62 | 2.49 | yes |
| wisdm | 20 | double | blocked | `-O2 -march=native` | 0.4935 | 7.744 | 15.6 | 6409 | 0.41 | 1.47 | yes |
| wisdm | 20 | double | blocked | `-Ofast -march=native -flto` | 0.0753 | 1.478 | 19.6 | 42005 | 2.14 | 9.61 | yes |
| wisdm | 20 | double | simd | `-O2` | 0.2140 | 3.852 | 18.0 | 14780 | 0.82 | 3.38 | yes |
| wisdm | 20 | double | simd | `-O2 -march=native` | 0.1877 | 3.243 | 18.0 | 16856 | 0.98 | 3.85 | yes |
| wisdm | 20 | double | simd | `-Ofast -march=native -flto` | 0.1141 | 2.288 | 20.1 | 27721 | 1.38 | 6.34 | yes |
| pamap2 | 3 | float | original | `-O2` | 0.1855 | 2.867 | 15.4 | 5432 | 0.35 | 1.00 | yes |
| pamap2 | 3 | float | original | `-O2 -march=native` | 0.3700 | 4.998 | 13.6 | 2724 | 0.20 | 0.50 | yes |
| pamap2 | 3 | float | original | `-Ofast -march=native -flto` | 0.0292 | 0.470 | 16.2 | 34520 | 2.14 | 6.35 | yes |
| pamap2 | 3 | float | blocked | `-O2` | 0.1800 | 2.726 | 15.1 | 5598 | 0.37 | 1.03 | yes |
| pamap2 | 3 | float | blocked | `-O2 -march=native` | 0.3734 | 5.036 | 13.6 | 2700 | 0.20 | 0.50 | yes |
| pamap2 | 3 | float | blocked | `-Ofast -march=native -flto` | 0.0253 | 0.394 | 15.6 | 39842 | 2.56 | 7.33 | yes |
| pamap2 | 3 | float | simd | `-O2` | 0.0518 | 0.698 | 13.5 | 19460 | 1.44 | 3.58 | yes |
| pamap2 | 3 | float | simd | `-O2 -march=native` | 0.0435 | 0.646 | 14.3 | 23172 | 1.56 | 4.27 | yes |
| pamap2 | 3 | float | simd | `-Ofast -march=native -flto` | 0.0280 | 0.470 | 16.5 | 36000 | 2.15 | 6.63 | yes |
| pamap2 | 3 | double | original | `-O2` | 0.1915 | 3.334 | 17.4 | 5262 | 0.30 | 1.00 | yes |
| pamap2 | 3 | double | original | `-O2 -march=native` | 0.3765 | 5.291 | 14.0 | 2677 | 0.19 | 0.51 | yes |
| pamap2 | 3 | double | original | `-Ofast -march=native -flto` | 0.1055 | 1.999 | 19.0 | 9554 | 0.50 | 1.82 | yes |
| pamap2 | 3 | double | blocked | `-O2` | 0.1897 | 3.422 | 18.2 | 5315 | 0.29 | 1.01 | yes |
| pamap2 | 3 | double | blocked | `-O2 -march=native` | 0.3755 | 5.418 | 14.4 | 2684 | 0.19 | 0.51 | yes |
| pamap2 | 3 | double | blocked | `-Ofast -march=native -flto` | 0.0975 | 2.118 | 21.5 | 10338 | 0.48 | 1.96 | yes |
| pamap2 | 3 | double | simd | `-O2` | 0.1334 | 2.518 | 18.9 | 7556 | 0.40 | 1.44 | yes |
| pamap2 | 3 | double | simd | `-O2 -march=native` | 0.1051 | 2.065 | 20.2 | 9586 | 0.49 | 1.82 | yes |
| pamap2 | 3 | double | simd | `-Ofast -march=native -flto` | 0.1003 | 1.809 | 18.1 | 10055 | 0.56 | 1.91 | yes |
| pamap2 | 5 | float | original | `-O2` | 0.2063 | 3.212 | 15.5 | 4886 | 0.31 | 1.00 | yes |
| pamap2 | 5 | float | original | `-O2 -march=native` | 0.3997 | 5.492 | 13.7 | 2522 | 0.18 | 0.52 | yes |
| pamap2 | 5 | float | original | `-Ofast -march=native -flto` | 0.0535 | 0.669 | 12.5 | 18841 | 1.51 | 3.86 | yes |
| pamap2 | 5 | float | blocked | `-O2` | 0.1810 | 3.077 | 17.0 | 5568 | 0.33 | 1.14 | yes |
| pamap2 | 5 | float | blocked | `-O2 -march=native` | 0.3708 | 4.939 | 13.4 | 2719 | 0.20 | 0.56 | yes |
| pamap2 | 5 | float | blocked | `-Ofast -march=native -flto` | 0.0257 | 0.366 | 14.2 | 39222 | 2.76 | 8.03 | yes |
| pamap2 | 5 | float | simd | `-O2` | 0.0626 | 1.158 | 18.5 | 16089 | 0.87 | 3.29 | yes |
| pamap2 | 5 | float | simd | `-O2 -march=native` | 0.0369 | 0.657 | 17.5 | 27280 | 1.53 | 5.58 | yes |
| pamap2 | 5 | float | simd | `-Ofast -march=native -flto` | 0.0309 | 0.476 | 15.7 | 32621 | 2.12 | 6.68 | yes |
| pamap2 | 5 | double | original | `-O2` | 0.2166 | 3.949 | 18.2 | 4654 | 0.26 | 1.00 | yes |
| pamap2 | 5 | double | original | `-O2 -march=native` | 0.4032 | 5.945 | 14.6 | 2500 | 0.17 | 0.54 | yes |
| pamap2 | 5 | double | original | `-Ofast -march=native -flto` | 0.1300 | 2.412 | 18.3 | 7757 | 0.42 | 1.67 | yes |
| pamap2 | 5 | double | blocked | `-O2` | 0.1896 | 3.533 | 18.6 | 5316 | 0.29 | 1.14 | yes |
| pamap2 | 5 | double | blocked | `-O2 -march=native` | 0.3750 | 5.462 | 14.6 | 2688 | 0.18 | 0.58 | yes |
| pamap2 | 5 | double | blocked | `-Ofast -march=native -flto` | 0.0970 | 1.768 | 18.1 | 10386 | 0.57 | 2.23 | yes |
| pamap2 | 5 | double | simd | `-O2` | 0.1323 | 2.807 | 21.2 | 7619 | 0.36 | 1.64 | yes |
| pamap2 | 5 | double | simd | `-O2 -march=native` | 0.1060 | 1.850 | 17.4 | 9514 | 0.54 | 2.04 | yes |
| pamap2 | 5 | double | simd | `-Ofast -march=native -flto` | 0.1006 | 1.847 | 18.4 | 10025 | 0.55 | 2.15 | yes |
| pamap2 | 20 | float | original | `-O2` | 0.2959 | 4.541 | 15.3 | 3407 | 0.22 | 1.00 | yes |
| pamap2 | 20 | float | original | `-O2 -march=native` | 0.4899 | 6.905 | 14.1 | 2058 | 0.15 | 0.60 | yes |
| pamap2 | 20 | float | original | `-Ofast -march=native -flto` | 0.1451 | 2.058 | 14.3 | 6949 | 0.49 | 2.04 | yes |
| pamap2 | 20 | float | blocked | `-O2` | 0.1830 | 2.915 | 15.8 | 5508 | 0.35 | 1.62 | yes |
| pamap2 | 20 | float | blocked | `-O2 -march=native` | 0.3735 | 5.247 | 14.1 | 2698 | 0.19 | 0.79 | yes |
| pamap2 | 20 | float | blocked | `-Ofast -march=native -flto` | 0.0284 | 0.524 | 18.2 | 35493 | 1.93 | 10.42 | yes |
| pamap2 | 20 | float | simd | `-O2` | 0.0651 | 1.145 | 17.5 | 15472 | 0.88 | 4.54 | yes |
| pamap2 | 20 | float | simd | `-O2 -march=native` | 0.0404 | 0.670 | 16.0 | 24920 | 1.51 | 7.32 | yes |
| pamap2 | 20 | float | simd | `-Ofast -march=native -flto` | 0.0338 | 0.578 | 17.0 | 29778 | 1.74 | 8.74 | yes |
| pamap2 | 20 | double | original | `-O2` | 0.3078 | 4.641 | 15.1 | 3275 | 0.22 | 1.00 | yes |
| pamap2 | 20 | double | original | `-O2 -march=native` | 0.4942 | 6.737 | 13.7 | 2040 | 0.15 | 0.62 | yes |
| pamap2 | 20 | double | original | `-Ofast -march=native -flto` | 0.2213 | 3.656 | 16.5 | 4555 | 0.28 | 1.39 | yes |
| pamap2 | 20 | double | blocked | `-O2` | 0.1918 | 3.318 | 17.4 | 5257 | 0.30 | 1.60 | yes |
| pamap2 | 20 | double | blocked | `-O2 -march=native` | 0.3765 | 5.185 | 13.8 | 2678 | 0.19 | 0.82 | yes |
| pamap2 | 20 | double | blocked | `-Ofast -march=native -flto` | 0.1001 | 2.005 | 20.0 | 10070 | 0.50 | 3.07 | yes |
| pamap2 | 20 | double | simd | `-O2` | 0.1357 | 2.574 | 19.0 | 7428 | 0.39 | 2.27 | yes |
| pamap2 | 20 | double | simd | `-O2 -march=native` | 0.1090 | 1.948 | 18.0 | 9248 | 0.52 | 2.82 | yes |
| pamap2 | 20 | double | simd | `-Ofast -march=native -flto` | 0.1037 | 1.978 | 18.8 | 9725 | 0.51 | 2.97 | yes |
