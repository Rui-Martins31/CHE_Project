"""Predict the classes of the low-precision kNN with numpy, independently of the C code.

Written from the specification only (docs/low-precision-requirements.md, "Formats",
"Design decisions" and "FP4 with rescaled features"), to test the C/C++ versions against.
For each scenario, format and kernel it gives the class of every test instance for
K = 3, 5 and 20:
    pure    diff, square and running sum are each rounded to the format
    mixed   the features are stored in the format, the arithmetic is float32
The format "float" is the unchanged float32 kNN (DT=2), used to check this script.
With rescaling (e2m1 only) the features are mapped from [0, 1] to [-6, 6] before the
conversion, and the values beyond the largest one saturate.

Results are cached in knn/bin/lowprec/oracle/; editing this file or the data
invalidates them.

Examples:
    python scripts/lowprec_oracle.py                      # all 20 combinations
    python scripts/lowprec_oracle.py --scenario wisdm --format e4m3 --kernel pure
    python scripts/lowprec_oracle.py --rescale            # e2m1 with rescaled features
    python scripts/lowprec_oracle.py --self-test

From another script:
    from lowprec_oracle import classes
    classes("wisdm", "fp16", "pure")[3]                   # K = 3, one class per instance
    classes("wisdm", "e2m1", "mixed", rescale=True)[3]
"""

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "knn" / "bin" / "lowprec" / "oracle"
REF_DIR = ROOT / "knn" / "bin" / "verify" / "ref-28c8116"  # written by verify.py
DATA_FILES = ("train2_norm.dat", "test2_notnorm.dat", "min.dat", "max.dat")

# scenario: (features, classes, training points, test points), as in params.h
SCENARIOS = {"wisdm": (43, 6, 7383, 3163), "pamap2": (90, 22, 6186, 1008)}
KERNELS = ("pure", "mixed")
K_VALUES = (3, 5, 20)
CHUNK = 8  # test instances per step: the temporary arrays stay in the L2 cache


@dataclass(frozen=True)
class Format:
    exponent_bits: int
    mantissa_bits: int
    largest: float  # largest finite value
    saturates: bool = False  # overflow gives the largest value, not infinity or NaN

    @property
    def min_exponent(self):
        """Exponent of the smallest normal value: 1 - bias."""
        return 2 - 2 ** (self.exponent_bits - 1)


FORMATS = {
    "fp16": Format(5, 10, 65504.0),
    "bf16": Format(8, 7, (2 - 2.0**-7) * 2.0**127),
    "e4m3": Format(4, 3, 448.0),
    "e5m2": Format(5, 2, 57344.0),
    "e2m1": Format(2, 1, 6.0, saturates=True),
}


def round_to(x, fmt, scratch=None):
    """Round a float32 or float64 array to the format, in place: nearest, ties to even.

    Values of the format in [2^e, 2^(e+1)) are 2^(e-m) apart, and below the smallest
    normal value the spacing stops shrinking (subnormals). Adding 1.5 * 2^M times that
    spacing (M = 23 or 52, the mantissa bits of the type of x) moves x to a range where
    the type itself has exactly that spacing, so the addition does the rounding, to
    nearest even, and the subtraction is exact.

    The largest value is not enforced: callers check or limit what exceeds it. For
    float32, 1.5 * 2^M * spacing must fit in the type, which is true below 2^100.
    """
    if x.dtype == np.float32:
        integer, exponent_mask, type_bits = np.int32, 0x7F800000, 23
    else:
        integer, exponent_mask, type_bits = np.int64, 0x7FF0000000000000, 52
    if scratch is None:
        scratch = np.empty_like(x)
    # keep only the exponent bits: 2^e, or 0 for zero
    np.bitwise_and(x.view(integer), integer(exponent_mask), out=scratch.view(integer))
    np.maximum(scratch, x.dtype.type(2.0**fmt.min_exponent), out=scratch)
    scratch *= x.dtype.type(1.5 * 2.0 ** (type_bits - fmt.mantissa_bits))
    x += scratch
    x -= scratch
    return x


def distances(test, train_t, fmt, kernel):
    """Squared distances of a few test instances to every training point.

    test is (instances, features) and train_t is (features, training points), both
    float32 arrays that already hold values of the format. fmt None: plain float32.

    In the pure kernel each operation is done in float32 and then rounded to the
    format. The first rounding is harmless: the square is exact in float32 (at most
    2 * 11 bits), and for a sum or difference rounding twice gives the same result as
    rounding once when the wider type has at least 2p + 2 bits (24 >= 2 * 11 + 2).
    The squares are also far from the smallest float32 values (see load_features).
    """
    shape = (test.shape[0], train_t.shape[1])
    acc = np.zeros(shape, np.float32)
    term = np.empty(shape, np.float32)
    scratch = np.empty(shape, np.float32)
    pure = fmt is not None and kernel == "pure"
    for j in range(test.shape[1]):
        np.subtract(test[:, j, None], train_t[j], out=term)
        if pure:
            round_to(term, fmt, scratch)
        np.multiply(term, term, out=term)
        if pure:
            round_to(term, fmt, scratch)
        acc += term
        if pure:
            round_to(acc, fmt, scratch)
    # The sum never decreases and is at least as large as each square, so looking at the
    # final value covers every operation. In E2M1 a few distances do overflow (4 + 2 = 6,
    # then 6 + 2): they stay at 6 from then on, which is the same as limiting the final
    # value. With rescaled features a difference or a square may also be above 6, and either
    # one takes the sum to 6 at once. No other format overflows with this data.
    if pure and fmt.saturates:
        np.minimum(acc, np.float32(fmt.largest), out=acc)
    elif pure:
        assert acc.max() <= fmt.largest, "overflow, not modelled here"
    return acc


def read_points(path, features, points):
    # Text -> double -> float gives the same value as fscanf("%f"): the numbers have
    # only 3 or 4 decimals, too few to fall next to a tie between two floats.
    table = np.array(path.read_text().split(), dtype=np.float64).reshape(points, features + 1)
    return table[:, :-1].astype(np.float32), table[:, -1].astype(np.int64)


def read_limits(path, features):
    values = [float(v) for v in path.read_text().split(",") if v.strip()]
    assert len(values) == features
    return np.array(values, dtype=np.float32)


@lru_cache(maxsize=1)
def load_data(scenario):
    """Normalized features (float32) and labels: train, train_labels, test, test_labels."""
    features, _, train_points, test_points = SCENARIOS[scenario]
    folder = DATA_DIR / scenario
    train, train_labels = read_points(folder / "train2_norm.dat", features, train_points)
    test, test_labels = read_points(folder / "test2_notnorm.dat", features, test_points)
    low = read_limits(folder / "min.dat", features)
    high = read_limits(folder / "max.dat", features)
    with np.errstate(divide="ignore", invalid="ignore"):
        test = (test - low) / (high - low)
    assert test.dtype == np.float32
    test[np.isnan(test)] = 0.0
    test[np.isinf(test)] = 1.0  # also for -inf, as in the C code
    return train, train_labels, test, test_labels


def rescale_features(x):
    """Map [0, 1] to [-6, 6] in two float32 operations, each rounded: 12 * x, then - 6."""
    assert x.dtype == np.float32
    scaled = np.multiply(x, np.float32(12))
    return np.subtract(scaled, np.float32(6), out=scaled)


def convert_rescaled(x, fmt):
    """Rescaled features in the format; values beyond the largest one saturate."""
    values = round_to(rescale_features(x), fmt)
    return np.clip(values, np.float32(-fmt.largest), np.float32(fmt.largest), out=values)


def load_features(scenario, fmt, rescale=False):
    """Training and test features converted to the format (as float32 values)."""
    train, _, test, _ = load_data(scenario)
    if fmt is None:
        return train, test
    converted = []
    for values in (train, test):
        values = convert_rescaled(values, fmt) if rescale else round_to(values.copy(), fmt)
        size = np.abs(values)
        assert size.max() <= fmt.largest, "overflow, not modelled here"
        # Values are then multiples of 2^-60 and the squares multiples of 2^-120, so
        # no square is lost or rounded below the float32 range (matters for BF16 only).
        assert size[size > 0].min() >= 2.0**-50
        converted.append(values)
    return converted


def nearest(dist, k):
    """Indices of the k nearest training points, by (distance, training index)."""
    # The bits of a non-negative float32, read as an integer, keep the order of the
    # values. With the index in the low bits every key is different: no ties left.
    keys = (dist.view(np.int32).astype(np.int64) << 32) | np.arange(dist.shape[1])
    keys = np.partition(keys, k - 1, axis=1)[:, :k]
    keys.sort(axis=1)
    return keys & 0xFFFFFFFF


def vote(labels, k, num_classes):
    """Class of each row of labels (nearest first), as plurality_voting(_3) in knn.c."""
    first = labels[:, 0]
    if k == 3:
        return np.where(labels[:, 1] == labels[:, 2], labels[:, 2], first)
    counts = np.stack([(labels[:, :k] == c).sum(axis=1) for c in range(num_classes)], axis=1)
    # lowest class with the most votes; the nearest neighbour when all are different
    return np.where(counts.max(axis=1) > 1, counts.argmax(axis=1), first)


def compute_classes(scenario, fmt_name, kernel, sqrt=False, rescale=False):
    fmt = None if fmt_name == "float" else FORMATS[fmt_name]
    train, test = load_features(scenario, fmt, rescale)
    train_labels = load_data(scenario)[1]
    train_t = np.ascontiguousarray(train.T)
    labels = []
    for start in range(0, len(test), CHUNK):
        dist = distances(test[start:start + CHUNK], train_t, fmt, kernel)
        if sqrt:
            np.sqrt(dist, out=dist)
        labels.append(train_labels[nearest(dist, max(K_VALUES))])
    labels = np.concatenate(labels)
    return {k: vote(labels, k, SCENARIOS[scenario][1]) for k in K_VALUES}


@lru_cache(maxsize=None)
def cache_key(scenario):
    """Hash of this file and of the data files it reads."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for name in DATA_FILES:
        digest.update((DATA_DIR / scenario / name).read_bytes())
    return digest.hexdigest()[:16]


def classes(scenario, fmt, kernel, rescale=False):
    """Predicted class of every test instance: {3: array, 5: array, 20: array}."""
    if rescale and fmt != "e2m1":
        raise ValueError(f"only e2m1 can be rescaled, not {fmt}")
    if fmt == "float":
        kernel = "mixed"  # both kernels are the same thing in float
    slug = f"{scenario}_{fmt}{'-rescaled' if rescale else ''}_{kernel}"
    path = CACHE_DIR / f"{slug}_{cache_key(scenario)}.npz"
    if path.is_file():
        with np.load(path) as saved:
            return {k: saved[f"k{k}"] for k in K_VALUES}
    result = compute_classes(scenario, fmt, kernel, rescale=rescale)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for old in CACHE_DIR.glob(f"{slug}_*.npz"):
        old.unlink(missing_ok=True)
    # written under another name first, so that nobody reads half a file
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    with open(partial, "wb") as file:
        np.savez_compressed(file, **{f"k{k}": v for k, v in result.items()})
    partial.replace(path)
    return result


def run_job(job):
    start = time.perf_counter()
    result = classes(*job)
    labels = load_data(job[0])[3]
    return [100 * np.mean(result[k] == labels) for k in K_VALUES], time.perf_counter() - start


# ---------------------------------------------------------------- self-test

def format_values(fmt):
    """Every non-negative finite value of the format, decoded from its bit patterns.

    The index of each value is its bit pattern, so even index = even mantissa.
    """
    m = fmt.mantissa_bits
    codes = np.arange(2 ** (fmt.exponent_bits + m))
    exponent, mantissa = codes >> m, codes & (2**m - 1)
    bias = 2 ** (fmt.exponent_bits - 1) - 1
    values = np.where(
        exponent == 0,
        np.ldexp(mantissa / 2**m, 1 - bias),
        np.ldexp(1 + mantissa / 2**m, np.maximum(exponent, 1) - bias),
    )
    # Codes that are not finite numbers: the top exponent in the IEEE-like formats,
    # only the last code in E4M3, none in E2M1.
    if fmt == FORMATS["e4m3"]:
        return values[:-1]
    if fmt == FORMATS["e2m1"]:
        return values
    return values[: -(2**m)]


def search_nearest(x, values):
    """Nearest value to each |x| by comparing with all of them, ties to the even code."""
    gap = np.abs(np.abs(x)[:, None] - values)
    tied = gap == gap.min(axis=1, keepdims=True)
    odd = np.arange(len(values)) % 2
    choice = np.where(tied, odd, 2).argmin(axis=1)
    return np.copysign(values[choice], x)


def bf16_from_bits(x):
    """float32 -> BF16 on the integer bits: BF16 is the top half of a float32."""
    bits = x.astype(np.float32).view(np.uint32)
    bits = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return bits.view(np.float32).astype(np.float64)


def self_test():
    failures = 0

    def check(name, wrong, total):
        nonlocal failures
        failures += wrong > 0
        print(f"{'FAIL' if wrong else 'PASS'}  {name}: {wrong} of {total} wrong")

    rng = np.random.default_rng(1)
    expected = {"fp16": 63487, "bf16": 65279, "e4m3": 253, "e5m2": 247, "e2m1": 15}
    for name, fmt in FORMATS.items():
        values = format_values(fmt)
        count = 2 * len(np.unique(values)) - 1  # both signs, one zero
        good = count == expected[name] and values.max() == fmt.largest
        check(f"{name} has {count} finite values, largest {values.max():g}", int(not good), 1)

        middles = (values[1:] + values[:-1]) / 2
        x = np.concatenate([
            values, middles,
            np.nextafter(middles, 0), np.nextafter(middles, np.inf),
            np.nextafter(middles.astype(np.float32), np.float32(0)),
            np.nextafter(middles.astype(np.float32), np.float32(np.inf)),
            rng.uniform(0, min(fmt.largest, 2.0), 50000),
            np.exp2(rng.uniform(fmt.min_exponent - fmt.mantissa_bits - 2,
                                np.log2(fmt.largest), 50000)),
        ])
        x = np.concatenate([x, -x])
        for dtype in (np.float64, np.float32):
            inputs = x.astype(dtype)
            # the last float32 near-tie of each format may have been rounded up to it
            inputs = inputs[np.abs(inputs) <= min(fmt.largest, 2.0**100 if dtype == np.float32 else np.inf)]
            if name == "bf16":
                if dtype == np.float64:
                    # the reference takes float32: keep the inputs that are float32 values
                    inputs = inputs[inputs.astype(np.float32) == inputs]
                want = bf16_from_bits(inputs)
            elif name == "fp16":
                want = inputs.astype(np.float16).astype(np.float64)
            else:
                want = np.concatenate([search_nearest(part, values)
                                       for part in np.array_split(inputs.astype(np.float64), 20)])
            got = round_to(inputs.copy(), fmt)
            check(f"{name} rounding of {dtype.__name__}", int((got != want).sum()), len(want))

        # One operation in float32 then rounded = the exact result rounded once. All
        # pairs for the small formats, random pairs from the range of the data otherwise
        # (there the float64 sum and product are exact).
        if len(values) <= 256:
            signed = np.concatenate([values, -values])
            a, b = (v.ravel() for v in np.meshgrid(signed, signed))
        else:
            a, b = (round_to(np.exp2(rng.uniform(-24, 5, 10**6)) * rng.choice([-1, 1], 10**6), fmt)
                    for _ in range(2))
        a32, b32 = a.astype(np.float32), b.astype(np.float32)
        for symbol, got, exact in (("a-b", a32 - b32, a - b), ("a+b", a32 + b32, a + b),
                                   ("a*a", a32 * a32, a * a)):
            wrong = round_to(got, fmt) != round_to(exact, fmt)
            check(f"{name} {symbol}, float32 then rounded", int(wrong.sum()), len(a))

    # E2M1 sum by hand: 2, 4, 6, then 8 is out of range and stays 6; 4 + 1 is a tie
    # between 4 and 6 and goes to 4. Differences of 1.5 and 1 give squares of 2 and 1.
    test = np.array([[1.5] * 5, [1.5, 1.5, 1, 1, 1]], np.float32)
    got = distances(test, np.zeros((5, 1), np.float32), FORMATS["e2m1"], "pure")[:, 0]
    check("e2m1 saturation and stagnation", int((got != [6, 4]).sum()), 2)

    # Rescaled features: the table of test values of the specification, then the 14 ties
    # between two E2M1 values, which the map reaches exactly from (tie + 6) / 12.
    table = np.array([
        (-0.48, -6), (0, -6), (0.0625, -6), (0.1, -4), (0.25, -3), (0.4375, -1), (0.47916666, 0),
        (0.5, 0), (0.5625, 1), (0.75, 3), (0.9, 4), (0.95, 6), (1, 6), (1.36, 6)], np.float32)
    got = convert_rescaled(table[:, 0], FORMATS["e2m1"])
    check("e2m1 rescaled test values", int((got != table[:, 1]).sum()), len(table))
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], np.float32)
    want = np.array([0, 1, 1, 2, 2, 4, 4], np.float32)
    ties, want = np.concatenate([ties, -ties]), np.concatenate([want, -want])
    x = (ties + np.float32(6)) / np.float32(12)
    wrong = (rescale_features(x) != ties) | (convert_rescaled(x, FORMATS["e2m1"]) != want)
    check("e2m1 rescaled ties", int(wrong.sum()), len(ties))

    # The float kNN against the original program (USE_SQRT=1, so also with sqrt: two
    # different squares can have the same float32 root, which changes the ties).
    for scenario in SCENARIOS:
        for sqrt in (False, True):
            result = compute_classes(scenario, "float", "mixed", sqrt)
            for k in K_VALUES:
                path = REF_DIR / f"{scenario}_k{k}_dt2_spec{int(k == 3)}.txt"
                label = f"{scenario} K={k} float {'with' if sqrt else 'without'} sqrt"
                if not path.is_file():
                    print(f"SKIP  {label}: no {path.name} (run scripts/verify.py)")
                    continue
                want = np.array(path.read_text().split(), dtype=np.int64)
                assert len(want) == len(result[k])
                check(f"{label} vs original", int((result[k] != want).sum()), len(want))
    print(f"\n{failures} checks failed" if failures else "\nall checks passed")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=tuple(SCENARIOS))
    parser.add_argument("--format", choices=(*FORMATS, "float"),
                        help="default: the five low-precision formats")
    parser.add_argument("--kernel", choices=KERNELS)
    parser.add_argument("--rescale", action="store_true",
                        help="rescale the features to [-6, 6] first (e2m1 only, the default format then)")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)),
                        help="processes (default %(default)s)")
    parser.add_argument("--self-test", action="store_true",
                        help="check the rounding and the float version instead")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.rescale and args.format not in (None, "e2m1"):
        parser.error("--rescale is only for --format e2m1")

    jobs = list(product(
        [args.scenario] if args.scenario else SCENARIOS,
        [args.format] if args.format else ["e2m1"] if args.rescale else FORMATS,
        [args.kernel] if args.kernel else KERNELS,
        [args.rescale],
    ))
    print(f"Accuracy (%){', rescaled features' if args.rescale else ''}\n")
    print(f"{'scenario':9} {'format':6} {'kernel':6} " + " ".join(f"{f'K={k}':>6}" for k in K_VALUES)
          + "  seconds")
    with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
        for job, (accuracy, seconds) in zip(jobs, pool.map(run_job, jobs)):
            print(f"{job[0]:9} {job[1]:6} {job[2]:6} " + " ".join(f"{a:6.2f}" for a in accuracy)
                  + f"  {seconds:7.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
