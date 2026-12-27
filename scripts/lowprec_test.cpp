/*
* Stress test of the low-precision kernels (knn/src/lowprec.cpp), run by scripts/lowprec_eval.py --check.
*
* The real data only uses a small part of each format. Here the features are random over the
* whole range of the format, with subnormals, exact ties, signed zeros and values that overflow.
* Each range is also tested with few non-zero features, so that the sums of FP4 do not all
* end at its largest value, which would hide errors.
* Every distance is compared, bit by bit, with a loop that uses the library's own operators
* one value at a time (for FP16: Eigen::half, so that _Float16 and F16C are also checked).
*/

#include "../knn/src/lowprec.cpp"

#include <cmath>
#include <cstdio>
#include <random>

#if DT == 3
typedef Eigen::half ref_t;
static const float LARGEST = 65504.0f, SMALLEST = std::ldexp(1.0f, -24);
#elif DT == 4
typedef Eigen::bfloat16 ref_t;
static const float LARGEST = 3.38e38f, SMALLEST = std::ldexp(1.0f, -126);
#elif DT == 5
typedef lp_t ref_t;
static const float LARGEST = 448.0f, SMALLEST = std::ldexp(1.0f, -9);
#elif DT == 6
typedef lp_t ref_t;
static const float LARGEST = 57344.0f, SMALLEST = std::ldexp(1.0f, -16);
#else
typedef lp_t ref_t;
static const float LARGEST = 6.0f, SMALLEST = 0.5f;
#endif

static Point points[NUM_KNOWN_POINTS];

// The kernel reports NaN with any pattern above infinity, but below MAX_DIST: otherwise the
// selection could find fewer than K neighbours
static bool same(DIST_TYPE got, ref_t sum, float mixed_sum) {
	#if LP_KERNEL == 2
	(void)sum;
	float value;
	memcpy(&value, &got, sizeof(value));
	return got < MAX_DIST && (value == mixed_sum || (std::isnan(value) && std::isnan(mixed_sum)));
	#else
	(void)mixed_sum;
	DIST_TYPE bits;
	memcpy(&bits, &sum, sizeof(bits));
	ref_t value;
	memcpy(static_cast<void *>(&value), &got, sizeof(got));
	const float a = static_cast<float>(value), b = static_cast<float>(sum);
	return got == bits || (std::isnan(a) && std::isnan(b) && got < MAX_DIST);
	#endif
}

int main() {
	#ifdef __SSE__
	if (__builtin_ia32_stmxcsr() & 0x8040) {
		printf("subnormals are treated as zero: link with -mno-daz-ftz\n");
		return 1;
	}
	#endif
	std::mt19937 random(2026);
	std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
	long wrong = 0, total = 0, not_finite = 0;

	// from [-1, 1] up to the whole range; the last scales overflow in the squares and sums
	const float scales[] = {SMALLEST * 4, std::sqrt(SMALLEST) * 2, 1.0f, 2.0f, std::sqrt(LARGEST) / 8, std::sqrt(LARGEST), LARGEST};
	for (int pass = 0; pass < 2 * static_cast<int>(sizeof(scales) / sizeof(scales[0])); pass++) {
		const float scale = scales[pass / 2];
		const bool sparse = pass % 2;
		auto draw = [&]() {
			if (sparse && random() % 16 != 0)
				return 0.0f;
			const float x = uniform(random) * scale;
			switch (random() % 4) {
			case 0: return static_cast<float>(static_cast<ref_t>(x));     // a value of the format
			case 1: return std::round(x * 16 / scale) * scale / 16;       // many equal values, ties
			case 2: return random() % 2 ? 0.0f : -0.0f;
			default: return x;
			}
		};
		for (Point &p : points)
			for (float &feature : p.features)
				feature = draw();
		lp_init_training(points, NUM_KNOWN_POINTS);

		for (int t = 0; t < 4; t++) {
			Point query_point;
			for (float &feature : query_point.features)
				feature = draw();
			lp_set_query(&query_point);
			for (int i0 = 0; i0 < NUM_KNOWN_POINTS; i0 += KNN_BLOCK) {
				const int nb = NUM_KNOWN_POINTS - i0 < KNN_BLOCK ? NUM_KNOWN_POINTS - i0 : KNN_BLOCK;
				DIST_TYPE dist[KNN_BLOCK];
				lp_distances_block(i0, nb, dist);
				for (int b = 0; b < nb; b++) {
					ref_t sum = static_cast<ref_t>(0.0f);
					float mixed_sum = 0.0f;
					for (int j = 0; j < NUM_FEATURES; j++) {
						const ref_t x = static_cast<ref_t>(query_point.features[j]);
						const ref_t y = static_cast<ref_t>(points[i0 + b].features[j]);
						const ref_t diff = x - y;
						const ref_t sq = diff * diff;
						sum = sum + sq;
						const float mixed_diff = static_cast<float>(x) - static_cast<float>(y);
						mixed_sum += mixed_diff * mixed_diff;
					}
					total++;
					wrong += !same(dist[b], sum, mixed_sum);
					not_finite += !std::isfinite(LP_KERNEL == 1 ? static_cast<float>(sum) : mixed_sum);
				}
			}
		}
	}
	printf("%ld of %ld distances wrong (%ld not finite)\n", wrong, total, not_finite);
	return wrong != 0;
}
