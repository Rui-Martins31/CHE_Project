/*
* Stress test of the low-precision kernels (knn/src/lowprec.cpp), run by scripts/lowprec_eval.py --check.
*
* The real data only uses a small part of each format. Here the features are random over the
* whole range of the format, with subnormals, exact ties, signed zeros and values that overflow.
* Each range is also tested with few non-zero features, so that the sums of FP4 do not all
* end at its largest value, which would hide errors.
* Every distance is compared, bit by bit, with a loop that uses the library's own operators
* one value at a time (for FP16: Eigen::half, so that _Float16 and F16C are also checked).
* With LP_RESCALE == 1 the features are drawn so that they have these values after the rescaling,
* and the conversion is also tested alone, with the values of docs/low-precision-requirements.md.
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

#if LP_RESCALE == 1
// Feature that has the value y after the rescaling
static float to_feature(float y) {
	return (y + 6.0f) / 12.0f;
}

// Rescaling and conversion written again from the document, without encode() or the conversion
// of the library: the nearest value, ties to the even code, and 6 for anything larger
static ref_t to_format(float x) {
	const float product = 12.0f * x;
	const float scaled = product - 6.0f;
	const double size = std::fabs(static_cast<double>(scaled)); // double: the differences are exact
	static const double values[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
	int code = 0;
	for (int c = 1; c < 8; c++) {
		const double change = std::fabs(size - values[c]) - std::fabs(size - values[code]);
		if (change < 0 || (change == 0 && c % 2 == 0))
			code = c;
	}
	return ref_t::FromRep(scaled < 0 ? code + 8 : code);
}

// Every value of the document and the 14 ties, as training features (in both halves of the
// bytes) and as test features. Compared by value, because -0 and 0 are the same feature.
static long wrong_conversions() {
	struct { float x, expected; } cases[28] = {
		{-0.48f, -6}, {0, -6}, {0.0625f, -6}, {0.1f, -4}, {0.25f, -3}, {0.4375f, -1}, {0.47916666f, 0},
		{0.5f, 0}, {0.5625f, 1}, {0.75f, 3}, {0.9f, 4}, {0.95f, 6}, {1, 6}, {1.36f, 6}};
	const float ties[7][2] = {{0.25f, 0}, {0.75f, 1}, {1.25f, 1}, {1.75f, 2}, {2.5f, 2}, {3.5f, 4}, {5, 4}};
	long wrong = 0;
	for (int t = 0; t < 7; t++) {
		cases[14 + t] = {to_feature(ties[t][0]), ties[t][1]};
		cases[21 + t] = {to_feature(-ties[t][0]), -ties[t][1]};
		for (int c = 14 + t; c < 28; c += 7) // the feature must really fall on the tie
			wrong += std::fabs(12.0f * cases[c].x - 6.0f) != ties[t][0];
	}
	for (const auto &c : cases)
		wrong += static_cast<float>(to_format(c.x)) != c.expected;

	static_assert(NUM_FEATURES >= 28, "a test instance must hold every case");
	Point query_point;
	for (int j = 0; j < NUM_FEATURES; j++) {
		query_point.features[j] = cases[j % 28].x;
		for (int i = 0; i < NUM_KNOWN_POINTS; i++)
			points[i].features[j] = cases[(i + j) % 28].x;
	}
	lp_init_training(points, NUM_KNOWN_POINTS);
	lp_set_query(&query_point);
	for (int j = 0; j < NUM_FEATURES; j++) {
		wrong += static_cast<float>(lp_t::FromRep(query[j])) != cases[j % 28].expected;
		for (int i = 0; i < NUM_KNOWN_POINTS; i++) {
			const int code = train[j][i / 64 * 32 + i % 32] >> (i % 64 / 32 * 4) & 15;
			wrong += static_cast<float>(lp_t::FromRep(code)) != cases[(i + j) % 28].expected;
		}
	}
	return wrong;
}
#else
static float to_feature(float y) {
	return y;
}

static ref_t to_format(float x) {
	return static_cast<ref_t>(x);
}
#endif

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
				feature = to_feature(draw());
		lp_init_training(points, NUM_KNOWN_POINTS);

		for (int t = 0; t < 4; t++) {
			Point query_point;
			for (float &feature : query_point.features)
				feature = to_feature(draw());
			lp_set_query(&query_point);
			for (int i0 = 0; i0 < NUM_KNOWN_POINTS; i0 += KNN_BLOCK) {
				const int nb = NUM_KNOWN_POINTS - i0 < KNN_BLOCK ? NUM_KNOWN_POINTS - i0 : KNN_BLOCK;
				DIST_TYPE dist[KNN_BLOCK];
				lp_distances_block(i0, nb, dist);
				for (int b = 0; b < nb; b++) {
					ref_t sum = static_cast<ref_t>(0.0f);
					float mixed_sum = 0.0f;
					for (int j = 0; j < NUM_FEATURES; j++) {
						const ref_t x = to_format(query_point.features[j]);
						const ref_t y = to_format(points[i0 + b].features[j]);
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
	#if LP_RESCALE == 1
	const long conversions = wrong_conversions();
	printf("%ld conversions wrong, ", conversions);
	#else
	const long conversions = 0;
	#endif
	printf("%ld of %ld distances wrong (%ld not finite)\n", wrong, total, not_finite);
	return wrong != 0 || conversions != 0;
}
