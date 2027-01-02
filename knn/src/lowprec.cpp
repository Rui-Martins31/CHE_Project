/*
* Low-precision distance kernels: FP16, BF16, FP8 (E4M3, E5M2) and FP4 (E2M1).
* Design: docs/low-precision-requirements.md, "Design decisions".
* The only C++ file of the project, because the libraries of the formats are C++.
*
* The training set is stored transposed, as with KNN_SIMD == 1: train[j] has
* feature j of every point, so the inner loops run over the points. Each point still
* adds its features in the order j = 0 .. d-1.
*
* LP_KERNEL == 1 (pure): every operation is rounded to the format.
* LP_KERNEL == 2 (mixed): the features are stored in the format, the arithmetic is in float.
* LP_RESCALE == 1 (FP4 only): the features are mapped from [0, 1] to [-6, 6] before the conversion.
*
* The kernels return each distance as its bit pattern (pure: in the format; mixed: in float).
* A distance is never negative, so the integer order of the patterns is the order of the
* values, with infinity and NaN after every finite value and before MAX_DIST. The selection
* thus always finds K neighbours, even if distances overflow.
*
* This file must be compiled without -ffast-math and with -fexcess-precision=16 (see the
* Makefile): otherwise the compiler may skip or reorder the roundings.
*/

// K is a macro here and a template parameter name in Eigen
#pragma push_macro("K")
#undef K
#include "Eigen/Core"
#include "ml_dtypes/include/float8.h"
#include "ml_dtypes/include/mxfloat.h"
#pragma pop_macro("K")

#include <cstdint>
#include <cstring>

#if defined(__F16C__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "knn.h"
#include "lowprec.h"

#ifdef __FAST_MATH__
#error "lowprec.cpp must not be compiled with -ffast-math"
#endif

#if KNN_BLOCK % 64 != 0
#error "the low-precision kernels need KNN_BLOCK to be a multiple of 64"
#endif

// Points per row, padded so that whole vectors can be read at the end of a row
#define ROW_POINTS ((NUM_KNOWN_POINTS + 63) / 64 * 64)

#if DT == 3 || DT == 4 // ------------------------------------------------ FP16, BF16

#if DT == 3
typedef _Float16 lp_t;
#else
typedef Eigen::bfloat16 lp_t;
#endif

alignas(64) static lp_t train[NUM_FEATURES][ROW_POINTS];
static lp_t query[NUM_FEATURES];

static void set_train(int j, int i, float value) {
	train[j][i] = static_cast<lp_t>(value);
}

void lp_set_query(const Point *new_point) {
	for (int j = 0; j < NUM_FEATURES; j++)
		query[j] = static_cast<lp_t>(new_point->features[j]);
}

#if DT == 3 && defined(__F16C__)
// GCC 13 does not vectorize _Float16 without AVX512-FP16. These kernels do the same
// operations 8 points at a time: operate in float, then round to FP16. Rounding twice is
// harmless, because float has more than twice the mantissa bits of FP16 (24 >= 2 * 11 + 2).

static inline __m256 load_fp16(const lp_t *p) {
	return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}

static inline __m128i to_fp16(__m256 x) {
	return _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

void lp_distances_block(int i0, int nb, DIST_TYPE *dist) {
	float acc[KNN_BLOCK] = {0.0f}; // pure: always holds FP16 values

	for (int j = 0; j < NUM_FEATURES; j++) {
		const __m256 q = _mm256_set1_ps(static_cast<float>(query[j]));
		const lp_t *row = &train[j][i0];
		for (int b = 0; b < nb; b += 8) {
			__m256 diff = _mm256_sub_ps(q, load_fp16(row + b));
			#if LP_KERNEL == 1
			diff = _mm256_cvtph_ps(to_fp16(diff));
			__m256 sq = _mm256_cvtph_ps(to_fp16(_mm256_mul_ps(diff, diff)));
			__m256 sum = _mm256_cvtph_ps(to_fp16(_mm256_add_ps(_mm256_loadu_ps(acc + b), sq)));
			#else
			__m256 sum = _mm256_add_ps(_mm256_loadu_ps(acc + b), _mm256_mul_ps(diff, diff));
			#endif
			_mm256_storeu_ps(acc + b, sum);
		}
	}

	#if LP_KERNEL == 1
	uint16_t bits[KNN_BLOCK];
	for (int b = 0; b < nb; b += 8)
		_mm_storeu_si128(reinterpret_cast<__m128i *>(bits + b), to_fp16(_mm256_loadu_ps(acc + b)));
	memcpy(dist, bits, nb * sizeof(dist[0]));
	#else
	memcpy(dist, acc, nb * sizeof(dist[0]));
	#endif
}

#elif LP_KERNEL == 1

#if DT == 4
// Round to the nearest BF16 value, ties to even: same result as Eigen's conversion, but
// without branches, so that GCC can vectorize it. A BF16 is the upper half of a float.
// Rounding twice is harmless, because float has enough mantissa bits (24 >= 2 * 8 + 2).
static inline float round_to_format(float x) {
	uint32_t bits;
	memcpy(&bits, &x, sizeof(bits));
	bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000u;
	memcpy(&x, &bits, sizeof(bits));
	return x;
}
#else // FP16 without F16C: slow, but correct
static inline float round_to_format(float x) {
	return static_cast<float>(static_cast<lp_t>(x));
}
#endif

void lp_distances_block(int i0, int nb, DIST_TYPE *dist) {
	float acc[KNN_BLOCK] = {0.0f}; // always holds values of the format

	for (int j = 0; j < NUM_FEATURES; j++) {
		const float q = static_cast<float>(query[j]);
		const lp_t *row = &train[j][i0];
		#pragma omp simd
		for (int b = 0; b < nb; b++) {
			const float diff = round_to_format(q - static_cast<float>(row[b]));
			const float sq = round_to_format(diff * diff);
			acc[b] = round_to_format(acc[b] + sq);
		}
	}

	static_assert(sizeof(lp_t) == sizeof(DIST_TYPE), "distances are returned as bit patterns");
	for (int b = 0; b < nb; b++) {
		const lp_t value = static_cast<lp_t>(acc[b]);
		memcpy(&dist[b], &value, sizeof(value));
	}
}

#else

void lp_distances_block(int i0, int nb, DIST_TYPE *dist) {
	float acc[KNN_BLOCK] = {0.0f};

	for (int j = 0; j < NUM_FEATURES; j++) {
		const float q = static_cast<float>(query[j]);
		const lp_t *row = &train[j][i0];
		#pragma omp simd
		for (int b = 0; b < nb; b++) {
			float diff = q - static_cast<float>(row[b]);
			acc[b] += diff * diff;
		}
	}
	memcpy(dist, acc, nb * sizeof(dist[0]));
}

#endif

#else // -------------------------------------------------------------- FP8, FP4

#if DT == 5
typedef ml_dtypes::float8_e4m3fn lp_t;
#elif DT == 6
typedef ml_dtypes::float8_e5m2 lp_t;
#elif DT == 7
typedef ml_dtypes::float4_e2m1fn lp_t;
#endif

// The formats have so few values that the arithmetic is done with tables, filled by the
// library's own operators. Tables are indexed by the bit patterns ("codes") of the values.
#if DT == 7
#define CODES 16
#else
#define CODES 256
#endif
#define POSITIVE (CODES / 2) // codes without the sign bit

#if LP_KERNEL == 1
static uint8_t sq_table[CODES][CODES];         // [query][training] -> code of (query - training)^2
static uint8_t add_table[POSITIVE][POSITIVE];  // [sum][square] -> code of sum + square
#else
static float sq_table[CODES][CODES];           // [query][training] -> (query - training)^2 in float
#endif

#if DT == 7
// Two points per byte. In each group of 64 points (32 bytes), byte n has point n in its low
// half and point n + 32 in its high half, so that a vector is unpacked with one shift.
alignas(64) static uint8_t train[NUM_FEATURES][ROW_POINTS / 2];
#else
alignas(64) static uint8_t train[NUM_FEATURES][ROW_POINTS];
#endif
static uint8_t query[NUM_FEATURES];

static uint8_t encode(float value) {
	#if LP_RESCALE == 1
	// two roundings, in this order: with FMA or 12 * (value - 0.5) some ties would be lost
	value = 12.0f * value;
	value = value - 6.0f;
	#endif
	return static_cast<lp_t>(value).rep() & (CODES - 1);
}

static void set_train(int j, int i, float value) {
	#if DT == 7
	train[j][i / 64 * 32 + i % 32] |= encode(value) << (i % 64 / 32 * 4);
	#else
	train[j][i] = encode(value);
	#endif
}

static void init_tables() {
	for (int a = 0; a < CODES; a++) {
		for (int b = 0; b < CODES; b++) {
			const lp_t x = lp_t::FromRep(a), y = lp_t::FromRep(b);
			#if LP_KERNEL == 1
			const lp_t diff = x - y;
			// POSITIVE - 1: a square has no sign (only a NaN could have it set)
			sq_table[a][b] = lp_t(diff * diff).rep() & (POSITIVE - 1);
			if (a < POSITIVE && b < POSITIVE)
				add_table[a][b] = lp_t(x + y).rep() & (POSITIVE - 1);
			#else
			const float diff = static_cast<float>(x) - static_cast<float>(y);
			sq_table[a][b] = diff * diff;
			#endif
		}
	}
}

void lp_set_query(const Point *new_point) {
	for (int j = 0; j < NUM_FEATURES; j++)
		query[j] = encode(new_point->features[j]);
}

#if DT == 7 && defined(__AVX2__)
// A table of 16 values fits in a vector register, so one shuffle instruction looks up 32
// points at once.

#if LP_KERNEL == 1

static inline __m256i load_table(const uint8_t *table) {
	return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(table)));
}

void lp_distances_block(int i0, int nb, DIST_TYPE *dist) {
	uint8_t acc[KNN_BLOCK] = {0};
	const __m256i low_half = _mm256_set1_epi8(15);
	// add_table has 8 x 8 values: four registers of 16, chosen by the two upper index bits
	const __m256i add0 = load_table(&add_table[0][0]), add1 = load_table(&add_table[2][0]);
	const __m256i add2 = load_table(&add_table[4][0]), add3 = load_table(&add_table[6][0]);

	for (int j = 0; j < NUM_FEATURES; j++) {
		const __m256i squares = load_table(sq_table[query[j]]);
		const uint8_t *row = &train[j][i0 / 2];
		for (int b = 0; b < nb; b += 32) {
			__m256i codes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + b / 64 * 32));
			if (b % 64 != 0)
				codes = _mm256_srli_epi16(codes, 4);
			const __m256i sq = _mm256_shuffle_epi8(squares, _mm256_and_si256(codes, low_half));

			__m256i *sum = reinterpret_cast<__m256i *>(acc + b);
			const __m256i index = _mm256_or_si256(_mm256_slli_epi16(_mm256_loadu_si256(sum), 3), sq);
			const __m256i bit4 = _mm256_slli_epi16(index, 3), bit5 = _mm256_slli_epi16(index, 2);
			const __m256i lower = _mm256_blendv_epi8(_mm256_shuffle_epi8(add0, index), _mm256_shuffle_epi8(add1, index), bit4);
			const __m256i upper = _mm256_blendv_epi8(_mm256_shuffle_epi8(add2, index), _mm256_shuffle_epi8(add3, index), bit4);
			_mm256_storeu_si256(sum, _mm256_blendv_epi8(lower, upper, bit5));
		}
	}
	memcpy(dist, acc, nb);
}

#else

// Every value is a multiple of 0.5, so every square is a multiple of 0.25, at most
// 12 * 12 = 144, and float sums them exactly. The same sums are computed here faster, in
// 16-bit integers that count quarters, and converted to float at the end.
static_assert(NUM_FEATURES * 144 * 4 <= UINT16_MAX, "the sum of squares must fit in 16 bits");

void lp_distances_block(int i0, int nb, DIST_TYPE *dist) {
	uint16_t acc[KNN_BLOCK] = {0};
	const __m256i low_half = _mm256_set1_epi8(15);

	for (int j = 0; j < NUM_FEATURES; j++) {
		uint8_t low_bytes[16], high_bytes[16];
		for (int c = 0; c < 16; c++) {
			const int quarters = static_cast<int>(sq_table[query[j]][c] * 4);
			low_bytes[c] = quarters & 255;
			high_bytes[c] = quarters >> 8;
		}
		const __m256i low = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<__m128i *>(low_bytes)));
		const __m256i high = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<__m128i *>(high_bytes)));
		const uint8_t *row = &train[j][i0 / 2];
		for (int b = 0; b < nb; b += 32) {
			__m256i codes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + b / 64 * 32));
			if (b % 64 != 0)
				codes = _mm256_srli_epi16(codes, 4);
			codes = _mm256_and_si256(codes, low_half);
			const __m256i sq_low = _mm256_shuffle_epi8(low, codes), sq_high = _mm256_shuffle_epi8(high, codes);
			// unpack works inside each 128-bit half: these are points 0-7, 16-23 and 8-15, 24-31
			__m256i *sum = reinterpret_cast<__m256i *>(acc + b);
			_mm256_storeu_si256(sum, _mm256_add_epi16(_mm256_loadu_si256(sum), _mm256_unpacklo_epi8(sq_low, sq_high)));
			_mm256_storeu_si256(sum + 1, _mm256_add_epi16(_mm256_loadu_si256(sum + 1), _mm256_unpackhi_epi8(sq_low, sq_high)));
		}
	}

	float ordered[KNN_BLOCK];
	static const int first[4] = {0, 16, 8, 24}; // undo the order of the unpack
	for (int b = 0; b < nb; b += 32) {
		for (int part = 0; part < 4; part++) {
			const __m128i sums = _mm_loadu_si128(reinterpret_cast<const __m128i *>(acc + b + part * 8));
			const __m256 quarters = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(sums));
			_mm256_storeu_ps(ordered + b + first[part], _mm256_mul_ps(quarters, _mm256_set1_ps(0.25f)));
		}
	}
	memcpy(dist, ordered, nb * sizeof(dist[0]));
}

#endif

#elif LP_KERNEL == 2 && defined(__AVX2__) // FP8

void lp_distances_block(int i0, int nb, DIST_TYPE *dist) {
	float acc[KNN_BLOCK] = {0.0f};

	for (int j = 0; j < NUM_FEATURES; j++) {
		const float *squares = sq_table[query[j]];
		const uint8_t *row = &train[j][i0];
		for (int b = 0; b < nb; b += 8) {
			const __m256i codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(row + b)));
			const __m256 sq = _mm256_i32gather_ps(squares, codes, sizeof(float)); // 8 table lookups
			_mm256_storeu_ps(acc + b, _mm256_add_ps(_mm256_loadu_ps(acc + b), sq));
		}
	}
	memcpy(dist, acc, nb * sizeof(dist[0]));
}

#else // tables without vector instructions

void lp_distances_block(int i0, int nb, DIST_TYPE *dist) {
	#if LP_KERNEL == 1
	uint8_t acc[KNN_BLOCK] = {0}; // code 0 is the value 0
	#else
	float acc[KNN_BLOCK] = {0.0f};
	#endif

	for (int j = 0; j < NUM_FEATURES; j++) {
		const auto *squares = sq_table[query[j]];
		for (int b = 0; b < nb; b++) {
			#if DT == 7
			const int code = train[j][i0 / 2 + b / 64 * 32 + b % 32] >> (b % 64 / 32 * 4) & 15;
			#else
			const int code = train[j][i0 + b];
			#endif
			#if LP_KERNEL == 1
			acc[b] = add_table[acc[b]][squares[code]];
			#else
			acc[b] += squares[code];
			#endif
		}
	}
	memcpy(dist, acc, nb * sizeof(dist[0]));
}

#endif

#endif // ------------------------------------------------------------- all formats

void lp_init_training(const Point *known_points, int num_points) {
	#if DT >= 5
	init_tables();
	#endif
	memset(static_cast<void *>(train), 0, sizeof(train));
	for (int i = 0; i < num_points; i++)
		for (int j = 0; j < NUM_FEATURES; j++)
			set_train(j, i, known_points[i].features[j]);
}

size_t lp_training_bytes(void) {
	return sizeof(train);
}
