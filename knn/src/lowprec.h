/*
* Low-precision distance kernels (DT = 3 to 7), implemented in lowprec.cpp.
* Design: docs/low-precision-requirements.md, "Design decisions".
*/

#ifndef KNN_LOWPREC_H
#define KNN_LOWPREC_H

#include <stddef.h>

#include "params.h"
#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Convert the training features (float, normalized) to the format. Call once, before classifying.
void lp_init_training(const Point *known_points, int num_points);

// Convert the normalized features of the instance to classify to the format.
void lp_set_query(const Point *new_point);

// Distances from the current query to the training points [i0, i0 + nb). i0 must be a multiple of KNN_BLOCK.
void lp_distances_block(int i0, int nb, DIST_TYPE *dist);

// Size of the converted training features.
size_t lp_training_bytes(void);

#ifdef __cplusplus
}
#endif

#endif
