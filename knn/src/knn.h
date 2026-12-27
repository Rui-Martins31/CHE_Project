/**
*	k-NN
*
*	Versions
*	- v1.0, January 2025 (from previous versions)
*
*	by Jo�o MP Cardoso
*	Email: jmpc@fe.up.pt
*
*	SPeCS, FEUP.DEI, University of Porto, Portugal
*/

#ifndef KNN_H
#define KNN_H

#include <stddef.h>

#include "params.h"
#include "types.h"

#ifndef DIMEM
#define DIMEM 0 // 0: not using dynamic memory allocation
#endif

#if DIMEM != 0
#include <stdlib.h>
#endif

#ifndef KNN_BATCH
#define KNN_BATCH 1 // instances per pass over the training set; >1 is the (non-streaming) batching experiment
#endif

#ifndef KNN_SIMD
#define KNN_SIMD 0 // 1: transposed training set + "omp simd" across training points
#endif

#ifndef KNN_OMP_THREADS
#define KNN_OMP_THREADS 1 // 1: split the training points across OpenMP threads for each instance
#endif

#ifndef KNN_BLOCK
#define KNN_BLOCK 256 // training points whose distances are computed together
#endif

#if LOWPREC && KNN_BATCH > 1
#error "the batching experiment is not implemented for the low-precision formats"
#endif

// Prepare the training set (the transposed copy when KNN_SIMD == 1, the converted copy when
// DT >= 3). Call once, before classifying.
void knn_init_training(Point *known_points, int num_points);

// Size of the training features that the distance loop reads, without the labels.
size_t knn_training_bytes(void);

#if SPECIALIZED == 1 && K == 3
void copy_3_nearest(BestPoint *dist_points, BestPoint *best_points);

void select_3_nearest(BestPoint *dist_points, int num_points);

void get_3_NN(Point *new_point, Point *known_points, int num_points, BestPoint *best_points, int num_features);

CLASS_ID_TYPE plurality_voting_3(BestPoint *best_points);

CLASS_ID_TYPE knn_classifyinstance_3(Point *new_point, Point *known_points, int num_points, int num_features);

void knn_classify_batch_3(Point *new_points, int nbatch, Point *known_points, int num_points, int num_features, CLASS_ID_TYPE *classes);

#else
void copy_k_nearest(BestPoint *dist_points, BestPoint *best_points, K_TYPE k);

void select_k_nearest(BestPoint *dist_points, int num_points, K_TYPE k);

void get_k_NN(Point *new_point, Point *known_points, int num_points, BestPoint *best_points, K_TYPE k,  int num_features);

CLASS_ID_TYPE plurality_voting(K_TYPE k, BestPoint *best_points, int num_classes);

CLASS_ID_TYPE knn_classifyinstance(Point *new_point, K_TYPE k, int num_classes, Point *known_points, int num_points, int num_features);

void knn_classify_batch(Point *new_points, int nbatch, K_TYPE k, int num_classes, Point *known_points, int num_points, int num_features, CLASS_ID_TYPE *classes);
#endif	

#endif
