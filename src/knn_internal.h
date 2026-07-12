#ifndef KNN_INTERNAL_H
#define KNN_INTERNAL_H

#include <stddef.h>

int exact_knn_subset(
    const double *points,
    size_t dimensions,
    const size_t *subset_indices,
    size_t subset_count,
    size_t k,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
);

int split_subset(
    const double *points,
    size_t dimensions,
    size_t *subset_indices,
    size_t subset_count,
    size_t coordinate,
    size_t *out_left_count
);

size_t choose_split_coordinate(
    const double *points,
    size_t dimensions,
    const size_t *subset_indices,
    size_t subset_count
);

int merge_subsets(
    const double *points,
    size_t dimensions,

    const size_t *left_indices,
    size_t left_count,
    const size_t *left_boundary_indices,
    size_t left_boundary_count,

    const size_t *right_indices,
    size_t right_count,
    const size_t *right_boundary_indices,
    size_t right_boundary_count,

    size_t k,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
);

#endif