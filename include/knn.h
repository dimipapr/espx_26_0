#ifndef KNN_H
#define KNN_H

#include <stddef.h>

/**
 * @brief Computes approximate k nearest neighbors for each point.
 *
 * The input contains point_count points, each with dimensions coordinates,
 * stored in row-major order.
 *
 * The function uses recursive spatial partitioning, exact computations
 * inside leaf subsets, and boundary-based merging between subsets.
 * 
 * The search is performed within the same point set, so each point is included
 * as a candidate neighbor of itself.
 *
 * The output arrays must each contain space for point_count * k elements.
 *
 * @param points Input point set in row-major order.
 * @param point_count Number of points.
 * @param dimensions Number of coordinates per point.
 * @param k Number of nearest neighbors to return.
 * @param leaf_size Recursion threshold.
 * @param out_neighbor_indices Output neighbor indices.
 * @param out_neighbor_distances Output Euclidean distances.
 *
 * @return 0 on success, nonzero on failure.
 */
int knn_search(
    const double *points,
    size_t point_count,
    size_t dimensions,
    size_t k,
    size_t leaf_size,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
);

/**
 * @brief Computes approximate k nearest neighbors using Pthreads.
 *
 * This function uses the same recursive algorithm as knn_search, but evaluates
 * independent recursive branches in parallel according to thread_count.
 *
 * The input contains point_count points with dimensions coordinates each,
 * stored in row-major order.
 *
 * The output arrays must each contain space for point_count * k elements.
 *
 * @param points Input point set in row-major order.
 * @param point_count Number of points.
 * @param dimensions Number of coordinates per point.
 * @param k Number of nearest neighbors to return.
 * @param leaf_size Recursion threshold.
 * @param thread_count Maximum recursive thread budget.
 * @param out_neighbor_indices Output neighbor indices.
 * @param out_neighbor_distances Output Euclidean distances.
 *
 * @return 0 on success, nonzero on failure.
 */
int knn_search_pthreads(
    const double *points,
    size_t point_count,
    size_t dimensions,
    size_t k,
    size_t leaf_size,
    size_t thread_count,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
);

#endif