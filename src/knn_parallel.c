#include "knn.h"
#include "knn_internal.h"

#include <pthread.h>
#include <stddef.h>
#include <stdlib.h>

#ifndef KNN_MERGE_WIDTH
#error "KNN_MERGE_WIDTH is not defined"
#endif

typedef struct {
    const double *points;
    size_t dimensions;

    size_t *subset_indices;
    size_t subset_count;

    size_t k;
    size_t leaf_size;
    size_t thread_count;

    size_t *out_neighbor_indices;
    double *out_neighbor_distances;

    int result;
} RecursiveTask;

static int approximate_knn_recursive_parallel(
    const double *points,
    size_t dimensions,
    size_t *subset_indices,
    size_t subset_count,
    size_t k,
    size_t leaf_size,
    size_t thread_count,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
);

static int solve_leaf(
    const double *points,
    size_t dimensions,
    const size_t *subset_indices,
    size_t subset_count,
    size_t k,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
)
{
    size_t *local_indices =
        malloc(subset_count * k * sizeof *local_indices);

    double *local_distances =
        malloc(subset_count * k * sizeof *local_distances);

    if (local_indices == NULL || local_distances == NULL) {
        free(local_indices);
        free(local_distances);
        return -1;
    }

    if (exact_knn_subset(
        points,
        dimensions,
        subset_indices,
        subset_count,
        k,
        local_indices,
        local_distances
    ) != 0) {
        free(local_indices);
        free(local_distances);
        return -1;
    }

    for (size_t local_point = 0;
         local_point < subset_count;
         ++local_point) {

        const size_t global_point =
            subset_indices[local_point];

        for (size_t rank = 0; rank < k; ++rank) {
            const size_t local_position =
                local_point * k + rank;

            const size_t global_position =
                global_point * k + rank;

            out_neighbor_indices[global_position] =
                local_indices[local_position];

            out_neighbor_distances[global_position] =
                local_distances[local_position];
        }
    }

    free(local_indices);
    free(local_distances);

    return 0;
}

static void *recursive_thread_entry(void *argument)
{
    RecursiveTask *task = argument;

    task->result = approximate_knn_recursive_parallel(
        task->points,
        task->dimensions,
        task->subset_indices,
        task->subset_count,
        task->k,
        task->leaf_size,
        task->thread_count,
        task->out_neighbor_indices,
        task->out_neighbor_distances
    );

    return NULL;
}

static int approximate_knn_recursive_parallel(
    const double *points,
    size_t dimensions,
    size_t *subset_indices,
    size_t subset_count,
    size_t k,
    size_t leaf_size,
    size_t thread_count,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
)
{
    const size_t effective_leaf_size =
        leaf_size > k ? leaf_size : k;

    if (subset_count <= effective_leaf_size || subset_count/2 < k) {
        return solve_leaf(
            points,
            dimensions,
            subset_indices,
            subset_count,
            k,
            out_neighbor_indices,
            out_neighbor_distances
        );
    }

    const size_t coordinate =
        choose_split_coordinate(
            points,
            dimensions,
            subset_indices,
            subset_count
        );

    size_t left_count = 0;

    if (split_subset(
        points,
        dimensions,
        subset_indices,
        subset_count,
        coordinate,
        &left_count
    ) != 0) {
        return -1;
    }

    const size_t right_count =
        subset_count - left_count;

    size_t *left_indices =
        subset_indices;

    size_t *right_indices =
        subset_indices + left_count;

    /*
     * Save this node's boundary before either child recursively
     * reorders its subset.
     */
    const size_t left_boundary_count =
        KNN_MERGE_WIDTH < left_count
            ? KNN_MERGE_WIDTH
            : left_count;

    const size_t right_boundary_count =
        KNN_MERGE_WIDTH < right_count
            ? KNN_MERGE_WIDTH
            : right_count;

    size_t *left_boundary_indices =
        malloc(
            left_boundary_count *
            sizeof *left_boundary_indices
        );

    size_t *right_boundary_indices =
        malloc(
            right_boundary_count *
            sizeof *right_boundary_indices
        );

    if (left_boundary_indices == NULL ||
        right_boundary_indices == NULL) {

        free(left_boundary_indices);
        free(right_boundary_indices);
        return -1;
    }

    for (size_t boundary_index = 0;
         boundary_index < left_boundary_count;
         ++boundary_index) {

        left_boundary_indices[boundary_index] =
            left_indices[
                left_count -
                left_boundary_count +
                boundary_index
            ];
    }

    for (size_t boundary_index = 0;
         boundary_index < right_boundary_count;
         ++boundary_index) {

        right_boundary_indices[boundary_index] =
            right_indices[boundary_index];
    }

    int left_result = 0;
    int right_result = 0;

    if (thread_count <= 1) {
        left_result =
            approximate_knn_recursive_parallel(
                points,
                dimensions,
                left_indices,
                left_count,
                k,
                leaf_size,
                1,
                out_neighbor_indices,
                out_neighbor_distances
            );

        if (left_result == 0) {
            right_result =
                approximate_knn_recursive_parallel(
                    points,
                    dimensions,
                    right_indices,
                    right_count,
                    k,
                    leaf_size,
                    1,
                    out_neighbor_indices,
                    out_neighbor_distances
                );
        }
    } else {
        const size_t left_thread_count =
            thread_count / 2;

        const size_t right_thread_count =
            thread_count - left_thread_count;

        RecursiveTask left_task = {
            .points = points,
            .dimensions = dimensions,
            .subset_indices = left_indices,
            .subset_count = left_count,
            .k = k,
            .leaf_size = leaf_size,
            .thread_count = left_thread_count,
            .out_neighbor_indices = out_neighbor_indices,
            .out_neighbor_distances = out_neighbor_distances,
            .result = -1
        };

        pthread_t left_thread;

        const int create_result =
            pthread_create(
                &left_thread,
                NULL,
                recursive_thread_entry,
                &left_task
            );

        if (create_result != 0) {
            /*
             * Fall back to serial execution for this subtree.
             */
            left_result =
                approximate_knn_recursive_parallel(
                    points,
                    dimensions,
                    left_indices,
                    left_count,
                    k,
                    leaf_size,
                    1,
                    out_neighbor_indices,
                    out_neighbor_distances
                );

            if (left_result == 0) {
                right_result =
                    approximate_knn_recursive_parallel(
                        points,
                        dimensions,
                        right_indices,
                        right_count,
                        k,
                        leaf_size,
                        1,
                        out_neighbor_indices,
                        out_neighbor_distances
                    );
            }
        } else {
            right_result =
                approximate_knn_recursive_parallel(
                    points,
                    dimensions,
                    right_indices,
                    right_count,
                    k,
                    leaf_size,
                    right_thread_count,
                    out_neighbor_indices,
                    out_neighbor_distances
                );

            const int join_result =
                pthread_join(left_thread, NULL);

            if (join_result != 0) {
                free(left_boundary_indices);
                free(right_boundary_indices);
                return -1;
            }

            left_result = left_task.result;
        }
    }

    if (left_result != 0 || right_result != 0) {
        free(left_boundary_indices);
        free(right_boundary_indices);
        return -1;
    }

    const int merge_result =
        merge_subsets(
            points,
            dimensions,

            left_indices,
            left_count,
            left_boundary_indices,
            left_boundary_count,

            right_indices,
            right_count,
            right_boundary_indices,
            right_boundary_count,

            k,
            out_neighbor_indices,
            out_neighbor_distances
        );

    free(left_boundary_indices);
    free(right_boundary_indices);

    return merge_result;
}

int knn_search_pthreads(
    const double *points,
    size_t point_count,
    size_t dimensions,
    size_t k,
    size_t leaf_size,
    size_t thread_count,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
)
{
    if (points == NULL) return -1;
    if (out_neighbor_indices == NULL) return -1;
    if (out_neighbor_distances == NULL) return -1;

    if (point_count == 0 || dimensions == 0) {
        return -1;
    }

    if (k == 0 || k > point_count) {
        return -1;
    }


    if (leaf_size == 0 || thread_count == 0) {
        return -1;
    }

    size_t *subset_indices =
        malloc(point_count * sizeof *subset_indices);

    if (subset_indices == NULL) {
        return -1;
    }

    for (size_t point_index = 0;
         point_index < point_count;
         ++point_index) {

        subset_indices[point_index] =
            point_index;
    }

    const int result =
        approximate_knn_recursive_parallel(
            points,
            dimensions,
            subset_indices,
            point_count,
            k,
            leaf_size,
            thread_count,
            out_neighbor_indices,
            out_neighbor_distances
        );

    free(subset_indices);

    return result;
}