#include "knn.h"
#include "knn_internal.h"

#include <cblas.h>
#include <math.h>
#include <stdlib.h>

#ifndef KNN_MERGE_WIDTH
#error "KNN_MERGE_WIDTH is not defined"
#endif

typedef struct {
    size_t index;
    double distance_squared;
} Neighbor;

typedef struct {
    size_t index;
    double coordinate_value;
} IndexedCoordinate;

static int compare_neighbors( const void *neighbor_a, const void *neighbor_b){
    const Neighbor *a = neighbor_a;
    const Neighbor *b = neighbor_b;

    if (a->distance_squared < b->distance_squared)return -1;
    if (a->distance_squared > b->distance_squared)return 1;
    //tie-brake by index
    if (a->index < b->index)return -1;
    if (a->index > b->index)return 1;
    return 0;
}

static void swap_neighbors( Neighbor *a, Neighbor *b){
    const Neighbor temp = *a;
    *a = *b;
    *b = temp;
}

static size_t partition_neighbors(
    Neighbor *neighbors,
    size_t left,
    size_t right
){
    const Neighbor pivot = neighbors[right];
    size_t store_index = left;

    for (size_t index = left; index < right; ++index){
        if (compare_neighbors(&neighbors[index], &pivot) < 0){
            swap_neighbors(
                &neighbors[index],
                &neighbors[store_index]
            );
            ++store_index;
        }
    }

    swap_neighbors(
        &neighbors[store_index],
        &neighbors[right]
    );
    return store_index;
}

static void quickselect(
    Neighbor *neighbors,
    size_t left,
    size_t right,
    size_t target
){
    while(left<right){
        const size_t pivot_index =
            partition_neighbors(neighbors, left, right);

        if (pivot_index == target){
            return;
        }

        if (target < pivot_index){
            right = pivot_index - 1;
        }else{
            left = pivot_index + 1;
        }
    }
}

static int candidate_precedes(
    double candidate_distance,
    size_t candidate_index,
    double existing_distance,
    size_t existing_index
){
    if (candidate_distance < existing_distance) return 1;
    if (candidate_distance > existing_distance) return 0;

    return candidate_index < existing_index;
}

static void insert_neighbor_candidate(
    size_t candidate_index,
    double candidate_distance,
    size_t k,
    size_t *neighbor_indices,
    double *neighbor_distances
)
{
    /*
     * Ignore a candidate that is already present.
     */
    for (size_t rank = 0; rank < k; ++rank) {
        if (neighbor_indices[rank] == candidate_index) {
            return;
        }
    }

    /*
     * The candidate is not better than the current worst neighbor.
     */
    if (!candidate_precedes(
        candidate_distance,
        candidate_index,
        neighbor_distances[k-1],
        neighbor_indices[k-1]
    )){
        return;
    }

    size_t position = k - 1;

    while(position > 0 &&
        candidate_precedes(
            candidate_distance,
            candidate_index,
            neighbor_distances[position-1],
            neighbor_indices[position-1]
        )){

        neighbor_distances[position] =
            neighbor_distances[position - 1];

        neighbor_indices[position] =
            neighbor_indices[position - 1];

        --position;
    }

    neighbor_distances[position] = candidate_distance;
    neighbor_indices[position] = candidate_index;
}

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
)
{
    if (points == NULL) return -1;

    if (left_indices == NULL) return -1;
    if (right_indices == NULL) return -1;

    if (left_boundary_indices == NULL) return -1;
    if (right_boundary_indices == NULL) return -1;

    if (out_neighbor_indices == NULL) return -1;
    if (out_neighbor_distances == NULL) return -1;

    if (dimensions == 0) return -1;
    if (left_count == 0 || right_count == 0) return -1;
    if (left_boundary_count == 0) return -1;
    if (right_boundary_count == 0) return -1;
    if (k == 0) return -1;

  
    /*
     * Pass 1:
     * Every point in the left subset checks the boundary candidates
     * from the right subset.
     */
    for (size_t left_local = 0;
         left_local < left_count;
         ++left_local) {

        const size_t left_global =
            left_indices[left_local];

        const double *left_point =
            &points[left_global * dimensions];

        for (size_t boundary_index = 0;
            boundary_index < right_boundary_count;
            ++boundary_index) {

            const size_t right_global =
                right_boundary_indices[boundary_index];

            const double *right_point =
                &points[right_global * dimensions];

            double distance_squared = 0.0;

            for (size_t coordinate = 0;
                 coordinate < dimensions;
                 ++coordinate) {

                const double difference =
                    left_point[coordinate] -
                    right_point[coordinate];

                distance_squared +=
                    difference * difference;
            }

            insert_neighbor_candidate(
                right_global,
                sqrt(distance_squared),
                k,
                &out_neighbor_indices[left_global * k],
                &out_neighbor_distances[left_global * k]
            );
        }
    }

    /*
     * Pass 2:
     * Every point in the right subset checks the boundary candidates
     * from the left subset.
     */
    for (size_t right_local = 0;
         right_local < right_count;
         ++right_local) {

        const size_t right_global =
            right_indices[right_local];

        const double *right_point =
            &points[right_global * dimensions];

        for (size_t boundary_index = 0;
            boundary_index < left_boundary_count;
            ++boundary_index) {

            const size_t left_global =
                left_boundary_indices[boundary_index];

            const double *left_point =
                &points[left_global * dimensions];

            double distance_squared = 0.0;

            for (size_t coordinate = 0;
                 coordinate < dimensions;
                 ++coordinate) {

                const double difference =
                    right_point[coordinate] -
                    left_point[coordinate];

                distance_squared +=
                    difference * difference;
            }

            insert_neighbor_candidate(
                left_global,
                sqrt(distance_squared),
                k,
                &out_neighbor_indices[right_global * k],
                &out_neighbor_distances[right_global * k]
            );
        }
    }

    return 0;
}

static int compare_indexed_coordinates(
    const void *value_a,
    const void *value_b
)
{
    const IndexedCoordinate *a = value_a;
    const IndexedCoordinate *b = value_b;

    if (a->coordinate_value < b->coordinate_value) return -1;
    if (a->coordinate_value > b->coordinate_value) return 1;

    /*
     * Deterministic tie-break when two points have the same
     * value on the selected coordinate.
     */
    if (a->index < b->index) return -1;
    if (a->index > b->index) return 1;

    return 0;
}

int split_subset(
    const double *points,
    size_t dimensions,
    size_t *subset_indices,
    size_t subset_count,
    size_t coordinate,
    size_t *out_left_count
)
{
    if (points == NULL) return -1;
    if (subset_indices == NULL) return -1;
    if (out_left_count == NULL) return -1;
    if (dimensions == 0) return -1;
    if (subset_count < 2) return -1;
    if (coordinate >= dimensions) return -1;

    IndexedCoordinate *ordered_points =
        malloc(subset_count * sizeof *ordered_points);

    if (ordered_points == NULL) {
        return -1;
    }

    for (size_t local_index = 0;
         local_index < subset_count;
         ++local_index) {

        const size_t global_index =
            subset_indices[local_index];

        ordered_points[local_index].index =
            global_index;

        ordered_points[local_index].coordinate_value =
            points[
                global_index * dimensions + coordinate
            ];
    }

    qsort(
        ordered_points,
        subset_count,
        sizeof *ordered_points,
        compare_indexed_coordinates
    );

    /*
     * Rewrite subset_indices so that its first half contains
     * the left subset and its second half contains the right subset.
     */
    for (size_t local_index = 0;
         local_index < subset_count;
         ++local_index) {

        subset_indices[local_index] =
            ordered_points[local_index].index;
    }

    free(ordered_points);

    *out_left_count = subset_count / 2;

    return 0;
}

int exact_knn_subset(
    const double *points,
    size_t dimensions,
    const size_t *subset_indices,
    size_t subset_count,
    size_t k,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
)
{
    if (points == NULL) return -1;
    if (subset_indices == NULL) return -1;
    if (out_neighbor_indices == NULL) return -1;
    if (out_neighbor_distances == NULL) return -1;
    if (dimensions == 0) return -1;
    if (subset_count == 0) return -1;
    if (k == 0 || k > subset_count) return -1;

    Neighbor *neighbors =
        malloc(subset_count * sizeof *neighbors);

    double *subset_points =
        malloc(subset_count * dimensions * sizeof *subset_points);

    double *norms =
        malloc(subset_count * sizeof *norms);

    double *dot_products =
        malloc(
            subset_count *
            subset_count *
            sizeof *dot_products
        );

    if (neighbors == NULL ||
        subset_points == NULL ||
        norms == NULL ||
        dot_products == NULL) {

        free(neighbors);
        free(subset_points);
        free(norms);
        free(dot_products);

        return -1;
    }

    /*
     * Copy the selected points into one contiguous row-major matrix.
     *
     * subset_indices contains indices into the original points array.
     */
    for (size_t local_index = 0;
         local_index < subset_count;
         ++local_index) {

        const size_t global_index =
            subset_indices[local_index];

        for (size_t coordinate = 0;
             coordinate < dimensions;
             ++coordinate) {

            subset_points[
                local_index * dimensions + coordinate
            ] = points[
                global_index * dimensions + coordinate
            ];
        }
    }

    /*
     * Compute the squared norm of every point in the subset.
     */
    for (size_t local_index = 0;
         local_index < subset_count;
         ++local_index) {

        const double *point =
            &subset_points[local_index * dimensions];

        norms[local_index] = cblas_ddot(
            (int)dimensions,
            point,
            1,
            point,
            1
        );
    }

    /*
     * Compute all pairwise dot products:
     *
     *     dot_products = subset_points * subset_points^T
     */
    cblas_dgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        (int)subset_count,
        (int)subset_count,
        (int)dimensions,
        1.0,
        subset_points,
        (int)dimensions,
        subset_points,
        (int)dimensions,
        0.0,
        dot_products,
        (int)subset_count
    );

    for (size_t local_a = 0;
         local_a < subset_count;
         ++local_a) {

        for (size_t local_b = 0;
             local_b < subset_count;
             ++local_b) {

            const size_t global_b =
                subset_indices[local_b];

            double distance_squared;

            if (local_a == local_b) {
                distance_squared = 0.0;
            } else {
                distance_squared =
                    norms[local_a] +
                    norms[local_b] -
                    2.0 * dot_products[
                        local_a * subset_count + local_b
                    ];

                /*
                 * Floating-point cancellation can produce a tiny
                 * negative value.
                 */
                if (distance_squared < 0.0) {
                    distance_squared = 0.0;
                }
            }

            neighbors[local_b].index =
                global_b;

            neighbors[local_b].distance_squared =
                distance_squared;
        }

        if (k < subset_count) {
            quickselect(
                neighbors,
                0,
                subset_count - 1,
                k - 1
            );
        }

        /*
         * Quickselect finds the k nearest candidates, but does not
         * order them. Sort only those k results.
         */
        qsort(
            neighbors,
            k,
            sizeof *neighbors,
            compare_neighbors
        );

        for (size_t rank = 0; rank < k; ++rank) {
            const size_t output_position =
                local_a * k + rank;

            out_neighbor_indices[output_position] =
                neighbors[rank].index;

            out_neighbor_distances[output_position] =
                sqrt(neighbors[rank].distance_squared);
        }
    }

    free(dot_products);
    free(norms);
    free(subset_points);
    free(neighbors);

    return 0;
}

size_t choose_split_coordinate(
    const double *points,
    size_t dimensions,
    const size_t *subset_indices,
    size_t subset_count
)
{
    size_t best_coordinate = 0;
    double best_spread = -1.0;

    for (size_t coordinate = 0;
         coordinate < dimensions;
         ++coordinate) {

        const size_t first_global_index =
            subset_indices[0];

        double minimum =
            points[
                first_global_index * dimensions +
                coordinate
            ];

        double maximum = minimum;

        for (size_t local_index = 1;
             local_index < subset_count;
             ++local_index) {

            const size_t global_index =
                subset_indices[local_index];

            const double value =
                points[
                    global_index * dimensions +
                    coordinate
                ];

            if (value < minimum) {
                minimum = value;
            }

            if (value > maximum) {
                maximum = value;
            }
        }

        const double spread =
            maximum - minimum;

        if (spread > best_spread) {
            best_spread = spread;
            best_coordinate = coordinate;
        }
    }

    return best_coordinate;
}

static int approximate_knn_recursive(
    const double *points,
    size_t dimensions,
    size_t *subset_indices,
    size_t subset_count,
    size_t k,
    size_t leaf_size,
    size_t depth,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
)
{
    (void)depth;

    const size_t effective_leaf_size =
        leaf_size > k ? leaf_size : k;

    /*
     * Base case: solve this leaf exactly.
     */
    if (subset_count <= effective_leaf_size || subset_count/2 < k) {
        size_t *local_indices =
            malloc(
                subset_count *
                k *
                sizeof *local_indices
            );

        double *local_distances =
            malloc(
                subset_count *
                k *
                sizeof *local_distances
            );

        if (local_indices == NULL ||
            local_distances == NULL) {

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

        /*
         * exact_knn_subset returns its rows in subset-local order.
         * Scatter those rows into the global output arrays.
         */
        for (size_t local_point = 0;
             local_point < subset_count;
             ++local_point) {

            const size_t global_point =
                subset_indices[local_point];

            for (size_t rank = 0;
                 rank < k;
                 ++rank) {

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

    /*
     * Split the current subset.
     */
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
     * Save the actual parent-split boundary before the recursive
     * calls reorder the two subsets.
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

    /*
     * The left boundary consists of the final points in the sorted
     * left half.
     */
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

    /*
     * The right boundary consists of the first points in the sorted
     * right half.
     */
    for (size_t boundary_index = 0;
         boundary_index < right_boundary_count;
         ++boundary_index) {

        right_boundary_indices[boundary_index] =
            right_indices[boundary_index];
    }

    /*
     * Solve the two children. These calls may reorder left_indices
     * and right_indices, but the saved boundary arrays are unaffected.
     */
    if (approximate_knn_recursive(
        points,
        dimensions,
        left_indices,
        left_count,
        k,
        leaf_size,
        depth + 1,
        out_neighbor_indices,
        out_neighbor_distances
    ) != 0) {
        free(left_boundary_indices);
        free(right_boundary_indices);
        return -1;
    }

    if (approximate_knn_recursive(
        points,
        dimensions,
        right_indices,
        right_count,
        k,
        leaf_size,
        depth + 1,
        out_neighbor_indices,
        out_neighbor_distances
    ) != 0) {
        free(left_boundary_indices);
        free(right_boundary_indices);
        return -1;
    }

    /*
     * Merge using the saved boundary from this split, not the
     * recursively reordered subset arrays.
     */
    const int merge_status =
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

    if (merge_status != 0) {
        return -1;
    }

    return 0;
}

int knn_search(
    const double *points,
    size_t point_count,
    size_t dimensions,
    size_t k,
    size_t leaf_size,
    size_t *out_neighbor_indices,
    double *out_neighbor_distances
)
{
    if (points == NULL) return -1;
    if (out_neighbor_indices == NULL) return -1;
    if (out_neighbor_distances == NULL) return -1;
    if (point_count == 0) return -1;
    if (dimensions == 0) return -1;
    if (k == 0 || k > point_count) return -1;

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

    const int status =
        approximate_knn_recursive(
            points,
            dimensions,
            subset_indices,
            point_count,
            k,
            leaf_size,
            0,
            out_neighbor_indices,
            out_neighbor_distances
        );

    free(subset_indices);

    return status;
}