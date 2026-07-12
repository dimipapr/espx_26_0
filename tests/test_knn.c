#include "knn.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

static int almost_equal(double a, double b)
{
    const double tolerance = 1e-9;
    return fabs(a - b) <= tolerance;
}

static int test_exact_leaf(void)
{
    const double points[] = {
        0.0, 0.0,
        1.0, 0.0,
        0.0, 1.0,
        1.0, 1.0,
        2.0, 2.0
    };

    const size_t point_count = 5;
    const size_t dimensions = 2;
    const size_t k = 3;
    const size_t leaf_size = point_count;

    const size_t expected_indices[] = {
        0, 1, 2,
        1, 0, 3,
        2, 0, 3,
        3, 1, 2,
        4, 3, 1
    };

    const double expected_distances[] = {
        0.0, 1.0, 1.0,
        0.0, 1.0, 1.0,
        0.0, 1.0, 1.0,
        0.0, 1.0, 1.0,
        0.0, sqrt(2.0), sqrt(5.0)
    };

    size_t actual_indices[point_count * k];
    double actual_distances[point_count * k];

    if (knn_search(
            points,
            point_count,
            dimensions,
            k,
            leaf_size,
            actual_indices,
            actual_distances
        ) != 0) {
        fprintf(stderr, "knnsearch returned an error\n");
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < point_count * k; ++i) {
        if (actual_indices[i] != expected_indices[i]) {
            fprintf(
                stderr,
                "index mismatch at position %zu: expected %zu, got %zu\n",
                i,
                expected_indices[i],
                actual_indices[i]
            );

            return EXIT_FAILURE;
        }

        if (!almost_equal(actual_distances[i], expected_distances[i])) {
            fprintf(
                stderr,
                "distance mismatch at position %zu: expected %.12f, got %.12f\n",
                i,
                expected_distances[i],
                actual_distances[i]
            );

            return EXIT_FAILURE;
        }
    }

    return 0;
}

static int test_large_k_with_small_leaf(void){
    const double points[] = {
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0
    };

    const size_t point_count = 10;
    const size_t dimensions = 1;
    const size_t k = 6;
    const size_t leaf_size = 2;

    size_t actual_indices[point_count * k];
    double actual_distances[point_count * k];

    if (knn_search(
        points,
        point_count,
        dimensions,
        k,
        leaf_size,
        actual_indices,
        actual_distances
    ) !=0 ){
        fprintf(
            stderr,
            "large-k test: knnsearch returned an error\n"
        );
        return -1;
    }

    for (size_t point=0; point< point_count; ++point){
        const size_t row_start = point*k;

        if (actual_indices[row_start] != point){
            fprintf(
                stderr,
                "large-k test: point %zu is not its own first neighbor.\n",
                point
            );
            return -1;
        }
        if (!almost_equal(actual_distances[row_start], 0.0)){
            fprintf(
                stderr,
                "large-k test: self-distance for point %zu is not zero\n",
                point
            );
            return -1;
        }

        for (size_t rank = 1; rank<k;++rank){
            const size_t position = row_start + rank;

            if (actual_distances[position] < actual_distances[position-1]){
                fprintf(
                    stderr,
                    "large-k test: distances are not sorted for point %zu\n",
                    point
                );
                return -1;
            }
        }

        for (size_t first = 0; first < k ; ++first){
            for (size_t second = first+1; second<k; ++second){
                if (actual_indices[row_start + first] == actual_indices[row_start + second]){
                    fprintf(
                        stderr,
                        "large-k test: duplicate neighbor for point %zu\n",
                        point
                    );
                    return -1;
                }
            }
        }
    }
    return 0;
}

static int test_serial_matches_pthreads(void)
{
    const double points[] = {
        0.0, 0.0,
        1.0, 0.2,
        2.0, 0.1,
        3.0, 0.4,
        4.0, 0.0,
        5.0, 0.3,
        6.0, 0.2,
        7.0, 0.1,
        8.0, 0.4,
        9.0, 0.0,
        10.0, 0.3,
        11.0, 0.2
    };

    const size_t point_count = 12;
    const size_t dimensions = 2;
    const size_t k = 3;
    const size_t leaf_size = 4;
    const size_t thread_count = 4;

    size_t serial_indices[point_count * k];
    double serial_distances[point_count * k];

    size_t parallel_indices[point_count * k];
    double parallel_distances[point_count * k];

    if (knn_search(
            points,
            point_count,
            dimensions,
            k,
            leaf_size,
            serial_indices,
            serial_distances
        ) != 0) {
        fprintf(
            stderr,
            "parallel test: serial knn_search returned an error\n"
        );
        return -1;
    }

    if (knn_search_pthreads(
            points,
            point_count,
            dimensions,
            k,
            leaf_size,
            thread_count,
            parallel_indices,
            parallel_distances
        ) != 0) {
        fprintf(
            stderr,
            "parallel test: knn_search_pthreads returned an error\n"
        );
        return -1;
    }

    for (size_t position = 0;
         position < point_count * k;
         ++position) {

        if (serial_indices[position] !=
            parallel_indices[position]) {

            fprintf(
                stderr,
                "parallel test: index mismatch at position %zu\n",
                position
            );
            return -1;
        }

        if (!almost_equal(
                serial_distances[position],
                parallel_distances[position]
            )) {

            fprintf(
                stderr,
                "parallel test: distance mismatch at position %zu\n",
                position
            );
            return -1;
        }
    }

    return 0;
}

int main(void){
    if (test_exact_leaf() != 0){
        return EXIT_FAILURE;
    }

    if (test_large_k_with_small_leaf() != 0){
        return EXIT_FAILURE;
    }

    if (test_serial_matches_pthreads() != 0){
        return EXIT_FAILURE;
    }

    puts("test_knn passed");
    return EXIT_SUCCESS;
}