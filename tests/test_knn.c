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

int main(void)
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

    puts("test_knn passed");
    return EXIT_SUCCESS;
}