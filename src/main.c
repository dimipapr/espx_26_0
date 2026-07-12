#include "knn.h"

#include <errno.h>
#include <matio.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>


static int checked_multiply_size(
    size_t left,
    size_t right,
    size_t *out_result
){
    if (out_result == NULL)return -1;

    if (left != 0 && right > SIZE_MAX /left)return -1;
    *out_result = left*right;
    return 0;
}

static int read_points(
    mat_t *mat_file,
    double **out_points,
    size_t *out_point_count,
    size_t *out_dimensions
)
{
    matvar_t *points_var = Mat_VarRead(mat_file, "points");

    if (points_var == NULL) {
        fprintf(stderr, "Variable 'points' was not found\n");
        return -1;
    }

    if (points_var->rank != 2) {
        fprintf(stderr, "'points' must be a 2D matrix\n");
        Mat_VarFree(points_var);
        return -1;
    }

    if (points_var->class_type != MAT_C_DOUBLE ||
        points_var->data_type != MAT_T_DOUBLE ||
        points_var->isComplex) {
        fprintf(stderr, "'points' must be a real double matrix\n");
        Mat_VarFree(points_var);
        return -1;
    }

    /*
     * MATLAB saves points as X.', with shape:
     *
     *     dimensions x point_count
     *
     * Its column-major storage then matches the row-major layout
     * expected by knnsearch.
     */
    *out_dimensions = points_var->dims[0];
    *out_point_count = points_var->dims[1];

    if (*out_dimensions == 0 || *out_point_count == 0) {
        fprintf(stderr, "'points' must not be empty\n");
        Mat_VarFree(points_var);
        return -1;
    }

    size_t value_count = 0;

    if (checked_multiply_size(
            *out_point_count,
            *out_dimensions,
            &value_count
        ) != 0 ||
        value_count > SIZE_MAX / sizeof **out_points) {

        fprintf(stderr, "'points' matrix is too large\n");
        Mat_VarFree(points_var);
        return -1;
    }

    *out_points = malloc(
        value_count * sizeof **out_points
    );

    if (*out_points == NULL) {
        fprintf(stderr, "Failed to allocate points buffer\n");
        Mat_VarFree(points_var);
        return -1;
    }

    const double *source = points_var->data;

    for (size_t i = 0; i < value_count; ++i) {
        (*out_points)[i] = source[i];
    }

    Mat_VarFree(points_var);
    return 0;
}

static int read_k(
    mat_t *mat_file,
    size_t point_count,
    size_t *out_k
)
{
    matvar_t *k_var = Mat_VarRead(mat_file, "k");

    if (k_var == NULL) {
        fprintf(stderr, "Variable 'k' was not found\n");
        return -1;
    }

    if (k_var->rank != 2 ||
        k_var->dims[0] != 1 ||
        k_var->dims[1] != 1) {
        fprintf(stderr, "'k' must be a scalar\n");
        Mat_VarFree(k_var);
        return -1;
    }

    if (k_var->class_type != MAT_C_DOUBLE ||
        k_var->data_type != MAT_T_DOUBLE ||
        k_var->isComplex) {
        fprintf(stderr, "'k' must be a real double scalar\n");
        Mat_VarFree(k_var);
        return -1;
    }

    if (k_var->data == NULL) {
        fprintf(stderr, "'k' contains no data\n");
        Mat_VarFree(k_var);
        return -1;
    }

    const double k_value = *(const double *)k_var->data;

    if (k_value < 1.0 ||
        k_value > (double)point_count ||
        k_value != (double)(size_t)k_value) {
        fprintf(
            stderr,
            "'k' must be an integer in [1, %zu]\n",
            point_count
        );

        Mat_VarFree(k_var);
        return -1;
    }

    *out_k = (size_t)k_value;

    Mat_VarFree(k_var);
    return 0;
}

static int write_results(
    const char *output_path,
    const size_t *neighbor_indices,
    const double *neighbor_distances,
    size_t point_count,
    size_t k
)
{
    mat_t *output_file =
        Mat_CreateVer(output_path, NULL, MAT_FT_MAT5);

    if (output_file == NULL) {
        fprintf(stderr, "Failed to create MAT file: %s\n", output_path);
        return -1;
    }

    const size_t value_count = point_count * k;
    const size_t output_dims[2] = {k, point_count};

    /*
     * MATLAB expects 1-based indices. Convert size_t indices
     * to double so they can be compared directly with knnsearch output.
     */
    double *matlab_indices =
        malloc(value_count * sizeof *matlab_indices);

    if (matlab_indices == NULL) {
        fprintf(stderr, "Failed to allocate MATLAB index buffer\n");
        Mat_Close(output_file);
        return -1;
    }

    for (size_t i = 0; i < value_count; ++i) {
        matlab_indices[i] = (double)neighbor_indices[i] + 1.0;
    }

    matvar_t *idx_var = Mat_VarCreate(
        "idx",
        MAT_C_DOUBLE,
        MAT_T_DOUBLE,
        2,
        output_dims,
        matlab_indices,
        0
    );

    matvar_t *dst_var = Mat_VarCreate(
        "dst",
        MAT_C_DOUBLE,
        MAT_T_DOUBLE,
        2,
        output_dims,
        neighbor_distances,
        0
    );

    if (idx_var == NULL || dst_var == NULL) {
        fprintf(stderr, "Failed to create output MAT variables\n");

        Mat_VarFree(idx_var);
        Mat_VarFree(dst_var);
        free(matlab_indices);
        Mat_Close(output_file);

        return -1;
    }

    int status = 0;

    if (Mat_VarWrite(
            output_file,
            idx_var,
            MAT_COMPRESSION_NONE
        ) != 0) {
        fprintf(stderr, "Failed to write variable 'idx'\n");
        status = -1;
    }

    if (status == 0 &&
        Mat_VarWrite(
            output_file,
            dst_var,
            MAT_COMPRESSION_NONE
        ) != 0) {
        fprintf(stderr, "Failed to write variable 'dst'\n");
        status = -1;
    }

    Mat_VarFree(idx_var);
    Mat_VarFree(dst_var);
    free(matlab_indices);
    Mat_Close(output_file);

    return status;
}

static int read_leaf_size(
    mat_t *mat_file,
    size_t point_count,
    size_t *out_leaf_size
)
{
    matvar_t *leaf_var =
        Mat_VarRead(mat_file, "leaf_size");

    if (leaf_var == NULL) {
        fprintf(stderr, "Variable 'leaf_size' was not found\n");
        return -1;
    }

    if (leaf_var->rank != 2 ||
        leaf_var->dims[0] != 1 ||
        leaf_var->dims[1] != 1) {
        fprintf(stderr, "'leaf_size' must be a scalar\n");
        Mat_VarFree(leaf_var);
        return -1;
    }

    if (leaf_var->class_type != MAT_C_DOUBLE ||
        leaf_var->data_type != MAT_T_DOUBLE ||
        leaf_var->isComplex) {
        fprintf(stderr, "'leaf_size' must be a real double scalar\n");
        Mat_VarFree(leaf_var);
        return -1;
    }

    if (leaf_var->data == NULL) {
        fprintf(stderr, "'leaf_size' contains no data\n");
        Mat_VarFree(leaf_var);
        return -1;
    }

    const double leaf_value =
        *(const double *)leaf_var->data;

    if (leaf_value < 1.0 ||
        leaf_value > (double)point_count ||
        leaf_value != (double)(size_t)leaf_value) {

        fprintf(
            stderr,
            "'leaf_size' must be an integer in [1, %zu]\n",
            point_count
        );

        Mat_VarFree(leaf_var);
        return -1;
    }

    *out_leaf_size = (size_t)leaf_value;

    Mat_VarFree(leaf_var);
    return 0;
}

static int parse_thread_count(
    const char *text,
    size_t *out_thread_count
)
{
    if (text == NULL || out_thread_count == NULL) {
        return -1;
    }

    errno = 0;

    char *end = NULL;
    const unsigned long long value =
        strtoull(text, &end, 10);

    if (errno != 0) {
        return -1;
    }

    if (end == text || *end != '\0') {
        return -1;
    }

    if (value == 0 || value > SIZE_MAX) {
        return -1;
    }

    *out_thread_count = (size_t)value;

    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 3 && argc != 4) {
        fprintf(
            stderr,
            "Usage: %s <input.mat> <output.mat> [threads]\n",
            argv[0]
        );

        fprintf(
            stderr,
            "  threads omitted or 1: serial implementation\n"
            "  threads greater than 1: pthread implementation\n"
        );

        return EXIT_FAILURE;
    }
    size_t thread_count = 1;

    if (argc == 4) {
        if (parse_thread_count(argv[3], &thread_count) != 0) {
            fprintf(
                stderr,
                "Invalid thread count: '%s'\n",
                argv[3]
            );

            return EXIT_FAILURE;
        }
    }

    mat_t *mat_file = Mat_Open(argv[1], MAT_ACC_RDONLY);

    if (mat_file == NULL) {
        fprintf(stderr, "Failed to open MAT file: %s\n", argv[1]);
        return EXIT_FAILURE;
    }

    double *points = NULL;
    size_t point_count = 0;
    size_t dimensions = 0;

    if (read_points(
            mat_file,
            &points,
            &point_count,
            &dimensions
        ) != 0) {
        Mat_Close(mat_file);
        return EXIT_FAILURE;
    }

    size_t k = 0;

    if (read_k(mat_file, point_count, &k) != 0) {
        free(points);
        Mat_Close(mat_file);
        return EXIT_FAILURE;
    }

    size_t leaf_size = 0;

    if (read_leaf_size(
            mat_file,
            point_count,
            &leaf_size
        ) != 0) {
        free(points);
        Mat_Close(mat_file);
        return EXIT_FAILURE;
    }

    Mat_Close(mat_file);
    mat_file = NULL;

    printf(
        "Loaded %zu points with %zu dimensions, k = %zu\n",
        point_count,
        dimensions,
        k
    );
    
    size_t output_count = 0;

    if (checked_multiply_size(
            point_count,
            k,
            &output_count
        ) != 0) {
        fprintf(stderr, "Output size is too large\n");
        free(points);
        return EXIT_FAILURE;
    }

    size_t *neighbor_indices =
        malloc(output_count * sizeof (*neighbor_indices));

    double *neighbor_distances =
        malloc(output_count * sizeof (*neighbor_distances));

    if (neighbor_indices == NULL || neighbor_distances == NULL) {
        fprintf(stderr, "Failed to allocate output buffers\n");

        free(neighbor_indices);
        free(neighbor_distances);
        free(points);

        return EXIT_FAILURE;
    }

    int search_status;

if (thread_count == 1) {
    printf("Using serial implementation\n");

    search_status =
        knn_search(
            points,
            point_count,
            dimensions,
            k,
            leaf_size,
            neighbor_indices,
            neighbor_distances
        );
    } else {
        printf(
            "Using pthread implementation with %zu threads\n",
            thread_count
        );

        search_status =
            knn_search_pthreads(
                points,
                point_count,
                dimensions,
                k,
                leaf_size,
                thread_count,
                neighbor_indices,
                neighbor_distances
            );
    }

    if (search_status != 0) {
        fprintf(stderr, "kNN search failed\n");

        free(neighbor_indices);
        free(neighbor_distances);
        free(points);

        return EXIT_FAILURE;
    }

    if (write_results(
        argv[2],
        neighbor_indices,
        neighbor_distances,
        point_count,
        k
    ) != 0) {
        fprintf(stderr, "Failed to write results\n");

        free(neighbor_indices);
        free(neighbor_distances);
        free(points);

        return EXIT_FAILURE;
    }

    free(neighbor_indices);
    free(neighbor_distances);
    free(points);

    return EXIT_SUCCESS;
}