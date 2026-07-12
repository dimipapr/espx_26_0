clear;
clc;

rng(12345);
state = rng;
seed = state.Seed;

fprintf("Random seed: %d\n", seed);

project_root = fileparts(fileparts(mfilename("fullpath")));
mat_dir = fullfile(project_root, "build", "mat");

if ~exist(mat_dir, "dir")
    mkdir(mat_dir);
end

app_path = fullfile(project_root, "build", "knn_app");
input_path = fullfile(mat_dir, "approx_input.mat");
output_path = fullfile(mat_dir, "approx_output.mat");
failure_path = fullfile(mat_dir, "approx_failing_case.mat");

point_count = 2000;
dimensions = 16;
k = 20;
leaf_size = 512;

X = rand(point_count, dimensions);

points = X.';
save(input_path, "points", "k", "leaf_size");

command = sprintf( ...
    '"%s" "%s" "%s"', ...
    app_path, ...
    input_path, ...
    output_path ...
);

status = system(command);

if status ~= 0
    save(failure_path, "X", "k", "seed");
    error("knn_app failed with status %d", status);
end

result = load(output_path);

idx_c = result.idx.';
dst_c = result.dst.';

[idx_ref, dst_ref] = knnsearch(X, X, "K", k);

%% Structural checks

assert(isequal(size(idx_c), [point_count, k]));
assert(isequal(size(dst_c), [point_count, k]));

assert( ...
    all(idx_c >= 1 & idx_c <= point_count, "all"), ...
    "Found an invalid neighbor index" ...
);

assert( ...
    all(isfinite(dst_c), "all"), ...
    "Found a non-finite distance" ...
);

assert( ...
    all(dst_c >= 0, "all"), ...
    "Found a negative distance" ...
);

assert( ...
    all(diff(dst_c, 1, 2) >= -1e-12, "all"), ...
    "Neighbor distances are not sorted" ...
);

for point = 1:point_count
    assert( ...
        numel(unique(idx_c(point, :))) == k, ...
        "Duplicate neighbor index at point %d", ...
        point ...
    );
end

%% Approximation recall

recall_per_point = zeros(point_count, 1);

for point = 1:point_count
    common_neighbors = intersect( ...
        idx_c(point, :), ...
        idx_ref(point, :) ...
    );

    recall_per_point(point) = ...
        numel(common_neighbors) / k;
end

mean_recall = mean(recall_per_point);
minimum_recall = min(recall_per_point);
median_recall = median(recall_per_point);

%% Distance quality

exact_kth_distance = dst_ref(:, end);
approximate_kth_distance = dst_c(:, end);

distance_ratio_per_point = ...
    approximate_kth_distance ./ max(exact_kth_distance, eps);

mean_distance_ratio = mean(distance_ratio_per_point);
maximum_distance_ratio = max(distance_ratio_per_point);

fprintf("\nApproximation quality\n");
fprintf("---------------------\n");
fprintf("Points:                 %d\n", point_count);
fprintf("Dimensions:             %d\n", dimensions);
fprintf("k:                      %d\n", k);
fprintf("leaf size:              %d\n", leaf_size);
fprintf("Mean recall:            %.4f\n", mean_recall);
fprintf("Median recall:          %.4f\n", median_recall);
fprintf("Minimum recall:         %.4f\n", minimum_recall);
fprintf("Mean kth-dist ratio:    %.4f\n", mean_distance_ratio);
fprintf("Maximum kth-dist ratio: %.4f\n", maximum_distance_ratio);

%% Initial quality requirements

minimum_mean_recall = 0.50;
maximum_mean_distance_ratio = 1.50;

if mean_recall < minimum_mean_recall || ...
   mean_distance_ratio > maximum_mean_distance_ratio

    save( ...
        failure_path, ...
        "X", ...
        "k", ...
        "seed", ...
        "idx_c", ...
        "dst_c", ...
        "idx_ref", ...
        "dst_ref", ...
        "recall_per_point", ...
        "distance_ratio_per_point", ...
        "mean_recall", ...
        "minimum_recall", ...
        "median_recall", ...
        "mean_distance_ratio", ...
        "maximum_distance_ratio" ...
    );

    error( ...
        ["Approximation quality is too low. " ...
         "Mean recall: %.4f, mean distance ratio: %.4f"], ...
        mean_recall, ...
        mean_distance_ratio ...
    );
end

disp("Approximation quality test passed");