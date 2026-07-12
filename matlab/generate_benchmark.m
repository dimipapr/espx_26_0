clear;
clc;

rng(12345);

project_root = fileparts(fileparts(mfilename("fullpath")));
benchmark_dir = fullfile(project_root, "build", "benchmark");

if ~exist(benchmark_dir, "dir")
    mkdir(benchmark_dir);
end

point_count = 10000;
dimensions = 1000;
k = 100;
leaf_size = 512;

X = rand(point_count, dimensions);

% C expects dimensions x point_count in the MAT file.
points = X.';

input_path = fullfile(benchmark_dir, "benchmark_input.mat");

save(input_path, "points", "k", "leaf_size");

fprintf("Created benchmark dataset:\n");
fprintf("  points:     %d\n", point_count);
fprintf("  dimensions: %d\n", dimensions);
fprintf("  k:          %d\n", k);
fprintf("  leaf_size:          %d\n", leaf_size);
fprintf("  file:       %s\n", input_path);