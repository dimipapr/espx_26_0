.PHONY: build run clean test matlab-test-approx benchmark benchmark-generate

build/CMakeCache.txt:
	CC=gcc cmake -S . -B build

build: build/CMakeCache.txt
	cmake --build build

run: build
	./build/knn_app

test: build
	ctest --test-dir build --output-on-failure

matlab-test-approx: build
	OPENBLAS_NUM_THREADS=1 \
	matlab -batch "run('matlab/test_approx_quality.m')"

build/benchmark/benchmark_input.mat:
	matlab -batch "run('matlab/generate_benchmark.m')"

benchmark: build build/benchmark/benchmark_input.mat
	matlab -batch "run('matlab/benchmark_parallel.m')"

clean:
	rm -rf build