.PHONY: build run clean test matlab-test-exact matlab-test-approx benchmark benchmark-generate

build/CMakeCache.txt:
	CC=gcc cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

build: build/CMakeCache.txt
	cmake --build build

run: build build/benchmark/benchmark_input.mat
	OPENBLAS_NUM_THREADS=1 \
	./build/knn_app \
		build/benchmark/benchmark_input.mat \
		build/benchmark/run_output.mat \
		1

benchmark-generate: build/benchmark/benchmark_input.mat

test: build
	ctest --test-dir build --output-on-failure

matlab-test-approx: build
	OPENBLAS_NUM_THREADS=1 \
	matlab -batch "run('matlab/test_approx_quality.m')"

matlab-test-exact: build
	OPENBLAS_NUM_THREADS=1 \
	matlab -batch "run('matlab/test_random.m')"

build/benchmark/benchmark_input.mat:
	matlab -batch "run('matlab/generate_benchmark.m')"

benchmark: build benchmark-generate
	matlab -batch "run('matlab/benchmark_parallel.m')"

clean:
	rm -rf build