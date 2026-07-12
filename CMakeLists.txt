cmake_minimum_required(VERSION 3.16)

project(knn_pthreads C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
pkg_check_modules(MATIO REQUIRED IMPORTED_TARGET matio)
pkg_check_modules(OPENBLAS REQUIRED IMPORTED_TARGET openblas)

set(KNN_MERGE_WIDTH 64 CACHE STRING "Boundary width used during recursive merge")

add_library(knn STATIC
    src/knn.c
    src/knn_parallel.c
)

target_include_directories(knn
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(knn PUBLIC 
    PkgConfig::OPENBLAS
    Threads::Threads
    m
)

target_compile_options(knn PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wuninitialized
    -Wmaybe-uninitialized
    -Og
    -g
)

target_compile_definitions( knn PRIVATE
    KNN_MERGE_WIDTH=${KNN_MERGE_WIDTH}
)

add_executable(knn_app
    src/main.c
)

target_link_libraries(knn_app PRIVATE
    knn
    PkgConfig::MATIO
)

target_compile_options(knn_app PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

enable_testing()

add_executable(test_knn
    tests/test_knn.c
)

target_link_libraries(test_knn PRIVATE
    knn
)

target_compile_options(test_knn PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

add_test(
    NAME test_knn
    COMMAND test_knn
)