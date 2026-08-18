cmake_minimum_required(VERSION 3.14)
project(mygrad LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# fetch-assets and friends, reachable from the example build trees too
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/assets.cmake)

# mygrad_set_warnings(), reachable from the example build trees too: a CMake
# function is global once defined, and this file is processed before the
# examples declare their own targets.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/warnings.cmake)

# MYGRAD_SANITIZER, an address/undefined or thread build of everything below
# this directory.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/sanitizers.cmake)

add_library(mygrad STATIC
    src/conv2d.cpp
    src/helper.cpp
    src/layers.cpp
    src/linearLayer.cpp
    src/loss.cpp
    src/model.cpp
    src/optim.cpp
    src/tensor.cpp
    src/threadPool.cpp
)

mygrad_set_warnings(mygrad)

target_include_directories(mygrad PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Build the library at float instead of double. Benchmark-only: the gradient
# suite's tolerances assume double (ticket 003), and serialization writes raw
# dtype bytes with no type tag, so no .model file loads in this configuration.
option(MYGRAD_SINGLE_PRECISION "build the library with float instead of double" OFF)
if(MYGRAD_SINGLE_PRECISION)
    target_compile_definitions(mygrad PUBLIC MYGRAD_SINGLE_PRECISION)
endif()

# Tests are opt-in. Catch2 is a test-only dependency and is not fetched unless
# this is on, so consuming mygrad through add_subdirectory (as both examples do)
# stays free of it and libmygrad.a keeps linking against nothing extra.
option(MYGRAD_BUILD_TESTS "Build the mygrad test suite (fetches Catch2)" OFF)

if(MYGRAD_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Benchmark harness (ticket 011). Off by default: it is a dev tool, not part of
# the library, and consumers via add_subdirectory must not pay for it. CI builds
# it but never times it.
option(MYGRAD_BUILD_BENCHMARKS "build the benchmark harness" OFF)

if(MYGRAD_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
