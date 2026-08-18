# Benchmark harness (ticket 011). Added via add_subdirectory from the root
# CMakeLists only when MYGRAD_BUILD_BENCHMARKS is ON, so consumers of the
# library never pay for it.
add_executable(bench bench.cpp)
target_link_libraries(bench PRIVATE mygrad)
mygrad_set_warnings(bench)

# Benchmarks are meaningless without optimizations whatever the enclosing build
# type, so force -O3 rather than trusting CMAKE_BUILD_TYPE.
if(NOT MSVC)
    target_compile_options(bench PRIVATE -O3)
endif()

# Commit SHA for the disclosure block. Guessed at configure time and stamped
# into the binary; a stale value is fine because run.sh re-reads git for the
# final markdown header.
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE MYGRAD_COMMIT_SHA
    ERROR_QUIET
)
string(STRIP "${MYGRAD_COMMIT_SHA}" MYGRAD_COMMIT_SHA)
if(NOT MYGRAD_COMMIT_SHA)
    set(MYGRAD_COMMIT_SHA "unknown")
endif()
target_compile_definitions(bench PRIVATE MYGRAD_COMMIT_SHA="${MYGRAD_COMMIT_SHA}")
