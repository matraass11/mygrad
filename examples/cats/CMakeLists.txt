cmake_minimum_required(VERSION 3.14)
project(mnist_example LANGUAGES CXX)


if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (default: Release)" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find mygrad from the source tree
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../ mygrad_build EXCLUDE_FROM_ALL)

add_executable(cats
    main.cpp 
    src/processData.cpp
    src/modelRunner.cpp )
target_link_libraries(cats PRIVATE mygrad)

# stb is vendored third-party. SYSTEM keeps its eight -Wmissing-field-initializers
# out of the way; without it they drown every warning this target is here to show.
target_include_directories(cats SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external)

mygrad_set_warnings(cats)