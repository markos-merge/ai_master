cmake_minimum_required(VERSION 3.20)
project(image_filters LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Prefer installed copies; otherwise download them once into build/.
include(FetchContent)

find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    message(STATUS "pybind11 not found, fetching it")
    FetchContent_Declare(pybind11
        URL https://github.com/pybind/pybind11/archive/refs/tags/v3.0.1.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(pybind11)
endif()

# Eigen is header-only; only its include path and target are needed.
# Ignore the user package registry, otherwise an Eigen build tree from some
# unrelated project can be picked up.
set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)
find_package(Eigen3 CONFIG QUIET)
if(NOT Eigen3_FOUND)
    message(STATUS "Eigen3 not found, fetching it")
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(eigen
        URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(eigen)
endif()

pybind11_add_module(image_filters MODULE src/filters.cpp)

# Eigen::MatrixXd / Eigen::Vector3d, and the numpy <-> Eigen caster in
# pybind11/eigen.h, need these include directories.
target_link_libraries(image_filters PRIVATE Eigen3::Eigen)

target_compile_options(image_filters PRIVATE -O3 -Wall -Wextra -Wpedantic)

# Where the built module is found by build.sh
set_target_properties(image_filters PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
