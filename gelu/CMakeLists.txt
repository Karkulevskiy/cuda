cmake_minimum_required(VERSION 3.16)

set(CMAKE_ASC_ARCHITECTURES "dav-2201" CACHE STRING "NPU architecture")
set(CMAKE_ASC_RUN_MODE "sim" CACHE STRING "ASC run mode: npu, cpu or sim")

find_package(ASC REQUIRED)

project(gelu LANGUAGES ASC CXX)

set_source_files_properties(gelu.cpp PROPERTIES LANGUAGE ASC)
add_executable(gelu gelu.cpp)

target_compile_options(gelu PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
    $<$<COMPILE_LANGUAGE:ASC>:-D__INTEL_LLVM_COMPILER=1>
    $<$<COMPILE_LANGUAGE:ASC>:-DSYCL_LANGUAGE_VERSION=202001>
)

target_link_libraries(gelu PRIVATE m)
