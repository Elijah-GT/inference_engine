cmake_minimum_required(VERSION 3.16)

project(inference_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(inference_engine
	src/main.cpp
	src/tensor.cpp
	src/activations.cpp
 "include/ie/linear.h" "src/linear.cpp" "include/ie/sequential.h" "src/sequential.cpp")

target_include_directories(inference_engine PRIVATE
	include/ie
)

