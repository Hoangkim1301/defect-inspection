cmake_minimum_required(VERSION 3.16)
project(ort_infer CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Pass the unpacked ONNX Runtime release (https://github.com/microsoft/onnxruntime/releases, e.g.
# onnxruntime-linux-x64-<version>.tgz) with -DORT_DIR=/path/to/onnxruntime-linux-x64-<version>
set(ORT_DIR "" CACHE PATH "Unpacked ONNX Runtime release directory")
if(NOT ORT_DIR)
  message(FATAL_ERROR "Set -DORT_DIR=<unpacked onnxruntime release>")
endif()

add_executable(ort_infer ort_infer.cpp)
target_include_directories(ort_infer PRIVATE ${ORT_DIR}/include)
target_link_directories(ort_infer PRIVATE ${ORT_DIR}/lib)
target_link_libraries(ort_infer PRIVATE onnxruntime)
set_target_properties(ort_infer PROPERTIES BUILD_RPATH ${ORT_DIR}/lib INSTALL_RPATH ${ORT_DIR}/lib)
target_compile_options(ort_infer PRIVATE -Wall -Wextra)
