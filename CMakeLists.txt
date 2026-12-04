# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(aurora_ort_ane_ep VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Headers of the ONNX Runtime release the EP is built against (C API only;
# the EP links nothing from ONNX Runtime and gets the API table at load time).
set(ORT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include"
    CACHE PATH "ONNX Runtime include directory")
# drm/ane_accel.h includes "drm.h" from the libdrm/kernel uapi headers.
find_path(DRM_UAPI_DIR drm.h PATHS /usr/include/drm /usr/include/libdrm REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

add_library(onnxruntime_providers_ane SHARED
  src/ane_device.cpp
  src/ane_ep.cpp
  src/compiler.cpp
  src/json.cpp)
target_include_directories(onnxruntime_providers_ane PRIVATE
  src
  "${ORT_INCLUDE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/linux-uapi"
  "${DRM_UAPI_DIR}")
target_compile_definitions(onnxruntime_providers_ane PRIVATE
  AURORA_ANE_EP_VERSION="${PROJECT_VERSION}")
target_compile_options(onnxruntime_providers_ane PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(onnxruntime_providers_ane PRIVATE OpenSSL::Crypto)
target_link_options(onnxruntime_providers_ane PRIVATE -Wl,--no-undefined -Wl,-z,defs)

include(GNUInstallDirs)
install(TARGETS onnxruntime_providers_ane LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
