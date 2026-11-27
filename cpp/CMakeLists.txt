cmake_minimum_required(VERSION 3.24)
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "")
project(veystrix_render_cpp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT DEFINED MLX_ROOT)
  execute_process(
    COMMAND python3 -c "import mlx.core, pathlib; print(pathlib.Path(mlx.core.__file__).parent)"
    OUTPUT_VARIABLE _PY_MLX_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(_PY_MLX_ROOT)
    set(MLX_ROOT "${_PY_MLX_ROOT}" CACHE PATH "MLX install root")
  endif()
endif()

find_package(MLX CONFIG QUIET PATHS "${MLX_ROOT}/share/cmake/MLX" NO_DEFAULT_PATH)
if(MLX_FOUND)
  message(STATUS "MLX found: ${MLX_VERSION} (${MLX_INCLUDE_DIRS})")
else()
  message(STATUS "MLX CMake package not found; building CPU/S3-FIFO core only")
endif()

add_library(vr_io STATIC
  src/native_read.c
  src/s3fifo_pool.cpp
)
target_include_directories(vr_io PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_source_files_properties(src/native_read.c PROPERTIES LANGUAGE C)

if(MLX_FOUND)
  add_library(vr_kernels STATIC
    src/ops.cpp
    src/mamba_kernel.cpp
    src/nemo_attention.cpp
    src/safetensors_reader.cpp
    src/nemotron_h_engine.cpp
  )
  target_include_directories(vr_kernels PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${MLX_INCLUDE_DIRS}
  )
  target_link_libraries(vr_kernels PUBLIC vr_io mlx)

  add_library(veystrix_render_c SHARED
    src/c_api.cpp
  )
  target_include_directories(veystrix_render_c PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${MLX_INCLUDE_DIRS}
  )
  target_link_libraries(veystrix_render_c PRIVATE vr_kernels)
  set_target_properties(veystrix_render_c PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    BUILD_RPATH "${MLX_ROOT}/lib"
    INSTALL_RPATH "${MLX_ROOT}/lib"
  )

  add_executable(test_kernels tests/test_kernels.cpp)
  target_link_libraries(test_kernels PRIVATE vr_kernels)
  set_target_properties(test_kernels PROPERTIES
    BUILD_RPATH "${MLX_ROOT}/lib"
    INSTALL_RPATH "${MLX_ROOT}/lib"
  )
endif()

add_executable(test_s3fifo_pool tests/test_s3fifo_pool.cpp)
target_link_libraries(test_s3fifo_pool PRIVATE vr_io)
