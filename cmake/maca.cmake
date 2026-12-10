# cmake/maca.cmake - MetaX MACA (cu-bridge / mxcc) backend configuration.
# Included by cmake/target_arch.cmake when USE_MACA is ON.

if(DEFINED ENV{MACA_PATH} AND NOT "$ENV{MACA_PATH}" STREQUAL "")
  set(MACA_PATH "$ENV{MACA_PATH}")
elseif(EXISTS "/opt/maca")
  set(MACA_PATH "/opt/maca")
else()
  message(FATAL_ERROR "USE_MACA=ON requires MACA_PATH environment variable or /opt/maca to exist.")
endif()

if(NOT EXISTS "${MACA_PATH}")
  message(FATAL_ERROR "MACA_PATH='${MACA_PATH}' does not exist.")
endif()

set(BASALT_MACA ON)
add_compile_definitions(USE_MACA=1 BASALT_MACA=1)

# cu-bridge presents nvcc 11.6.55 to CMake, which rejects CMake's CUDA20 dialect check.
set(CMAKE_CUDA_STANDARD 17 CACHE STRING "CUDA C++ standard for cu-bridge" FORCE)
set(CMAKE_CUDA_STANDARD_REQUIRED OFF CACHE BOOL "" FORCE)

# Device architecture(s) to compile for. cu-bridge passes --offload-arch=<arch>
# straight through to mxcc; without an explicit arch a CPU-only build host
# falls back to the default xcore1000, which lacks xcore1500 device code.
set(BASALT_MACA_ARCH "xcore1500" CACHE STRING
    "MetaX device architectures (semicolon-separated) for --offload-arch")
mark_as_advanced(BASALT_MACA_ARCH)
foreach(_maca_arch IN LISTS BASALT_MACA_ARCH)
  string(APPEND CMAKE_CUDA_FLAGS " --offload-arch=${_maca_arch}")
endforeach()

# Compiler flags aligned with MetaX vLLM-metax (cu-bridge / mxgpu_llvm)
string(APPEND CMAKE_CUDA_FLAGS " --expt-relaxed-constexpr -mllvm -metaxgpu-GridDim-UseLdu")

set(_maca_include_dirs "${MACA_PATH}/include")
foreach(_maca_sub IN ITEMS mcr mctx)
  if(IS_DIRECTORY "${MACA_PATH}/include/${_maca_sub}")
    list(APPEND _maca_include_dirs "${MACA_PATH}/include/${_maca_sub}")
  endif()
endforeach()
if(DEFINED CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES AND CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES)
  list(APPEND _maca_include_dirs ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()
list(REMOVE_DUPLICATES _maca_include_dirs)
set(_gpu_include_directories ${_maca_include_dirs})
include_directories(SYSTEM ${_maca_include_dirs})

# Helper to register an imported shared library from ${MACA_PATH}/lib
function(_basalt_maca_import_lib target_name lib_file)
  if(NOT TARGET ${target_name})
    find_library(_maca_found_${target_name}
      NAMES ${lib_file}
      PATHS "${MACA_PATH}/lib" "${MACA_PATH}/lib64"
      NO_DEFAULT_PATH)
    if(_maca_found_${target_name})
      add_library(${target_name} SHARED IMPORTED)
      set_target_properties(${target_name} PROPERTIES
        IMPORTED_LOCATION "${_maca_found_${target_name}}"
        INTERFACE_INCLUDE_DIRECTORIES "${MACA_PATH}/include")
    endif()
  endif()
endfunction()

_basalt_maca_import_lib(maca::mcruntime mcruntime)
_basalt_maca_import_lib(maca::mcblas mcblas)
_basalt_maca_import_lib(maca::mcblasLt mcblasLt)
_basalt_maca_import_lib(maca::mcFlashAttn mcFlashAttn)
_basalt_maca_import_lib(maca::mctlassEx mctlassEx)

if(TARGET CUDA::cudart)
  set(_gpu_runtime_target CUDA::cudart)
elseif(TARGET maca::mcruntime)
  set(_gpu_runtime_target maca::mcruntime)
endif()

if(TARGET maca::mcblas)
  set(_gpu_blas_target maca::mcblas)
elseif(TARGET CUDA::cublas)
  set(_gpu_blas_target CUDA::cublas)
endif()

if(TARGET maca::mcblasLt)
  set(_gpu_blaslt_target maca::mcblasLt)
elseif(TARGET CUDA::cublasLt)
  set(_gpu_blaslt_target CUDA::cublasLt)
endif()

if(TARGET maca::mcFlashAttn)
  set(BASALT_HAS_MC_FLASH_ATTN ON)
  add_compile_definitions(BASALT_HAS_MC_FLASH_ATTN=1)
else()
  set(BASALT_HAS_MC_FLASH_ATTN OFF)
endif()

message(STATUS "basalt: MACA enabled (MACA_PATH=${MACA_PATH}, mcFlashAttn=${BASALT_HAS_MC_FLASH_ATTN})")
