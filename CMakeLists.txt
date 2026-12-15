cmake_minimum_required(VERSION 3.22)

project(archzkp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ARCHZKP_ENABLE_CUDA "Enable H100 CUDA (sm_90a) acceleration kernels" ON)
option(ARCHZKP_BUILD_TESTS "Build CTest unit & end-to-end test binaries" ON)
option(ARCHZKP_NATIVE_ARCH "Enable -march=native on host CPU" ON)

# Auto-detect pre-staged course cluster CUDA 13.2 toolchain if nvcc is not already in PATH
set(_CLUSTER_CUDA_ROOT "/mnt/oss/user/imzzy1201/flashprove-toolchain/cuda-13.2.86/nvidia/cu13")
if(ARCHZKP_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "${_CLUSTER_CUDA_ROOT}/bin/nvcc")
        set(CMAKE_CUDA_COMPILER "${_CLUSTER_CUDA_ROOT}/bin/nvcc")
    endif()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "90a")
        endif()
        if(NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION)
            set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        find_package(CUDAToolkit REQUIRED)
        message(STATUS "ArchZKP CUDA enabled: compiler=${CMAKE_CUDA_COMPILER}, arch=${CMAKE_CUDA_ARCHITECTURES}")
        if(EXISTS "${_CLUSTER_CUDA_ROOT}/lib")
            set(CMAKE_BUILD_RPATH "${_CLUSTER_CUDA_ROOT}/lib")
            set(CMAKE_INSTALL_RPATH "${_CLUSTER_CUDA_ROOT}/lib")
        endif()
        set(ARCHZKP_HAS_CUDA TRUE)
    else()
        message(STATUS "CUDA compiler not found; building pure C++20 OpenMP CPU mode")
        set(ARCHZKP_HAS_CUDA FALSE)
    endif()
else()
    set(ARCHZKP_HAS_CUDA FALSE)
endif()

find_package(OpenMP)

# Collect existing CPU & CUDA implementation units incrementally (zero merge conflicts across modules)
set(ARCHZKP_CPU_CANDIDATES
    src/cpu/common_luts.cpp
    src/cpu/field.cpp
    src/cpu/crypto.cpp
    src/cpu/ntt.cpp
    src/cpu/pcs.cpp
    src/cpu/iop.cpp
    src/cpu/vm.cpp
    src/cpu/setup_link.cpp
    src/cpu/pools.cpp
    src/cpu/protocol.cpp
)

set(ARCHZKP_CUDA_CANDIDATES
    src/cuda/field.cu
    src/cuda/crypto.cu
    src/cuda/ntt.cu
    src/cuda/pcs.cu
    src/cuda/iop.cu
    src/cuda/vm_imma.cu
    src/cuda/pools_stream.cu
)

set(ARCHZKP_CORE_SOURCES "")
foreach(_src IN LISTS ARCHZKP_CPU_CANDIDATES)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        list(APPEND ARCHZKP_CORE_SOURCES "${_src}")
    endif()
endforeach()

if(ARCHZKP_HAS_CUDA)
    foreach(_cu IN LISTS ARCHZKP_CUDA_CANDIDATES)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_cu}")
            list(APPEND ARCHZKP_CORE_SOURCES "${_cu}")
        endif()
    endforeach()
endif()

if(ARCHZKP_CORE_SOURCES)
    add_library(archzkp_core STATIC ${ARCHZKP_CORE_SOURCES})
    target_include_directories(archzkp_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(ARCHZKP_HAS_CUDA)
        target_compile_definitions(archzkp_core PUBLIC ARCHZKP_CUDA_ENABLED=1)
        target_link_libraries(archzkp_core PUBLIC CUDA::cudart)
        set_target_properties(archzkp_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(archzkp_core PUBLIC OpenMP::OpenMP_CXX)
    endif()
    set(_ARCHZKP_CXX_PERF_FLAGS "")
    set(_ARCHZKP_CUDA_XCOMP_FLAGS "")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        if(ARCHZKP_NATIVE_ARCH)
            list(APPEND _ARCHZKP_CXX_PERF_FLAGS -march=native -fno-math-errno)
            list(APPEND _ARCHZKP_CUDA_XCOMP_FLAGS -march=native -fno-math-errno)
        endif()
        if(OpenMP_CXX_FOUND)
            list(APPEND _ARCHZKP_CUDA_XCOMP_FLAGS -fopenmp)
        endif()
        target_compile_options(archzkp_core PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-O3>
            $<$<COMPILE_LANGUAGE:CXX>:-Wall>
            $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
            $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        )
        foreach(_f IN LISTS _ARCHZKP_CXX_PERF_FLAGS)
            target_compile_options(archzkp_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${_f}>)
        endforeach()
        if(_ARCHZKP_CUDA_XCOMP_FLAGS)
            string(JOIN "," _ARCHZKP_CUDA_XCOMP_STR ${_ARCHZKP_CUDA_XCOMP_FLAGS})
            target_compile_options(archzkp_core PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_ARCHZKP_CUDA_XCOMP_STR}>
            )
        endif()
    endif()
else()
    add_library(archzkp_core INTERFACE)
    target_include_directories(archzkp_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(ARCHZKP_HAS_CUDA)
        target_compile_definitions(archzkp_core INTERFACE ARCHZKP_CUDA_ENABLED=1)
        target_link_libraries(archzkp_core INTERFACE CUDA::cudart)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(archzkp_core INTERFACE OpenMP::OpenMP_CXX)
    endif()
endif()

# Standalone CLI executables (registered automatically once present)
foreach(_cli IN ITEMS archzkp_setup archzkp_link archzkp_prove archzkp_verify archzkp_serve_q12)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/${_cli}.cpp")
        add_executable(${_cli} "src/cli/${_cli}.cpp")
        target_link_libraries(${_cli} PRIVATE archzkp_core)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${_cli} PRIVATE -O3 -Wall -Wextra ${_ARCHZKP_CXX_PERF_FLAGS})
        endif()
    endif()
endforeach()

# CTest suite (registered automatically for all tests/cpp/test_*.cpp)
if(ARCHZKP_BUILD_TESTS)
    enable_testing()
    file(GLOB ARCHZKP_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_*.cpp")
    foreach(_test_src IN LISTS ARCHZKP_TEST_SOURCES)
        get_filename_component(_test_name "${_test_src}" NAME_WE)
        add_executable(${_test_name} "${_test_src}")
        target_link_libraries(${_test_name} PRIVATE archzkp_core)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${_test_name} PRIVATE -O3 -Wall -Wextra ${_ARCHZKP_CXX_PERF_FLAGS})
        endif()
        add_test(NAME ${_test_name} COMMAND ${_test_name})
    endforeach()
endif()
