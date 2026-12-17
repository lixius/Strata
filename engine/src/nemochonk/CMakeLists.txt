# engine/src/nemochonk/CMakeLists.txt - Standalone MI50 (gfx906) build for NemoChonk-Nano-95B-A7B
cmake_minimum_required(VERSION 3.24)

if(EXISTS "/opt/rocm")
  list(APPEND CMAKE_PREFIX_PATH "/opt/rocm" "/opt/rocm/lib/cmake")
endif()

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
  set(CMAKE_HIP_ARCHITECTURES "gfx906" CACHE STRING "HIP target architectures" FORCE)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_nemochonk VERSION 0.1.0 LANGUAGES C CXX HIP)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  set(_nc_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
else()
  set(_nc_engine_root "${CMAKE_SOURCE_DIR}")
  enable_language(C HIP)
endif()

find_package(hip REQUIRED)
find_package(rocblas CONFIG REQUIRED)
find_package(Threads REQUIRED)

# ---- Standalone ISA-dispatched strata_quant (AVX2/FMA/F16C mxfp4_q8_0 & q8_0_q8_0) ----
set(_nc_cpu_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$" OR NOT CMAKE_SYSTEM_PROCESSOR)
  set(_nc_cpu_x86 ON)
endif()

if(NOT TARGET strata_quant)
  set(_sq "${_nc_engine_root}")
  add_library(strata_quant STATIC
    ${_sq}/src/quant/types.cpp
    ${_sq}/src/quant/isa.cpp
    ${_sq}/src/quant/dispatch.cpp
    ${_sq}/src/quant/selfcheck.cpp
    ${_sq}/src/quant/act_ref.cpp
    ${_sq}/src/quant/dot_generic.cpp
    ${_sq}/src/quant/dequant.cpp
  )
  target_include_directories(strata_quant PUBLIC ${_sq}/include PRIVATE ${_sq}/src/quant)
  target_compile_options(strata_quant PRIVATE -O3)
  set_source_files_properties(${_sq}/src/quant/dot_generic.cpp ${_sq}/src/quant/act_ref.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off")

  if(_nc_cpu_x86)
    target_sources(strata_quant PRIVATE
      ${_sq}/src/quant/x86/dot_avx2.cpp
      ${_sq}/src/quant/x86/act_avx2.cpp
      ${_sq}/src/quant/x86/dot_avx.cpp
      ${_sq}/src/quant/x86/act_avx.cpp
      ${_sq}/src/quant/x86/dot_avx512.cpp
      ${_sq}/src/quant/x86/act_avx512.cpp
      ${_sq}/src/quant/sk_dispatch.cpp
      ${_sq}/src/quant/sk_codecs_base.cpp
      ${_sq}/src/quant/x86/sk_codecs_avx2.cpp
      ${_sq}/src/quant/x86/sk_codecs_avx512.cpp
    )
    target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1 STRATA_SK_X86_TIERS=1)
    set_source_files_properties(${_sq}/src/quant/sk_codecs_base.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
    set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(${_sq}/src/quant/x86/dot_avx2.cpp ${_sq}/src/quant/x86/act_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=fast")
    set_source_files_properties(${_sq}/src/quant/x86/dot_avx.cpp ${_sq}/src/quant/x86/act_avx.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
    set_source_files_properties(${_sq}/src/quant/x86/dot_avx512.cpp ${_sq}/src/quant/x86/act_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")
  else()
    target_sources(strata_quant PRIVATE ${_sq}/src/quant/sk_codecs.cpp)
  endif()
endif()

# ---- Common NemoChonk gfx906 HIP/Host build configuration ----
add_library(nc_build_opts INTERFACE)
target_include_directories(nc_build_opts INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_nc_engine_root}/include
)
target_compile_definitions(nc_build_opts INTERFACE
  STRATA_HIP_GFX906=1
  __HIP_PLATFORM_AMD__=1
)
target_compile_options(nc_build_opts INTERFACE
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-mavx2;-mfma;-mf16c;-Wno-unused-function>
  $<$<COMPILE_LANGUAGE:CXX>:-O3;-mavx2;-mfma;-mf16c;-Wno-unused-function>
)
target_link_libraries(nc_build_opts INTERFACE
  strata_quant
  roc::rocblas
  hip::host
  Threads::Threads
)

# ---- Main standalone engine: strata-nemochonk ----
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/nc_runner.hip.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/nc_main.cpp")
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/nc_runner.hip.cpp PROPERTIES LANGUAGE HIP)
  add_executable(strata-nemochonk
    ${CMAKE_CURRENT_SOURCE_DIR}/nc_runner.hip.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/nc_main.cpp
  )
  set_target_properties(strata-nemochonk PROPERTIES
    CXX_STANDARD 20
    HIP_STANDARD 20
    HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}"
  )
  target_link_libraries(strata-nemochonk PRIVATE nc_build_opts)
endif()

# ---- Standalone unit test: GDP + Dense + WideRes + Q8_0 MMVQ ----
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/nc_gdp_dense_test.cu")
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/tests/nc_gdp_dense_test.cu PROPERTIES LANGUAGE HIP)
  add_executable(nc_gdp_dense_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/nc_gdp_dense_test.cu
  )
  set_target_properties(nc_gdp_dense_test PROPERTIES
    CXX_STANDARD 20
    HIP_STANDARD 20
    HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}"
  )
  target_link_libraries(nc_gdp_dense_test PRIVATE nc_build_opts)
endif()

# ---- Standalone unit test: NoPE DSA + Shortcut Latent MXFP4 MoE ----
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/nc_dsa_moe_test.cu")
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/tests/nc_dsa_moe_test.cu PROPERTIES LANGUAGE HIP)
  add_executable(nc_dsa_moe_test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/nc_dsa_moe_test.cu
  )
  set_target_properties(nc_dsa_moe_test PROPERTIES
    CXX_STANDARD 20
    HIP_STANDARD 20
    HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}"
  )
  target_link_libraries(nc_dsa_moe_test PRIVATE nc_build_opts)
endif()
