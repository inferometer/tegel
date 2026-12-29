# src/oldgpu/row_product.cmake - the products of a few rows with packed weights: FP32 for any quantized type, 8-bit activations for some
add_library(tegel_rows STATIC src/oldgpu/row_product.cpp src/oldgpu/row_product_k.cu src/oldgpu/row_product_iq.cu
  src/oldgpu/row_product_block.cu src/oldgpu/row_product_fp.cu src/oldgpu/q8_rows.cu src/oldgpu/q16_rows.cu)
target_include_directories(tegel_rows PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(tegel_rows PUBLIC warnings basalt_backend_common ${_gpu_runtime_target})
set_target_properties(tegel_rows PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_RUNTIME_LIBRARY Static
  TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
# a long feed's products on the CPU; prompt_host.cpp picks the instruction set at run time
set(_prompt_host_srcs src/oldgpu/prompt_host.cpp src/oldgpu/prompt_host_avx2.cpp src/oldgpu/prompt_host_avx512.cpp
  src/oldgpu/prompt_host_scaled.cpp src/oldgpu/prompt_host_scaled_avx2.cpp src/oldgpu/prompt_host_low_bit.cpp
  src/oldgpu/prompt_host_low_bit_avx2.cpp src/oldgpu/prompt_host_low_bit_avx512.cpp)
set_source_files_properties(src/oldgpu/prompt_host_avx2.cpp src/oldgpu/prompt_host_scaled_avx2.cpp src/oldgpu/prompt_host_low_bit_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/oldgpu/prompt_host_avx512.cpp src/oldgpu/prompt_host_low_bit_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
if(BUILD_TESTING)
  add_executable(oldgpu_row_product_test tests/oldgpu/row_product_test.cpp)
  target_link_libraries(oldgpu_row_product_test PRIVATE tegel_rows basalt_backend_common ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME oldgpu_row_product_test COMMAND oldgpu_row_product_test)
  set_tests_properties(oldgpu_row_product_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(oldgpu_q8_rows_test tests/oldgpu/q8_rows_test.cpp)
  target_link_libraries(oldgpu_q8_rows_test PRIVATE tegel_rows basalt_backend_common ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME oldgpu_q8_rows_test COMMAND oldgpu_q8_rows_test)
  set_tests_properties(oldgpu_q8_rows_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(oldgpu_q16_rows_test tests/oldgpu/q16_rows_test.cpp)
  target_link_libraries(oldgpu_q16_rows_test PRIVATE tegel_rows basalt_backend_common ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME oldgpu_q16_rows_test COMMAND oldgpu_q16_rows_test)
  set_tests_properties(oldgpu_q16_rows_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # a long feed's products on the CPU against the card's
  add_executable(oldgpu_prompt_host_parity tests/oldgpu/prompt_host_parity.cpp ${_prompt_host_srcs})
  target_link_libraries(oldgpu_prompt_host_parity PRIVATE tegel_rows mmq kernels_cpu basalt_backend_common ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME oldgpu_prompt_host_parity COMMAND oldgpu_prompt_host_parity)
  set_tests_properties(oldgpu_prompt_host_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the same products of several rows in one pass over the weights against the product of one row (host only)
  add_executable(oldgpu_prompt_host_rows_test tests/oldgpu/prompt_host_rows_test.cpp ${_prompt_host_srcs})
  target_include_directories(oldgpu_prompt_host_rows_test PRIVATE include src)
  target_link_libraries(oldgpu_prompt_host_rows_test PRIVATE warnings kernels_cpu)
  basalt_cpu_test(NAME oldgpu_prompt_host_rows_test COMMAND oldgpu_prompt_host_rows_test)
  # what a row costs by rows an expert and threads; not a test
  add_executable(oldgpu_prompt_host_bench EXCLUDE_FROM_ALL tests/oldgpu/prompt_host_bench.cpp ${_prompt_host_srcs})
  target_include_directories(oldgpu_prompt_host_bench PRIVATE include src)
  target_link_libraries(oldgpu_prompt_host_bench PRIVATE warnings kernels_cpu Threads::Threads)
  # the link and the CPU at once; not a test
  add_executable(oldgpu_prompt_host_link_bench EXCLUDE_FROM_ALL tests/oldgpu/prompt_host_link_bench.cpp ${_prompt_host_srcs})
  target_include_directories(oldgpu_prompt_host_link_bench PRIVATE include src)
  target_link_libraries(oldgpu_prompt_host_link_bench PRIVATE warnings kernels_cpu Threads::Threads ${_gpu_runtime_target})
  # a line of speeds a type; not a test
  add_executable(oldgpu_types_bench EXCLUDE_FROM_ALL tests/oldgpu/types_bench.cu)
  target_link_libraries(oldgpu_types_bench PRIVATE tegel_rows mmq basalt_backend_common ${_gpu_runtime_target})
  set_target_properties(oldgpu_types_bench PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  # matrices that share their activations read apart and as one; not a test
  add_executable(oldgpu_rows_joined_bench EXCLUDE_FROM_ALL tests/oldgpu/rows_joined_bench.cu)
  target_link_libraries(oldgpu_rows_joined_bench PRIVATE tegel_rows basalt_backend_common ${_gpu_runtime_target})
  set_target_properties(oldgpu_rows_joined_bench PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  # NVFP4 with a few rows: FP32 activations against 8-bit ones; not a test, but built with them: it launches the kernels itself
  add_executable(oldgpu_nvfp4_few_bench tests/oldgpu/nvfp4_few_bench.cu)
  target_link_libraries(oldgpu_nvfp4_few_bench PRIVATE tegel_rows basalt_backend_common ${_gpu_runtime_target})
  set_target_properties(oldgpu_nvfp4_few_bench PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()
