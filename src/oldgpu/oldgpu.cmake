# src/oldgpu/oldgpu.cmake - what the models share on cards without FP8 tensor cores: dense products and the tier of routed
# experts. A model brings its own kernels and an ExpertModel.
add_library(tegel_oldgpu STATIC src/oldgpu/dense.cpp src/oldgpu/rows.cu src/oldgpu/routing.cu src/oldgpu/row_experts.cu
  src/oldgpu/row_experts.cpp src/oldgpu/expert_product.cpp src/oldgpu/expert_side.cpp src/oldgpu/experts.cpp src/oldgpu/top_logits.cu)
target_include_directories(tegel_oldgpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(tegel_oldgpu PUBLIC basalt_backend_common mmq tiers core platform ${_gpu_runtime_target})
set_target_properties(tegel_oldgpu PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
if(BUILD_TESTING)
  add_executable(oldgpu_experts_test tests/oldgpu/experts_test.cpp)
  target_link_libraries(oldgpu_experts_test PRIVATE tegel_oldgpu)
  basalt_gpu_test(NAME oldgpu_experts_test COMMAND oldgpu_experts_test)
  add_executable(oldgpu_kernels_test tests/oldgpu/kernels_test.cpp)
  target_link_libraries(oldgpu_kernels_test PRIVATE tegel_oldgpu)
  basalt_gpu_test(NAME oldgpu_kernels_test COMMAND oldgpu_kernels_test)
  # the lists of the highest logits, and the host sampler's picks from them, against the whole rows
  add_executable(oldgpu_top_logits_test tests/oldgpu/top_logits_test.cpp)
  target_link_libraries(oldgpu_top_logits_test PRIVATE model warnings tegel_oldgpu)
  basalt_gpu_test(NAME oldgpu_top_logits_test COMMAND oldgpu_top_logits_test)
  set_tests_properties(oldgpu_experts_test oldgpu_kernels_test oldgpu_top_logits_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
