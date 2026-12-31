# src/models/gemma4/oldgpu/gemma4_oldgpu.cmake - Gemma 4 on cards without FP8 tensor cores (sm_61, sm_75, sm_86): its own
# kernels, their host twins, the stage of layers and the model. Included from cmake/model_libs.cmake in Tegel builds.
add_library(gemma4_oldgpu STATIC src/models/gemma4/oldgpu/kernels.cu src/models/gemma4/oldgpu/attend.cu src/models/gemma4/oldgpu/kernels_host.cpp)
target_link_libraries(gemma4_oldgpu PRIVATE core)   # device_tensor_cores
target_include_directories(gemma4_oldgpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gemma4_oldgpu PUBLIC ${_gpu_runtime_target})
set_target_properties(gemma4_oldgpu PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
target_sources(model_gemma4 PRIVATE src/models/gemma4/oldgpu/stage.cpp src/models/gemma4/oldgpu/model.cpp)
target_link_libraries(model_gemma4 PUBLIC gemma4_oldgpu tegel_oldgpu)
if(BUILD_TESTING)
  add_executable(gemma4_oldgpu_parity src/models/gemma4/oldgpu/kernels_parity.cpp)
  target_link_libraries(gemma4_oldgpu_parity PRIVATE gemma4_oldgpu tegel_oldgpu)
  basalt_gpu_test(MUST_RUN NAME gemma4_oldgpu_parity COMMAND gemma4_oldgpu_parity)
  set_tests_properties(gemma4_oldgpu_parity PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(gemma4_oldgpu_chats_test tests/oldgpu/gemma4_chats_test.cpp)
  target_link_libraries(gemma4_oldgpu_chats_test PRIVATE model_gemma4)
  basalt_gpu_test(MUST_RUN NAME gemma4_oldgpu_chats_test COMMAND gemma4_oldgpu_chats_test)
  set_tests_properties(gemma4_oldgpu_chats_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()
