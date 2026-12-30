# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its kernels, its library and its tests.
add_library(mistral5_kernels STATIC src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/moe_ring.cu src/models/mistral5/kernels/peer.cu
  src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/streams.cu src/models/mistral5/kernels/vision.cu)
target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mistral5_kernels PUBLIC ${_gpu_runtime_target})
set_target_properties(mistral5_kernels PROPERTIES CUDA_ARCHITECTURES "${BASALT_CUDA_ARCH_A}")   # the indexer's block-scaled mma
if(BASALT_TEGEL_OLDGPU)   # the sparse attention's counterparts for cards without FP8 tensor cores
  target_sources(mistral5_kernels PRIVATE src/models/mistral5/oldgpu/kernels.cu src/models/mistral5/oldgpu/prompt_attend.cu src/models/mistral5/oldgpu/prompt_scan.cu src/models/mistral5/oldgpu/prompt_scores.cu
    src/models/mistral5/oldgpu/pictures_kernels.cu)
  target_link_libraries(mistral5_kernels PUBLIC tegel_oldgpu)
  target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(mistral5_kernels PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()
add_library(model_mistral5 STATIC src/models/mistral5/adapter.cpp src/models/mistral5/pack.cpp src/models/mistral5/model.cpp
  src/models/mistral5/prompt.cpp src/models/mistral5/experts.cpp src/models/mistral5/peer_direct.cpp src/models/mistral5/session.cpp src/models/mistral5/session_decode.cpp
  src/models/mistral5/session_forward.cpp src/models/mistral5/session_mtp.cpp src/models/mistral5/session_batch.cpp src/models/mistral5/session_state.cpp
  src/models/mistral5/session_prompt.cpp src/models/mistral5/memory_plan.cpp
  src/models/mistral5/vision.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_mistral5 PUBLIC model tokenizer spec engine_session mistral5_kernels expert_tier tiers session_core kernels
  kernels_cpu prefill_mxfp8 core vision_core cublas_library ${_gpu_runtime_target})
if(BASALT_TEGEL_OLDGPU)
  target_sources(model_mistral5 PRIVATE src/models/mistral5/oldgpu/model.cpp src/models/mistral5/oldgpu/stage.cpp src/models/mistral5/oldgpu/drafter.cpp src/models/mistral5/oldgpu/pictures.cpp)
endif()

if(BUILD_TESTING)
  add_executable(mistral5_kernels_parity src/models/mistral5/kernels/kernels_parity.cpp)
  if(NOT BASALT_TEGEL_OLDGPU)   # block-scaled MMA
    target_sources(mistral5_kernels_parity PRIVATE src/models/mistral5/kernels/bench_mma_peak.cu)
  endif()
  set_target_properties(mistral5_kernels_parity PROPERTIES CUDA_ARCHITECTURES "${BASALT_CUDA_ARCH_A}")
  target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels kernels prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
  add_executable(mistral5_sdsa_parity src/models/mistral5/kernels/sdsa_parity.cpp)
  target_include_directories(mistral5_sdsa_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_sdsa_parity PRIVATE mistral5_kernels kernels ${_gpu_runtime_target})
  if(BASALT_TEGEL_OLDGPU)   # the top-k is common; mistral5_oldgpu_parity has the counterparts of the rest
    basalt_gpu_test(MUST_RUN NAME mistral5_sdsa_parity COMMAND mistral5_sdsa_parity --topk)
  else()
    basalt_gpu_test(NAME mistral5_sdsa_parity COMMAND mistral5_sdsa_parity)
  endif()
  if(BASALT_TEGEL_OLDGPU)
    add_executable(mistral5_oldgpu_parity src/models/mistral5/oldgpu/kernels_parity.cpp)
    target_include_directories(mistral5_oldgpu_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(mistral5_oldgpu_parity PRIVATE mistral5_kernels basalt_backend_common ${_gpu_runtime_target})
    basalt_gpu_test(MUST_RUN NAME mistral5_oldgpu_parity COMMAND mistral5_oldgpu_parity)
    set_tests_properties(mistral5_oldgpu_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(mistral5_pictures_parity src/models/mistral5/oldgpu/pictures_parity.cpp)
    target_include_directories(mistral5_pictures_parity PRIVATE ${_gpu_include_directories})
    target_link_libraries(mistral5_pictures_parity PRIVATE model_mistral5 ${_gpu_runtime_target})
    basalt_gpu_test(MUST_RUN NAME mistral5_pictures_parity COMMAND mistral5_pictures_parity)
    set_tests_properties(mistral5_pictures_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(mistral5_oldgpu_drafter_test src/models/mistral5/oldgpu/drafter_test.cpp)
    target_include_directories(mistral5_oldgpu_drafter_test PRIVATE ${_gpu_include_directories})
    target_link_libraries(mistral5_oldgpu_drafter_test PRIVATE model_mistral5 ${_gpu_runtime_target})
    basalt_cpu_test(NAME mistral5_oldgpu_drafter_test COMMAND mistral5_oldgpu_drafter_test)
  endif()
  add_executable(mistral5_peer_exchange_parity src/models/mistral5/kernels/peer_exchange_parity.cpp)
  target_include_directories(mistral5_peer_exchange_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_peer_exchange_parity PRIVATE mistral5_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_peer_exchange_parity COMMAND mistral5_peer_exchange_parity)
  set_tests_properties(mistral5_peer_exchange_parity PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(mistral5_vision_test src/models/mistral5/vision_test.cpp)
  target_link_libraries(mistral5_vision_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_vision_test COMMAND mistral5_vision_test)
  add_executable(mistral5_kv_ensure_test src/models/mistral5/kv_ensure_test.cpp)
  target_include_directories(mistral5_kv_ensure_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME mistral5_kv_ensure_test COMMAND mistral5_kv_ensure_test)
  add_executable(mistral5_vision_parity src/models/mistral5/vision_parity.cpp)
  target_link_libraries(mistral5_vision_parity PRIVATE model_mistral5)
endif()
