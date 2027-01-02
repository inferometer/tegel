# cmake/model_libs.cmake - the model registry, every model's libraries and their tests, and the composition root that registers them.
# Included from the top-level CMakeLists.txt at its place in the order.

# ---- artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

# ---- model adapters ---------------------------------------------------
# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(model STATIC src/model/registry.cpp src/model/window_prices.cpp src/model/flag_table.cpp src/model/oldgpu_flags.cpp src/model/rope_flags.cpp src/model/kv_formats.cpp src/model/memory_plan.cpp src/model/route_flags.cpp src/model/start.cpp src/model/batch_check.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp src/model/host_sampler.cpp src/model/conversation_session.cpp src/model/conversation_slots.cpp)
target_compile_definitions(model PRIVATE BASALT_KNOWN_MODELS="${_basalt_known}" BASALT_BUILT_MODELS="${_basalt_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(model PUBLIC core artifact warnings)
if(NOT MSVC)   # its sum over the vocabulary compiles to vector code only where a comparison may not trap
  set_source_files_properties(src/model/host_sampler.cpp PROPERTIES COMPILE_OPTIONS -fno-trapping-math)
endif()

# TEGEL-BEGIN: routed experts in page-locked RAM, for any model on an old GPU
if(BASALT_TEGEL_OLDGPU)
  add_library(tegel_ram_experts STATIC src/oldgpu/ram_experts.cpp)
  target_include_directories(tegel_ram_experts PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(tegel_ram_experts PUBLIC core platform PRIVATE warnings)
  if(BUILD_TESTING)
    add_executable(oldgpu_ram_places_test tests/oldgpu/ram_places_test.cpp)
    target_include_directories(oldgpu_ram_places_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(oldgpu_ram_places_test PRIVATE warnings)
    basalt_cpu_test(NAME oldgpu_ram_places_test COMMAND oldgpu_ram_places_test)
    # brings its own allocation, pin and file reads, so it links none of core's
    add_executable(oldgpu_ram_experts_test tests/oldgpu/ram_experts_test.cpp src/oldgpu/ram_experts.cpp)
    target_include_directories(oldgpu_ram_experts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(oldgpu_ram_experts_test PRIVATE warnings)
    basalt_cpu_test(NAME oldgpu_ram_experts_test COMMAND oldgpu_ram_experts_test)
    add_executable(oldgpu_file_stream_test tests/oldgpu/file_stream_test.cpp)
    target_include_directories(oldgpu_file_stream_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(oldgpu_file_stream_test PRIVATE core ${_gpu_runtime_target})
    basalt_cpu_test(NAME oldgpu_file_stream_test COMMAND oldgpu_file_stream_test)
    add_executable(oldgpu_file_misses_test tests/oldgpu/file_misses_test.cpp)
    target_include_directories(oldgpu_file_misses_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(oldgpu_file_misses_test PRIVATE core ${_gpu_runtime_target})
    basalt_cpu_test(NAME oldgpu_file_misses_test COMMAND oldgpu_file_misses_test)
  endif()
endif()
# TEGEL-END
if(BASALT_MODEL_QWEN4EXP)
# TEGEL-BEGIN: Qwen4 old-GPU portable extension kernels compiled for every profile arch (not the sm80/86
# upstream subset); linked into model_qwen4exp so every executable that links the model gets the ops table.
if(BASALT_TEGEL_OLDGPU)
  add_library(model_qwen4exp_oldgpu_ext STATIC src/models/qwen4exp/backend_ext_kernels.cu
    src/models/qwen4exp/backend_ext_gemm.cu
    src/models/qwen4exp/backend_ext_bf16_cores.cu
    src/models/qwen4exp/backend_ext_hc_chunk.cu
    src/models/qwen4exp/backend_ext_prompt.cpp
    src/models/qwen4exp/backend_ext_prompt_qsa.cu
    src/models/qwen4exp/backend_ext_row_products_v1.cu
    src/models/qwen4exp/backend_ext_row_products_v1_ahead.cu
    src/models/qwen4exp/backend_ext_row_products_v2.cu
    src/models/qwen4exp/backend_ext_row_products_v2_ahead.cu
    src/models/qwen4exp/backend_ext_row_products_v4.cu
    src/models/qwen4exp/backend_ext_row_products_v4_ahead.cu
    src/models/qwen4exp/backend_ext_row_products_v8.cu
    src/models/qwen4exp/backend_ext_row_products_v8_ahead.cu
    src/models/qwen4exp/backend_ext_row_products_v1_rare.cu
    src/models/qwen4exp/backend_ext_row_products_v4_rare.cu
    src/models/qwen4exp/backend_ext_row_products_v8_rare.cu
    src/models/qwen4exp/backend_ext_row_products_of.cu
    src/models/qwen4exp/backend_ext_row.cu
    src/models/qwen4exp/backend_ext_hc_read.cu
    src/models/qwen4exp/backend_ext_hc_read_rows.cu
    src/models/qwen4exp/backend_ext_qsa.cu
    src/models/qwen4exp/backend_ext_qsa_select.cu
    src/models/qwen4exp/backend_ext_qsa_index.cu
    src/models/qwen4exp/oldgpu_history.cu)
  set_target_properties(model_qwen4exp_oldgpu_ext PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_RUNTIME_LIBRARY Static
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    TEGEL_KEEP_PROFILE_ARCHS TRUE)
  target_include_directories(model_qwen4exp_oldgpu_ext PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(model_qwen4exp_oldgpu_ext PUBLIC warnings mmq tegel_oldgpu ${_gpu_runtime_target})
endif()
# TEGEL-END
add_library(model_qwen4exp STATIC src/models/qwen4exp/adapter.cpp src/models/qwen4exp/flags.cpp
  # TEGEL-BEGIN: old-GPU Qwen4 extension table + host capability/format/memory planner
  src/models/qwen4exp/backend_ext.cpp src/models/qwen4exp/oldgpu_plan.cpp
  src/models/qwen4exp/oldgpu_runtime.cpp
  src/models/qwen4exp/oldgpu_session.cpp
  src/models/qwen4exp/host_routing.cpp
  src/models/qwen4exp/host_rows.cpp
  src/models/qwen4exp/oldgpu_prompt_rows.cpp
  # TEGEL-END
  src/models/qwen4exp/load/engine_local.cpp
  src/models/qwen4exp/load/peers.cpp
  src/models/qwen4exp/load/split.cpp
  src/models/qwen4exp/load/dense_i8.cpp
  src/models/qwen4exp/load/helpers.cpp
  src/models/qwen4exp/load/model.cpp
  src/models/qwen4exp/load/layer_plan.cpp
  src/models/qwen4exp/load/weights.cpp
  src/models/qwen4exp/load/memory_plan.cpp
  src/models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/load/sessions.cpp
  src/models/qwen4exp/load/sources.cpp
  src/models/qwen4exp/load/cache_size.cpp
  src/models/qwen4exp/load/late_bytes.cpp
  src/models/qwen4exp/load/cache_fill.cpp
  src/models/qwen4exp/load/token_path.cpp
  src/models/qwen4exp/load/resident_plan.cpp
  src/models/qwen4exp/load/resident_load.cpp
  src/models/qwen4exp/load/prompt_split.cpp
  src/models/qwen4exp/load/dispatch.cpp
  src/models/qwen4exp/load/prefill.cpp
  src/models/qwen4exp/load/decode.cpp
  src/models/qwen4exp/serve/batch.cpp
  src/models/qwen4exp/serve/commands.cpp
  src/models/qwen4exp/serve/kv.cpp
  src/models/qwen4exp/serve/kv_pool_floor.cpp
  src/models/qwen4exp/serve/loans.cpp
  src/models/qwen4exp/serve/loan_moves.cpp
  src/models/qwen4exp/serve/memory.cpp
  src/models/qwen4exp/serve/prompt.cpp
  src/models/qwen4exp/serve/prompt_split.cpp
  src/models/qwen4exp/serve/session.cpp
  src/models/qwen4exp/serve/slots.cpp
  src/models/qwen4exp/serve/slot_read.cpp
  src/models/qwen4exp/serve/prompt_read.cpp
  src/models/qwen4exp/serve/serve.cpp
  src/models/qwen4exp/serve/solo.cpp
  src/models/qwen4exp/serve/vision.cpp
  src/models/qwen4exp/serve/tier_profile.cpp
  src/models/qwen4exp/serve/tiers.cpp
  src/models/qwen4exp/serve/verify.cpp
  src/models/qwen4exp/measure/gpu_modes.cpp
  src/models/qwen4exp/measure/dump_set.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/control_vectors.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/load/engine_run.cpp)
target_include_directories(model_qwen4exp PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_include_directories(model_qwen4exp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_qwen4exp PUBLIC model tokenizer serve_shared model_qwen4exp_engine engine_session session_core grammar model_qwen4exp_prefill spec ${_gpu_runtime_target})
# TEGEL-BEGIN: qwen4exp old-GPU extension registration/planner links the old-GPU backend registries
if(BASALT_TEGEL_OLDGPU)
  target_link_libraries(model_qwen4exp PUBLIC model_qwen4exp_oldgpu_ext tegel_oldgpu)
  tegel_link_backends(model_qwen4exp)
endif()
# TEGEL-END
find_program(_qwen4exp_cuobjdump NAMES cuobjdump
  HINTS "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH NO_CACHE)
if(_qwen4exp_cuobjdump)
  # qwen4exp and the shared CUDA archives it links into basalt. The linked-binary test checks coverage.
  set(_qwen4exp_kernel_archives
    core kernels kernels_tile window_gemm fp8_tma mmq
    prefill_i8 prefill_q8 prefill_fp4 prefill_mxfp8 vision_cuda
    model_qwen4exp_kernels model_qwen4exp_hc_fp8_mix model_qwen4exp_prefill model_qwen4exp_moe_fused)
  set(_qwen4exp_stack_least 0)
  # TEGEL-BEGIN: the last two hold no kernel here (oldgpu_kept.cmake); the limit stays what it was with all of Basalt's kernels
  if(BASALT_TEGEL_OLDGPU)
    list(REMOVE_ITEM _qwen4exp_kernel_archives model_qwen4exp_prefill model_qwen4exp_moe_fused)
    set(_qwen4exp_stack_least 1248)
  endif()
  # TEGEL-END
  set(_qwen4exp_stack_inputs)
  foreach(_archive IN LISTS _qwen4exp_kernel_archives)
    list(APPEND _qwen4exp_stack_inputs "$<TARGET_FILE:${_archive}>")
  endforeach()
  set(_qwen4exp_stack_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/qwen4exp/$<CONFIG>")
  set(_qwen4exp_stack_header "${_qwen4exp_stack_dir}/qwen4exp_kernel_stack.hpp")
  set(_qwen4exp_stack_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_kernel_stack.cmake")
  add_custom_command(OUTPUT "${_qwen4exp_stack_header}"
    COMMAND "${CMAKE_COMMAND}" "-DCUOBJDUMP=${_qwen4exp_cuobjdump}"
      "-DINPUTS=${_qwen4exp_stack_inputs}" "-DOUTPUT=${_qwen4exp_stack_header}" "-DLEAST=${_qwen4exp_stack_least}" -P "${_qwen4exp_stack_script}"
    DEPENDS ${_qwen4exp_kernel_archives} "${_qwen4exp_stack_script}" "${_qwen4exp_cuobjdump}"
    COMMENT "Measuring qwen4exp kernel stack sizes"
    VERBATIM)
  target_sources(model_qwen4exp PRIVATE "${_qwen4exp_stack_header}")
  target_include_directories(model_qwen4exp PRIVATE "${_qwen4exp_stack_dir}")
  target_compile_definitions(model_qwen4exp PRIVATE BASALT_QWEN4EXP_HAS_KERNEL_STACK)
endif()
if(BUILD_TESTING)
  # a peer's deal: the experts the main card lacks, then copies of its coldest in the room left (CPU only)
  add_executable(qwen4exp_peer_deal_test tests/models/qwen4exp/load/peer_deal_test.cpp src/model/multi_gpu.cpp
                 src/model/peer_hooks.cpp src/model/split_hooks.cpp)
  target_include_directories(qwen4exp_peer_deal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_peer_deal_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_peer_deal_test COMMAND qwen4exp_peer_deal_test)
  add_executable(qwen4exp_tier_rank_test tests/models/qwen4exp/serve/tier_rank_test.cpp)
  target_include_directories(qwen4exp_tier_rank_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_tier_rank_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_tier_rank_test COMMAND qwen4exp_tier_rank_test)
  # a record on the wrong device is fenced by draining the stream, not left as a stale event (GPU only)
  add_executable(qwen4exp_record_event_test tests/models/qwen4exp/serve/record_event_test.cpp)
  target_include_directories(qwen4exp_record_event_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_record_event_test PRIVATE warnings ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen4exp_record_event_test COMMAND qwen4exp_record_event_test)
  set_tests_properties(qwen4exp_record_event_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(qwen4exp_verify_table_puts_test tests/models/qwen4exp/verify_table_puts_test.cpp)
  target_include_directories(qwen4exp_verify_table_puts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_verify_table_puts_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_verify_table_puts_test COMMAND qwen4exp_verify_table_puts_test)
  add_executable(qwen4exp_slot_read_test tests/models/qwen4exp/serve/slot_read_test.cpp)
  target_include_directories(qwen4exp_slot_read_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_slot_read_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_slot_read_test COMMAND qwen4exp_slot_read_test)
  # the reading_ claim protocol: a read's claim gates the serving round's reclaim of the kept buffers (host only)
  add_executable(qwen4exp_reading_claims_test tests/models/qwen4exp/serve/reading_claims_test.cpp)
  target_include_directories(qwen4exp_reading_claims_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_reading_claims_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_reading_claims_test COMMAND qwen4exp_reading_claims_test)
  # an image the expert cache cannot lend for is named by what it needs (#2886; host only)
  add_executable(qwen4exp_image_refusal_test tests/models/qwen4exp/serve/image_refusal_test.cpp)
  target_include_directories(qwen4exp_image_refusal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_image_refusal_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_image_refusal_test COMMAND qwen4exp_image_refusal_test)
  # two-rank TP=2 prompt cancellation barrier and abort/drain handling (#2765; host only)
  add_executable(qwen4exp_tp_prompt_coord_test tests/models/qwen4exp/serve/tp_prompt_coord_test.cpp)
  target_include_directories(qwen4exp_tp_prompt_coord_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_tp_prompt_coord_test PRIVATE warnings Threads::Threads)
  basalt_cpu_test(NAME qwen4exp_tp_prompt_coord_test COMMAND qwen4exp_tp_prompt_coord_test)
  # the elastic-KV regrow publishes only refills whose copies landed (#2822; host only)
  add_executable(qwen4exp_regrow_refill_test tests/models/qwen4exp/serve/regrow_refill_test.cpp)
  target_include_directories(qwen4exp_regrow_refill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_regrow_refill_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_regrow_refill_test COMMAND qwen4exp_regrow_refill_test)
  # the drafter's last-layer tap is the model's end, not a prompt split's stage end (#2082; host only)
  add_executable(qwen4exp_prefill_tap_slot_test tests/models/qwen4exp/prefill/prefill_tap_slot_test.cpp)
  target_include_directories(qwen4exp_prefill_tap_slot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_prefill_tap_slot_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_prefill_tap_slot_test COMMAND qwen4exp_prefill_tap_slot_test)
  # the elastic KV line's text: the one-card line, then a part per later card (host only)
  add_executable(qwen4exp_kv_line_test tests/models/qwen4exp/serve/kv_line_test.cpp)
  target_include_directories(qwen4exp_kv_line_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_kv_line_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_kv_line_test COMMAND qwen4exp_kv_line_test)
  # which --kv formats run with batch slots, and the refusal for the rest (host only)
  add_executable(qwen4exp_kv_batch_test tests/models/qwen4exp/cli/kv_batch_test.cpp)
  target_include_directories(qwen4exp_kv_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_kv_batch_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_kv_batch_test COMMAND qwen4exp_kv_batch_test)
  # auto-sized batch window row bounds (full-resident vs partial-resident cards, host only)
  add_executable(qwen4exp_window_rows_test tests/models/qwen4exp/load/window_rows_test.cpp)
  target_include_directories(qwen4exp_window_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_window_rows_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_window_rows_test COMMAND qwen4exp_window_rows_test)
  # layer-split post-cache VRAM budget, slot clamping, min borrowable cache and prompt OOM advice (host only)
  add_executable(qwen4exp_split_budget_test tests/models/qwen4exp/load/split_budget_test.cpp)
  target_include_directories(qwen4exp_split_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_split_budget_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_split_budget_test COMMAND qwen4exp_split_budget_test)
  # the geometry a pack's metadata states: the two shapes, the refusals and the knobs (host only)
  add_executable(qwen4exp_meta_test tests/models/qwen4exp/meta_test.cpp)
  target_include_directories(qwen4exp_meta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_meta_test PRIVATE artifact warnings)
  basalt_cpu_test(NAME qwen4exp_meta_test COMMAND qwen4exp_meta_test)
  # old-GPU Qwen4 extension ABI + host planner: missing-op/stage/format/KV refusals and memory split math (host only)
  add_executable(qwen4exp_oldgpu_plan_test tests/models/qwen4exp/oldgpu_plan_test.cpp
    src/models/qwen4exp/oldgpu_plan.cpp src/models/qwen4exp/backend_ext.cpp)
  target_include_directories(qwen4exp_oldgpu_plan_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/tests ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend)
  target_link_libraries(qwen4exp_oldgpu_plan_test PRIVATE basalt_backend_common warnings)
  if(BASALT_TEGEL_OLDGPU)
    target_link_libraries(qwen4exp_oldgpu_plan_test PRIVATE model_qwen4exp_oldgpu_ext)
  endif()
  list(APPEND BASALT_BACKEND_EXTRA_LINK_TARGETS qwen4exp_oldgpu_plan_test)
  basalt_cpu_test(NAME qwen4exp_oldgpu_plan_test COMMAND qwen4exp_oldgpu_plan_test)
  # the host's routing against its definition (host only)
  add_executable(qwen4exp_host_routing_test tests/models/qwen4exp/host_routing_test.cpp src/models/qwen4exp/host_routing.cpp)
  target_include_directories(qwen4exp_host_routing_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_host_routing_test PRIVATE model warnings)
  basalt_cpu_test(NAME qwen4exp_host_routing_test COMMAND qwen4exp_host_routing_test)
  # rows of the embedding and n-gram tables decoded whole against element by element (host only)
  add_executable(qwen4exp_host_rows_test tests/models/qwen4exp/host_rows_test.cpp src/models/qwen4exp/host_rows.cpp)
  target_include_directories(qwen4exp_host_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_host_rows_test PRIVATE basalt_backend_common warnings)
  basalt_cpu_test(NAME qwen4exp_host_rows_test COMMAND qwen4exp_host_rows_test)
  # which n-gram rows a prompt's chunks ask for, and when (host only)
  add_executable(qwen4exp_oldgpu_prompt_rows_test tests/models/qwen4exp/oldgpu_prompt_rows_test.cpp src/models/qwen4exp/oldgpu_prompt_rows.cpp)
  target_include_directories(qwen4exp_oldgpu_prompt_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${_gpu_include_directories})
  target_link_libraries(qwen4exp_oldgpu_prompt_rows_test PRIVATE model_qwen4exp_kernels kernels kernels_cpu core ${_gpu_runtime_target})
  basalt_embed_manifest(qwen4exp_oldgpu_prompt_rows_test)
  basalt_cpu_test(NAME qwen4exp_oldgpu_prompt_rows_test COMMAND qwen4exp_oldgpu_prompt_rows_test)
  # rows of the n-gram table with other data in their place (host only)
  add_executable(qwen4exp_oldgpu_table_check_test tests/models/qwen4exp/oldgpu_table_check_test.cpp)
  target_include_directories(qwen4exp_oldgpu_table_check_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME qwen4exp_oldgpu_table_check_test COMMAND qwen4exp_oldgpu_table_check_test)
  # when a prompt chunk's rows leave the last layer at the keys and values (host only)
  add_executable(qwen4exp_oldgpu_unread_rule_test tests/models/qwen4exp/oldgpu_unread_rule_test.cpp)
  target_include_directories(qwen4exp_oldgpu_unread_rule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_oldgpu_unread_rule_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_oldgpu_unread_rule_test COMMAND qwen4exp_oldgpu_unread_rule_test)
  # host scalar reference for every implemented Qwen4 extension op (CPU-only; links the arch registries only in
  # old-GPU profiles, where backend_ext.cpp registers the Phase 1 CUDA table)
  add_executable(qwen4exp_backend_ext_host_test tests/models/qwen4exp/backend_ext_host_test.cpp
    src/models/qwen4exp/backend_ext_host.cpp src/models/qwen4exp/backend_ext.cpp)
  target_include_directories(qwen4exp_backend_ext_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_backend_ext_host_test PRIVATE basalt_backend_common warnings)
  if(BASALT_TEGEL_OLDGPU)
    target_link_libraries(qwen4exp_backend_ext_host_test PRIVATE model_qwen4exp_oldgpu_ext)
    list(APPEND BASALT_BACKEND_EXTRA_LINK_TARGETS qwen4exp_backend_ext_host_test)
  endif()
  basalt_cpu_test(NAME qwen4exp_backend_ext_host_test COMMAND qwen4exp_backend_ext_host_test)
  # the Phase 1 CUDA kernels against the host scalar reference, on a visible card (exit 77 without one)
  if(BASALT_TEGEL_OLDGPU)
    add_executable(qwen4exp_backend_ext_gpu_test tests/models/qwen4exp/backend_ext_gpu_test.cpp tests/models/qwen4exp/reference_kernels.cu
      src/models/qwen4exp/backend_ext_host.cpp src/models/qwen4exp/backend_ext_qsa_host.cpp
      src/models/qwen4exp/backend_ext.cpp src/models/qwen4exp/host_routing.cpp)
    target_include_directories(qwen4exp_backend_ext_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(qwen4exp_backend_ext_gpu_test PRIVATE basalt_backend_common warnings model_qwen4exp_oldgpu_ext tegel_oldgpu model)
    set_target_properties(qwen4exp_backend_ext_gpu_test PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    list(APPEND BASALT_BACKEND_EXTRA_LINK_TARGETS qwen4exp_backend_ext_gpu_test)
    basalt_gpu_test(MUST_RUN NAME qwen4exp_backend_ext_gpu_test COMMAND qwen4exp_backend_ext_gpu_test)
    set_tests_properties(qwen4exp_backend_ext_gpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    # a prompt chunk's index appends side by side against the appends in order, bit for bit
    add_executable(qwen4exp_backend_ext_index_chunk_test tests/models/qwen4exp/backend_ext_index_chunk_test.cpp
      src/models/qwen4exp/backend_ext_host.cpp src/models/qwen4exp/backend_ext_qsa_host.cpp src/models/qwen4exp/backend_ext.cpp)
    target_include_directories(qwen4exp_backend_ext_index_chunk_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(qwen4exp_backend_ext_index_chunk_test PRIVATE basalt_backend_common warnings model_qwen4exp_oldgpu_ext tegel_oldgpu)
    set_target_properties(qwen4exp_backend_ext_index_chunk_test PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    list(APPEND BASALT_BACKEND_EXTRA_LINK_TARGETS qwen4exp_backend_ext_index_chunk_test)
    basalt_gpu_test(NAME qwen4exp_backend_ext_index_chunk_test COMMAND qwen4exp_backend_ext_index_chunk_test)
    set_tests_properties(qwen4exp_backend_ext_index_chunk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    add_executable(qwen4exp_oldgpu_expert_flights_test tests/models/qwen4exp/oldgpu_expert_flights_test.cpp)
    target_include_directories(qwen4exp_oldgpu_expert_flights_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(qwen4exp_oldgpu_expert_flights_test PRIVATE warnings ${_gpu_runtime_target})
    basalt_gpu_test(NAME qwen4exp_oldgpu_expert_flights_test COMMAND qwen4exp_oldgpu_expert_flights_test)
    set_tests_properties(qwen4exp_oldgpu_expert_flights_test PROPERTIES SKIP_RETURN_CODE 77)
    # attention over a history in RAM against the same over pools on the card
    add_executable(qwen4exp_oldgpu_history_test tests/models/qwen4exp/oldgpu_history_test.cpp src/models/qwen4exp/backend_ext.cpp)
    target_include_directories(qwen4exp_oldgpu_history_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(qwen4exp_oldgpu_history_test PRIVATE basalt_backend_common warnings model_qwen4exp_oldgpu_ext)
    list(APPEND BASALT_BACKEND_EXTRA_LINK_TARGETS qwen4exp_oldgpu_history_test)
    basalt_gpu_test(NAME qwen4exp_oldgpu_history_test COMMAND qwen4exp_oldgpu_history_test)
    set_tests_properties(qwen4exp_oldgpu_history_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    # a prompt's K/V appended alone against the append of the full attention and the host's
    add_executable(qwen4exp_oldgpu_append_test tests/models/qwen4exp/oldgpu_append_test.cpp src/models/qwen4exp/backend_ext.cpp
      src/models/qwen4exp/backend_ext_host.cpp src/models/qwen4exp/backend_ext_qsa_host.cpp)
    target_include_directories(qwen4exp_oldgpu_append_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(qwen4exp_oldgpu_append_test PRIVATE basalt_backend_common warnings model_qwen4exp_oldgpu_ext)
    list(APPEND BASALT_BACKEND_EXTRA_LINK_TARGETS qwen4exp_oldgpu_append_test)
    basalt_gpu_test(NAME qwen4exp_oldgpu_append_test COMMAND qwen4exp_oldgpu_append_test)
    set_tests_properties(qwen4exp_oldgpu_append_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # host scalar reference tests for the Phase 2 QSA extension ops (indexer append/pool, block top-k, paged
  # F16/INT8 attention, prompt/decode parity, refusals) - CPU-only, no arch libs or CUDA kernels needed
  add_executable(qwen4exp_backend_ext_qsa_host_test tests/models/qwen4exp/backend_ext_qsa_host_test.cpp
    src/models/qwen4exp/backend_ext_qsa_host.cpp)
  target_include_directories(qwen4exp_backend_ext_qsa_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_backend_ext_qsa_host_test PRIVATE basalt_backend_common warnings)
  basalt_cpu_test(NAME qwen4exp_backend_ext_qsa_host_test COMMAND qwen4exp_backend_ext_qsa_host_test)

  # which card holds each int8 projection (meta.dense_i8) and where in its block (host only)
  add_executable(qwen4exp_dense_i8_test tests/models/qwen4exp/dense_i8_test.cpp)
  target_include_directories(qwen4exp_dense_i8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dense_i8_test PRIVATE model_file artifact warnings)
  basalt_cpu_test(NAME qwen4exp_dense_i8_test COMMAND qwen4exp_dense_i8_test)
  # what the DFlash 2 loader accepts from a pack: tensor spans and the shapes it rounds (host only)
  add_executable(qwen4exp_dflash2_checks_test tests/models/qwen4exp/dflash2_checks_test.cpp)
  target_include_directories(qwen4exp_dflash2_checks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dflash2_checks_test PRIVATE model_file artifact warnings)
  basalt_cpu_test(NAME qwen4exp_dflash2_checks_test COMMAND qwen4exp_dflash2_checks_test)
  add_executable(qwen4exp_dflash2_proposal_test tests/models/qwen4exp/dflash2_proposal_test.cpp)
  target_include_directories(qwen4exp_dflash2_proposal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(qwen4exp_dflash2_proposal_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_dflash2_proposal_test COMMAND qwen4exp_dflash2_proposal_test)
  # a draft vocabulary given on its own (--draft-vocab): the lists accepted and refused, read once (host only)
  add_executable(qwen4exp_draft_list_test tests/models/qwen4exp/draft_list_test.cpp)
  target_include_directories(qwen4exp_draft_list_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_draft_list_test PRIVATE model_file artifact warnings)
  basalt_cpu_test(NAME qwen4exp_draft_list_test COMMAND qwen4exp_draft_list_test)
  # the host bytes a server locks after the expert cache is sized: the experts' RAM copy and the checkpoint pool (host only)
  add_executable(qwen4exp_late_sizes_test tests/models/qwen4exp/load/late_sizes_test.cpp)
  target_include_directories(qwen4exp_late_sizes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_late_sizes_test PRIVATE model_qwen4exp warnings)
  basalt_cpu_test(NAME qwen4exp_late_sizes_test COMMAND qwen4exp_late_sizes_test)
  add_executable(qwen4exp_pin_plan_test tests/models/qwen4exp/pin_plan_test.cpp)
  target_include_directories(qwen4exp_pin_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_pin_plan_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_pin_plan_test COMMAND qwen4exp_pin_plan_test)
  # what the draft layer's load() allocates from VRAM: the dense section plus the routed experts' blobs (host only)
  add_executable(mtp_plan_bytes_test tests/models/qwen4exp/mtp_plan_bytes_test.cpp)
  target_include_directories(mtp_plan_bytes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mtp_plan_bytes_test PRIVATE model_qwen4exp warnings)
  basalt_cpu_test(NAME mtp_plan_bytes_test COMMAND mtp_plan_bytes_test)
  # the draft pages a slot copy takes from a sequence that ran on past its end (host only)
  add_executable(mtp_store_span_test tests/models/qwen4exp/mtp_store_span_test.cpp)
  target_include_directories(mtp_store_span_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mtp_store_span_test PRIVATE model_qwen4exp warnings)
  basalt_cpu_test(NAME mtp_store_span_test COMMAND mtp_store_span_test)
  # the dmtp section's kernels: the tap layouts, the positions and the selector's mix (a GPU check)
  add_executable(qwen4exp_dmtp_ops_test tests/models/qwen4exp/dmtp_ops_test.cpp src/models/qwen4exp/kernels/dmtp_ops.cu)
  target_include_directories(qwen4exp_dmtp_ops_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_dmtp_ops_test PRIVATE ${_gpu_runtime_target})
  basalt_gpu_test(NAME qwen4exp_dmtp_ops_test COMMAND qwen4exp_dmtp_ops_test)
  add_executable(qwen4exp_dmtp_forward_test tests/models/qwen4exp/dmtp_forward_test.cpp src/models/qwen4exp/decode/dmtp.cpp src/models/qwen4exp/decode/dmtp_load.cpp
    src/models/qwen4exp/decode/native_head.cpp)
  target_include_directories(qwen4exp_dmtp_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_dmtp_forward_test PRIVATE model_qwen4exp_kernels window_gemm core model ${_gpu_runtime_target})
# per-phase sampling (thinking temperature until the closing token), host only
  add_executable(qwen4exp_phase_sampler_test tests/models/qwen4exp/phase_sampler_test.cpp)
  target_include_directories(qwen4exp_phase_sampler_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_phase_sampler_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen4exp_phase_sampler_test COMMAND qwen4exp_phase_sampler_test)
# the vocabulary head split rows from the cards rates and the peer link rate (host only)
  add_executable(head_split_plan_test tests/models/qwen4exp/head_split_plan_test.cpp)
  target_include_directories(head_split_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(head_split_plan_test PRIVATE warnings)
  basalt_cpu_test(NAME head_split_plan_test COMMAND head_split_plan_test)

endif()
endif()

if(BASALT_MODEL_HY4FLASH)
add_library(hy4flash_kernels STATIC src/models/hy4flash/kernels/mla.cu src/models/hy4flash/kernels/ops.cu
  src/models/hy4flash/kernels/indexer.cu)
target_include_directories(hy4flash_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hy4flash_kernels PUBLIC prefill_q8 ${_gpu_runtime_target})
add_library(model_hy4flash STATIC src/models/hy4flash/adapter.cpp src/models/hy4flash/pretok_hy4.cpp src/models/hy4flash/pack.cpp
  src/models/hy4flash/model.cpp src/models/hy4flash/memory_plan.cpp src/models/hy4flash/session.cpp src/models/hy4flash/session_attention.cpp src/models/hy4flash/session_batch.cpp src/models/hy4flash/session_bufs.cpp
  src/models/hy4flash/session_decode.cpp src/models/hy4flash/session_engram.cpp src/models/hy4flash/session_moe.cpp src/models/hy4flash/session_moe_prompt.cpp src/models/hy4flash/session_ops.cpp
  src/models/hy4flash/session_prompt.cpp src/models/hy4flash/session_ring.cpp src/models/hy4flash/session_run.cpp src/models/hy4flash/session_state.cpp
  src/models/hy4flash/vision.cpp src/models/hy4flash/vision_encoder.cpp)
target_include_directories(model_hy4flash PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_hy4flash PUBLIC model tokenizer hy4flash_kernels expert_tier tiers window_gemm mmq prefill_fp4 prefill_q8 peer_share session_core kernels core vision_cuda ${_gpu_runtime_target})
# the DFly2 drafter (src/models/hy4flash/dfly*)
add_library(hy4flash_dfly_kernels STATIC src/models/hy4flash/dfly_kernels.cu)
target_include_directories(hy4flash_dfly_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hy4flash_dfly_kernels PUBLIC ${_gpu_runtime_target})
target_sources(model_hy4flash PRIVATE src/models/hy4flash/dfly.cpp src/models/hy4flash/dfly_meta.cpp)
target_link_libraries(model_hy4flash PUBLIC hy4flash_dfly_kernels)
if(BASALT_TEGEL_OLDGPU)   # Tegel's runtime for cards without FP8 tensor cores (sm_61, sm_75, sm_86): src/models/hy4flash/oldgpu
  # a library of its own, for every card of the profile: hy4flash_kernels holds Basalt's kernels, which a profile compiles for its Ampere cards alone
  add_library(hy4flash_oldgpu STATIC src/models/hy4flash/oldgpu/kernels.cu src/models/hy4flash/oldgpu/kernels_host.cpp)
  target_include_directories(hy4flash_oldgpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(hy4flash_oldgpu PUBLIC tegel_oldgpu ${_gpu_runtime_target})
  set_target_properties(hy4flash_oldgpu PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_sources(model_hy4flash PRIVATE src/models/hy4flash/oldgpu/model.cpp src/models/hy4flash/oldgpu/stage.cpp)
  target_link_libraries(model_hy4flash PUBLIC hy4flash_oldgpu tegel_oldgpu engine_session basalt_backend_common)
  if(BUILD_TESTING)
    add_executable(hy4flash_oldgpu_parity src/models/hy4flash/oldgpu/kernels_parity.cpp)
    target_include_directories(hy4flash_oldgpu_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/tests/oldgpu)
    target_link_libraries(hy4flash_oldgpu_parity PRIVATE hy4flash_oldgpu basalt_backend_common ${_gpu_runtime_target})
    basalt_gpu_test(MUST_RUN NAME hy4flash_oldgpu_parity COMMAND hy4flash_oldgpu_parity)
    set_tests_properties(hy4flash_oldgpu_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
if(BUILD_TESTING)
  add_executable(hy4flash_dfly_test src/models/hy4flash/dfly_test.cpp src/models/hy4flash/dfly_meta.cpp)
  target_include_directories(hy4flash_dfly_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(hy4flash_dfly_test PRIVATE core)
  basalt_cpu_test(NAME hy4flash_dfly_test COMMAND hy4flash_dfly_test)
  add_executable(hy4flash_dfly_parity src/models/hy4flash/dfly_parity.cpp)
  target_include_directories(hy4flash_dfly_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(hy4flash_dfly_parity PRIVATE model_hy4flash hy4flash_dfly_kernels hy4flash_kernels kernels core ${_gpu_runtime_target})
  basalt_gpu_test(NAME hy4flash_dfly_parity COMMAND hy4flash_dfly_parity)
  add_executable(hy4flash_dfly_real src/models/hy4flash/dfly_real.cpp)
  target_include_directories(hy4flash_dfly_real PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(hy4flash_dfly_real PRIVATE model_hy4flash hy4flash_dfly_kernels hy4flash_kernels kernels core ${_gpu_runtime_target})
endif()
if(BUILD_TESTING)
  add_executable(hy4flash_kernels_parity src/models/hy4flash/kernels/kernels_parity.cpp
                 src/models/hy4flash/kernels/kernels_parity_mla.cpp
                 src/models/hy4flash/kernels/kernels_parity_indexer.cpp
                 src/models/hy4flash/kernels/kernels_parity_experts.cpp)
  target_include_directories(hy4flash_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(hy4flash_kernels_parity PRIVATE hy4flash_kernels window_gemm mmq prefill_fp4 prefill_q8 kernels ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME hy4flash_kernels_parity COMMAND hy4flash_kernels_parity)
  add_executable(hy4flash_context_policy_test src/models/hy4flash/context_policy_test.cpp)
  target_include_directories(hy4flash_context_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME hy4flash_context_policy_test COMMAND hy4flash_context_policy_test)
  add_executable(hy4flash_vision_test src/models/hy4flash/vision_test.cpp src/models/hy4flash/vision.cpp)
  target_include_directories(hy4flash_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(hy4flash_vision_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME hy4flash_vision_test COMMAND hy4flash_vision_test ${CMAKE_CURRENT_SOURCE_DIR}/assets/basalt-lockup-light.png)
  add_executable(hy4flash_pretok_test src/models/hy4flash/pretok_test.cpp src/models/hy4flash/pretok_hy4.cpp)
  target_include_directories(hy4flash_pretok_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(hy4flash_pretok_test PRIVATE tokenizer)
  basalt_cpu_test(NAME hy4flash_pretok_test COMMAND hy4flash_pretok_test)
endif()
endif()

if(BASALT_MODEL_GEMMA4)
add_library(gemma4_kernels STATIC src/models/gemma4/kernels/attn.cu src/models/gemma4/kernels/attn_mma.cu
  src/models/gemma4/kernels/glue.cu)
target_include_directories(gemma4_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gemma4_kernels PUBLIC ${_gpu_runtime_target})
add_library(model_gemma4 STATIC src/models/gemma4/adapter.cpp src/models/gemma4/pack.cpp src/models/gemma4/model.cpp
  src/models/gemma4/prompt.cpp src/models/gemma4/session.cpp src/models/gemma4/session_decode.cpp src/models/gemma4/session_forward.cpp
  src/models/gemma4/session_prompt.cpp src/models/gemma4/session_state.cpp src/models/gemma4/vision.cpp src/models/gemma4/vision_encoder.cpp
  src/models/gemma4/experts.cpp)
target_include_directories(model_gemma4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_gemma4 PUBLIC model engine_session gemma4_kernels expert_tier tiers session_core kernels kernels_cpu window_gemm prefill_fp8 prefill_fp4 prefill_mxfp8 core
  vision_cuda ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(gemma4_kernels_parity src/models/gemma4/kernels/kernels_parity.cpp
                 src/models/gemma4/kernels/kernels_parity_experts.cpp)
  target_include_directories(gemma4_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(gemma4_kernels_parity PRIVATE gemma4_kernels kernels prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME gemma4_kernels_parity COMMAND gemma4_kernels_parity)
  add_executable(gemma4_vision_test src/models/gemma4/vision_test.cpp src/models/gemma4/vision.cpp)
  target_include_directories(gemma4_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(gemma4_vision_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME gemma4_vision_test COMMAND gemma4_vision_test)
  # the encoder on the real projector: plans, times and the rows for an outside reference (not a ctest: needs the pack)
  add_executable(gemma4_vision_parity src/models/gemma4/vision_parity.cpp src/models/gemma4/vision.cpp)
  target_include_directories(gemma4_vision_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(gemma4_vision_parity PRIVATE vision_cuda)
endif()
if(BASALT_TEGEL_OLDGPU)   # the model on cards without FP8 tensor cores: Basalt's runtime above is left out (cmake/oldgpu_kept.cmake)
  include(src/models/gemma4/oldgpu/gemma4_oldgpu.cmake)
endif()
endif()

if(BASALT_TEGEL_OLDGPU)
  include(src/oldgpu/row_product.cmake)
  include(src/oldgpu/oldgpu.cmake)
endif()

if(BASALT_MODEL_ERNIE55)
  include(src/models/ernie55/ernie55.cmake)
endif()

if(BASALT_MODEL_MISTRAL5)
  include(src/models/mistral5/mistral5.cmake)
endif()

if(BASALT_MODEL_MUSEGLIMMER)
  include(src/models/museglimmer/museglimmer.cmake)
endif()
if(BASALT_TEGEL_OLDGPU AND BUILD_TESTING AND TARGET gemma4_oldgpu AND TARGET museglimmer_oldgpu)   # the attention kernels alone, with both models' shapes
  add_executable(oldgpu_attention_bench EXCLUDE_FROM_ALL tests/oldgpu/attention_bench.cpp)
  target_link_libraries(oldgpu_attention_bench PRIVATE gemma4_oldgpu museglimmer_oldgpu tegel_oldgpu)
endif()

if(BASALT_MODEL_INKLING2)
add_library(inkling2_kernels STATIC src/models/inkling2/kernels/ops.cu src/models/inkling2/kernels/attn.cu
  src/models/inkling2/kernels/glue.cu src/models/inkling2/kernels/dspark.cu src/models/inkling2/kernels/dflash2.cu
  src/models/inkling2/kernels/attn_prompt.cu src/models/inkling2/kernels/prompt_ops.cu)
target_include_directories(inkling2_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# the routed experts on tensor cores (the E2M1 codes convert with sm_120a instructions)
add_library(inkling2_experts STATIC src/models/inkling2/kernels/experts.cu)
set_target_properties(inkling2_experts PROPERTIES CUDA_ARCHITECTURES "${BASALT_CUDA_ARCH_A}")
target_include_directories(inkling2_experts PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(inkling2_experts PUBLIC ${_gpu_runtime_target})
target_link_libraries(inkling2_kernels PUBLIC inkling2_experts ${_gpu_runtime_target})
add_library(model_inkling2 STATIC src/models/inkling2/adapter.cpp src/models/inkling2/pretok_inkling2.cpp
  src/models/inkling2/pack.cpp src/models/inkling2/model.cpp src/models/inkling2/model_experts.cpp src/models/inkling2/memory_plan.cpp src/models/inkling2/model_loans.cpp src/models/inkling2/session.cpp src/models/inkling2/session_decode.cpp src/models/inkling2/session_forward.cpp src/models/inkling2/session_prompt.cpp src/models/inkling2/session_state.cpp src/models/inkling2/walk.cpp
  src/models/inkling2/prompt.cpp src/models/inkling2/prompt_layer.cpp src/models/inkling2/vision.cpp src/models/inkling2/vision_encoder.cpp
  src/models/inkling2/dspark.cpp src/models/inkling2/dspark_batch.cpp src/models/inkling2/dspark_hook.cpp src/models/inkling2/dflash2.cpp src/models/inkling2/dflash2_hook.cpp src/models/inkling2/spill.cpp
  src/models/inkling2/cpu_experts.cpp)
target_include_directories(model_inkling2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_inkling2 PUBLIC model tokenizer spec engine_session inkling2_kernels tiers session_core kernels kernels_cpu window_gemm mmq prefill_fp4 prefill_mxfp8 prefill_q8 core vision_cuda ${_gpu_runtime_target})
if(BASALT_TEGEL_OLDGPU)   # the model on cards without FP8 tensor cores
  add_library(inkling2_oldgpu STATIC src/models/inkling2/oldgpu/kernels.cu src/models/inkling2/oldgpu/attend.cu)
  target_include_directories(inkling2_oldgpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(inkling2_oldgpu PUBLIC ${_gpu_runtime_target})
  set_target_properties(inkling2_oldgpu PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_sources(model_inkling2 PRIVATE src/models/inkling2/oldgpu/model.cpp src/models/inkling2/oldgpu/stage.cpp
    src/models/inkling2/oldgpu/zha_refs.cpp)
  target_link_libraries(model_inkling2 PUBLIC inkling2_oldgpu tegel_oldgpu)
  if(BUILD_TESTING)
    add_executable(inkling2_oldgpu_parity src/models/inkling2/oldgpu/kernels_parity.cpp)
    target_link_libraries(inkling2_oldgpu_parity PRIVATE inkling2_oldgpu tegel_oldgpu)
    basalt_gpu_test(MUST_RUN NAME inkling2_oldgpu_parity COMMAND inkling2_oldgpu_parity)
    set_tests_properties(inkling2_oldgpu_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
if(BUILD_TESTING)
  add_executable(inkling2_kernels_parity src/models/inkling2/kernels/kernels_parity.cpp
                 src/models/inkling2/kernels/kernels_parity_batch.cpp
                 src/models/inkling2/kernels/kernels_parity_cpu_abort.cpp
                 src/models/inkling2/kernels/kernels_parity_cpu_ring.cpp
                 src/models/inkling2/kernels/kernels_parity_decode.cpp)
  target_include_directories(inkling2_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_kernels_parity PRIVATE inkling2_kernels kernels ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_kernels_parity COMMAND inkling2_kernels_parity)
  # the tensor-core routed experts and their finish (CPU reference, the replaced kernels, bits alone and batched); --bench
  add_executable(inkling2_experts_parity src/models/inkling2/kernels/experts_parity.cpp)
  target_include_directories(inkling2_experts_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_experts_parity PRIVATE inkling2_kernels kernels ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_experts_parity COMMAND inkling2_experts_parity)
  add_executable(inkling2_kv_int8_parity src/models/inkling2/kernels/kv_int8_parity.cu
                 src/models/inkling2/kernels/kv_int8_parity_bench.cu)
  target_include_directories(inkling2_kv_int8_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(inkling2_kv_int8_parity PRIVATE inkling2_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_kv_int8_parity COMMAND inkling2_kv_int8_parity)
  add_executable(inkling2_kv_nvfp4_parity src/models/inkling2/kernels/kv_nvfp4_parity.cu)
  target_include_directories(inkling2_kv_nvfp4_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(inkling2_kv_nvfp4_parity PRIVATE inkling2_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_kv_nvfp4_parity COMMAND inkling2_kv_nvfp4_parity)
  add_executable(inkling2_dspark_parity src/models/inkling2/kernels/dspark_parity.cpp
                 src/models/inkling2/kernels/dspark_parity_head.cpp)
  target_include_directories(inkling2_dspark_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_dspark_parity PRIVATE inkling2_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_dspark_parity COMMAND inkling2_dspark_parity)
  add_executable(inkling2_dflash2_parity src/models/inkling2/kernels/dflash2_parity.cpp
                 src/models/inkling2/kernels/dflash2_parity_top16.cpp)
  target_include_directories(inkling2_dflash2_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_dflash2_parity PRIVATE inkling2_kernels kernels window_gemm prefill_fp4 ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_dflash2_parity COMMAND inkling2_dflash2_parity)
  add_executable(inkling2_prompt_parity src/models/inkling2/kernels/prompt_parity.cpp
                 src/models/inkling2/kernels/prompt_parity_attention.cpp
                 src/models/inkling2/kernels/prompt_parity_experts.cpp)
  target_include_directories(inkling2_prompt_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(inkling2_prompt_parity PRIVATE inkling2_kernels kernels mmq prefill_q8 window_gemm prefill_fp4 ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_prompt_parity COMMAND inkling2_prompt_parity)
  add_executable(inkling2_pretok_test src/models/inkling2/pretok_test.cpp src/models/inkling2/pretok_inkling2.cpp)
  target_include_directories(inkling2_pretok_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(inkling2_pretok_test PRIVATE tokenizer)
  basalt_cpu_test(NAME inkling2_pretok_test COMMAND inkling2_pretok_test)
  # the 337 entries only ignore_merges reaches, against the official tokenizer (skipped without the pack)
  add_executable(inkling2_tokenizer_test src/models/inkling2/tokenizer_test.cpp src/models/inkling2/pretok_inkling2.cpp)
  target_include_directories(inkling2_tokenizer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(inkling2_tokenizer_test PRIVATE tokenizer core)
  basalt_cpu_test(NAME inkling2_tokenizer_test COMMAND inkling2_tokenizer_test
                  ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/inkling2/ignore_merges.tsv
                  ${CMAKE_CURRENT_SOURCE_DIR}/models/Inkling-2-Mini-NVFP4-DQ8.basalt)
  set_tests_properties(inkling2_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(inkling2_walk_test src/models/inkling2/walk_test.cpp src/models/inkling2/walk.cpp src/models/inkling2/pack.cpp)
  target_include_directories(inkling2_walk_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(inkling2_walk_test PRIVATE core)
  basalt_cpu_test(NAME inkling2_walk_test COMMAND inkling2_walk_test)
  add_executable(inkling2_spill_test src/models/inkling2/spill_test.cpp src/models/inkling2/spill.cpp)
  target_include_directories(inkling2_spill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME inkling2_spill_test COMMAND inkling2_spill_test)
  add_executable(inkling2_peer_prefill_arena_test src/models/inkling2/peer_prefill_arena_test.cpp)
  target_include_directories(inkling2_peer_prefill_arena_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME inkling2_peer_prefill_arena_test COMMAND inkling2_peer_prefill_arena_test)
  add_executable(inkling2_loan_layout_test src/models/inkling2/loan_layout_test.cpp)
  target_include_directories(inkling2_loan_layout_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_loan_layout_test COMMAND inkling2_loan_layout_test)
  add_executable(inkling2_copy_heat_test src/models/inkling2/copy_heat_test.cpp)
  target_include_directories(inkling2_copy_heat_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME inkling2_copy_heat_test COMMAND inkling2_copy_heat_test)
  add_executable(inkling2_wide_chunk_test src/models/inkling2/wide_chunk_test.cpp)
  target_include_directories(inkling2_wide_chunk_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_wide_chunk_test COMMAND inkling2_wide_chunk_test)
  add_executable(inkling2_fill_drain_test src/models/inkling2/fill_drain_test.cpp)
  target_include_directories(inkling2_fill_drain_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_fill_drain_test COMMAND inkling2_fill_drain_test)
  add_executable(inkling2_window_plan_test src/models/inkling2/kernels/window_plan_test.cpp)
  target_include_directories(inkling2_window_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_window_plan_test COMMAND inkling2_window_plan_test)
  add_executable(inkling2_slices_test src/models/inkling2/kernels/slices_test.cpp)
  target_include_directories(inkling2_slices_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME inkling2_slices_test COMMAND inkling2_slices_test)
  add_executable(inkling2_expert_map_test src/models/inkling2/expert_map_test.cpp)
  target_include_directories(inkling2_expert_map_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME inkling2_expert_map_test COMMAND inkling2_expert_map_test)
  add_executable(inkling2_vision_test src/models/inkling2/vision_test.cpp src/models/inkling2/vision.cpp)
  target_include_directories(inkling2_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(inkling2_vision_test PRIVATE vision_core warnings)
  basalt_cpu_test(NAME inkling2_vision_test COMMAND inkling2_vision_test ${CMAKE_CURRENT_SOURCE_DIR}/assets/basalt-lockup-light.png
                  ${CMAKE_CURRENT_SOURCE_DIR}/docs/assets/basalt-format.png)
  # the image encoder on the real projector: CUDA against CPU per stage, the encode time, rows for an outside reference
  add_executable(inkling2_vision_parity src/models/inkling2/vision_parity.cpp src/models/inkling2/vision.cpp)
  target_include_directories(inkling2_vision_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(inkling2_vision_parity PRIVATE vision_cuda)
  if(BASALT_TEGEL_OLDGPU)
    # a card whose experts lend less than the largest picture asks for: the limit, the scaled picture, card against CPU
    # (the release's projector file as the argument)
    add_executable(inkling2_pictures_limit_test src/models/inkling2/oldgpu/pictures_limit_test.cpp src/models/inkling2/vision.cpp)
    target_include_directories(inkling2_pictures_limit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(inkling2_pictures_limit_test PRIVATE tegel_oldgpu warnings)
    # what a start with --kv zha says of int8 (host only)
    add_executable(inkling2_zha_notice_test src/models/inkling2/oldgpu/zha_notice_test.cpp)
    target_include_directories(inkling2_zha_notice_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(inkling2_zha_notice_test PRIVATE warnings)
    basalt_cpu_test(NAME inkling2_zha_notice_test COMMAND inkling2_zha_notice_test)
  endif()
  # parked conversation round-trip: save_cells / restore_cells + running_state / running_restored + drafter window
  # (Inkling 2 pack: argument or BASALT_INKLING2_PACK; skipped without one)
  add_executable(inkling2_checkpoint_round_trip tests/models/inkling2/checkpoint_round_trip.cpp)
  target_link_libraries(inkling2_checkpoint_round_trip PRIVATE model_inkling2 ${_gpu_runtime_target})
  basalt_gpu_test(NAME inkling2_checkpoint_round_trip COMMAND inkling2_checkpoint_round_trip)
  set_tests_properties(inkling2_checkpoint_round_trip PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
endif()

if(BASALT_MODEL_DEEPSEEK41)
add_library(model_deepseek41 STATIC src/models/deepseek41/adapter.cpp src/models/deepseek41/tokenizer/pretok_joyai.cpp src/models/deepseek41/pack.cpp
  src/models/deepseek41/model.cpp src/models/deepseek41/memory_plan.cpp src/models/deepseek41/session.cpp src/models/deepseek41/session_batch.cpp src/models/deepseek41/session_decode.cpp src/models/deepseek41/session_prompt.cpp
  src/models/deepseek41/session_state.cpp src/models/deepseek41/session_step.cpp src/models/deepseek41/layer_ops.cpp
  src/models/deepseek41/ops_kernels.cpp src/models/deepseek41/ops_kernels_attn.cpp src/models/deepseek41/ops_kernels_routed.cpp src/models/deepseek41/prompt_host.cpp src/models/deepseek41/ops.cu
  src/models/deepseek41/prefill.cpp src/models/deepseek41/prefill_ffn.cpp src/models/deepseek41/prefill_ffn_ahead.cpp src/models/deepseek41/prefill_ffn_stq.cpp src/models/deepseek41/stq_peer_prefill.cpp src/models/deepseek41/prefill_ffn.cu src/models/deepseek41/attn_batch.cpp src/models/deepseek41/attn_dense.cu
  src/models/deepseek41/dspark.cpp src/models/deepseek41/dspark_load.cpp src/models/deepseek41/dspark_run.cpp src/models/deepseek41/dspark_kernels.cu)
target_include_directories(model_deepseek41 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_deepseek41 PUBLIC model tokenizer serve_shared deepseek41_kernels deepseek41_attn deepseek41_vision expert_tier tiers mmq peer_share session_core kernels core ${_gpu_runtime_target})
endif()

if(BASALT_MODEL_QWEN35 OR BASALT_MODEL_QWEN35MOE)
# The shared dense stack (hybrid GDN / gated attention layers, dense FFN) and the model built on it; qwen35 is its
# only model, so the stack is built with it
add_library(dense STATIC src/dense/model.cpp src/dense/model_planes.cpp src/dense/forward.cpp
  src/dense/forward_batch.cpp src/dense/forward_chunk.cpp src/dense/forward_draft.cpp src/dense/session.cpp
  src/dense/session_decode.cpp src/dense/session_draft.cpp src/dense/session_prompt.cpp src/dense/session_state.cpp
  src/dense/stage.cpp src/dense/stage_chain.cpp src/dense/stage_prompt_split.cpp)
target_include_directories(dense PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
target_link_libraries(dense PUBLIC model session_core kernels window_gemm mmq prefill_fp4 prefill_fp8 core warnings ${_gpu_runtime_target})
# TEGEL-BEGIN: T5 dense stage-op adapter links backend common + per-arch backend libs (resolve_weight/prepare/registries)
tegel_link_backends(dense)
# TEGEL-END
add_library(model_qwen35 STATIC src/models/qwen35/adapter.cpp src/models/qwen35/loaded.cpp src/models/qwen35/memory_plan.cpp
  # TEGEL-BEGIN: qwen35 dense extension v1 (registration + host reference + portable CUDA kernels) (T5)
  src/models/qwen35/backend_ext.cpp src/models/qwen35/backend_ext_kernels.cu
  # TEGEL-END
)
target_include_directories(model_qwen35 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_qwen35 PUBLIC model tokenizer dense core ${_gpu_runtime_target})
# TEGEL-BEGIN: the qwen35 dense extension kernels are the T5 runtime path for qwen35 and must carry cubins for
# every old-GPU profile arch (sm_60..86), not the upstream sm80/86 subset used by other model CUDA targets.
set_target_properties(model_qwen35 PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE)
if(BASALT_TEGEL_OLDGPU AND DEFINED CMAKE_CUDA_ARCHITECTURES)
  set_target_properties(model_qwen35 PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()
if(BASALT_TEGEL_OLDGPU)
  target_sources(model_qwen35 PRIVATE src/models/qwen35/oldgpu/model.cpp src/models/qwen35/oldgpu/model_experts.cpp
    src/models/qwen35/oldgpu/stage.cpp src/models/qwen35/oldgpu/stage_experts.cpp)
  target_link_libraries(model_qwen35 PUBLIC tegel_oldgpu)
endif()
# TEGEL-END
if(BUILD_TESTING)
  # TEGEL-BEGIN: host-only dense backend plan/extension/dispatch-fallback tests (T5); old-GPU profiles only
  # because the test links the profile's arch backend libraries and exercises their extension registries.
  if(BASALT_TEGEL_OLDGPU)
  add_executable(dense_backend_plan_test tests/dense/backend_plan_test.cpp tests/dense/qwen35_host_parity_test.cpp
    src/models/qwen35/backend_ext.cpp src/models/qwen35/backend_ext_kernels.cu)
  target_include_directories(dense_backend_plan_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend)
  target_link_libraries(dense_backend_plan_test PRIVATE warnings ${_gpu_runtime_target})
  # TEGEL-BEGIN: this test compiles backend_ext_kernels.cu; keep the full profile arch list for it too.
  set_target_properties(dense_backend_plan_test PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE)
  if(BASALT_TEGEL_OLDGPU AND DEFINED CMAKE_CUDA_ARCHITECTURES)
    set_target_properties(dense_backend_plan_test PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  # TEGEL-END
  list(APPEND BASALT_BACKEND_EXTRA_LINK_TARGETS dense_backend_plan_test)
  basalt_cpu_test(NAME dense_backend_plan_test COMMAND dense_backend_plan_test)
  add_executable(dense_session_rows_test tests/dense/session_rows_test.cpp)
  target_include_directories(dense_session_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(dense_session_rows_test PRIVATE dense ${_gpu_runtime_target})
  basalt_cpu_test(NAME dense_session_rows_test COMMAND dense_session_rows_test)
  endif()  # BASALT_TEGEL_OLDGPU
  # TEGEL-END
  # the session's running state through the shared checkpoint transfer and back (a 27B pack: argument or
  # BASALT_QWEN35_PACK; skipped without one)
  add_executable(qwen35_checkpoint_round_trip tests/models/qwen35/checkpoint_round_trip.cpp)
  target_link_libraries(qwen35_checkpoint_round_trip PRIVATE model_qwen35 ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME qwen35_checkpoint_round_trip COMMAND qwen35_checkpoint_round_trip)
  set_tests_properties(qwen35_checkpoint_round_trip PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a second card's prompt split leaves the session as a read on one card does (27B pack and two GPUs; skipped without)
  add_executable(qwen35_prompt_split_test tests/models/qwen35/prompt_split_test.cpp)
  target_link_libraries(qwen35_prompt_split_test PRIVATE model_qwen35 ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME qwen35_prompt_split_test COMMAND qwen35_prompt_split_test)
  set_tests_properties(qwen35_prompt_split_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
  # the layer split across two cards gives the main card's output to the bit (27B pack and two GPUs; skipped without)
  add_executable(qwen35_split_test tests/models/qwen35/split_test.cpp)
  target_link_libraries(qwen35_split_test PRIVATE model_qwen35 ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME qwen35_split_test COMMAND qwen35_split_test)
  set_tests_properties(qwen35_split_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 2400)
  # the matrix types and shapes the 27B reads, and the re-convert refusal for a pack older than NVFP4_PLANES (host only)
  if(BASALT_TEGEL_OLDGPU)
    # the old cards' runtime of the routed-expert variant on tiny synthetic packs (tools/convert/make_tiny_qwen35moe_packs.py)
    add_executable(qwen35_oldgpu_moe_test tests/models/qwen35/oldgpu_moe_test.cpp)
    target_link_libraries(qwen35_oldgpu_moe_test PRIVATE model_qwen35 ${_gpu_runtime_target})
    # Its packs (three, 134 MB with their GGUFs) are made in the build folder by the script, which needs numpy; without Python
    # or numpy the test has no folder and skips, and the configure log says so.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    set(_tiny_moe_dir "")
    if(Python3_Interpreter_FOUND)
      execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy" RESULT_VARIABLE _no_numpy OUTPUT_QUIET ERROR_QUIET)
      if(NOT _no_numpy)
        set(_tiny_moe_dir ${CMAKE_CURRENT_BINARY_DIR}/tiny_qwen35moe)
        file(GLOB _tiny_moe_deps CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/convert/*.py ${CMAKE_CURRENT_SOURCE_DIR}/tools/convert/arch/*.py)
        add_custom_command(OUTPUT ${_tiny_moe_dir}/moe.basalt ${_tiny_moe_dir}/same.basalt ${_tiny_moe_dir}/dense.basalt
                           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/convert/make_tiny_qwen35moe_packs.py ${_tiny_moe_dir}
                           DEPENDS ${_tiny_moe_deps}
                           COMMENT "The tiny qwen35moe packs of qwen35_oldgpu_moe_test" VERBATIM)
        add_custom_target(qwen35_tiny_moe_packs DEPENDS ${_tiny_moe_dir}/moe.basalt)
        add_dependencies(qwen35_oldgpu_moe_test qwen35_tiny_moe_packs)
      endif()
    endif()
    if(NOT _tiny_moe_dir)
      message(STATUS "qwen35_oldgpu_moe_test: no Python with numpy, so no packs: the test skips unless BASALT_TINY_QWEN35MOE names a folder of them")
    endif()
    basalt_gpu_test(NAME qwen35_oldgpu_moe_test COMMAND qwen35_oldgpu_moe_test ${_tiny_moe_dir})
    set_tests_properties(qwen35_oldgpu_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
  endif()
  add_executable(qwen35_linear_types_test tests/models/qwen35/linear_types_test.cpp)
  target_include_directories(qwen35_linear_types_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen35_linear_types_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen35_linear_types_test COMMAND qwen35_linear_types_test)
  # a qwen35moe pack's routed experts: the per-pair INT8 kernels against the grouped FP4 products and a host reference (a pack:
  # argument; skipped without)
  add_executable(qwen35_moe_parity_test tests/models/qwen35/moe_parity_test.cpp)
  target_link_libraries(qwen35_moe_parity_test PRIVATE dense ${_gpu_runtime_target})
  basalt_gpu_test(MUST_RUN NAME qwen35_moe_parity_test COMMAND qwen35_moe_parity_test)
  set_tests_properties(qwen35_moe_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # where the 27B's layers go on two cards: the cut by the shares over its bytes, and the refusals (host only)
  add_executable(qwen35_split_plan_test tests/models/qwen35/split_plan_test.cpp src/model/multi_gpu.cpp)
  target_include_directories(qwen35_split_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen35_split_plan_test PRIVATE warnings)
  basalt_cpu_test(NAME qwen35_split_plan_test COMMAND qwen35_split_plan_test)
endif()
endif()

if(BASALT_MODEL_GLM5NEXT)
# GLM-5.3-Flash (glm5next): the model directory, ported bottom-up. The registry answers the architecture: the adapter
# validates and describes the file and loads it into a GlmModel; the experts are resident, so the model runs on one card.
add_library(model_glm5next STATIC src/models/glm5next/adapter.cpp src/models/glm5next/pack.cpp
                                  src/models/glm5next/model.cpp src/models/glm5next/cache.cpp
                                  src/models/glm5next/cache_buf.cpp
                                  src/models/glm5next/session.cpp
                                  src/models/glm5next/prompt_moe.cpp
                                  src/models/glm5next/forward.cpp
                                  src/models/glm5next/forward_attn.cpp
                                  src/models/glm5next/forward_mlp.cpp
                                  src/models/glm5next/forward_proj.cpp
                                  src/models/glm5next/kernels/kda.cu
                                  src/models/glm5next/kernels/kda_front.cu src/models/glm5next/kernels/kda_norm.cu
                                  src/models/glm5next/kernels/kpool.cu src/models/glm5next/kernels/idx_score.cu
                                  src/models/glm5next/kernels/idx_select.cu src/models/glm5next/kernels/mla_sparse.cu
                                  src/models/glm5next/kernels/cell_expand.cu
                                  src/models/glm5next/kernels/head_transpose.cu
                                  src/models/glm5next/kernels/expert_sum.cu)
target_include_directories(model_glm5next PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_glm5next PUBLIC model tokenizer core kernels expert_tier ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  # the recurrent KDA step against a CPU oracle at the model's head geometry (GPU)
  add_executable(kda_parity tests/models/glm5next/kernels/kda_parity.cpp)
  target_include_directories(kda_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(kda_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME kda_parity COMMAND kda_parity)
  # the KDA front (conv+SiLU, L2 norm, decay, beta) against an operation-identical CPU oracle (GPU)
  add_executable(kda_front_parity tests/models/glm5next/kernels/kda_front_parity.cpp)
  target_include_directories(kda_front_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(kda_front_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME kda_front_parity COMMAND kda_front_parity)
  # the KDA gated output norm (sigmoid-gated RMS norm) against the same oracle discipline (GPU)
  add_executable(kda_norm_parity tests/models/glm5next/kernels/kda_norm_parity.cpp)
  target_include_directories(kda_norm_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(kda_norm_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME kda_norm_parity COMMAND kda_norm_parity)
  # the DSA key pooling (softmax-pooled indexer keys) against the same oracle discipline (GPU)
  add_executable(kpool_parity tests/models/glm5next/kernels/kpool_parity.cpp)
  target_include_directories(kpool_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(kpool_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME kpool_parity COMMAND kpool_parity)
  # the DSA indexer pool scores (relu over heads, weighted) against the same oracle discipline (GPU)
  add_executable(idx_score_parity tests/models/glm5next/kernels/idx_score_parity.cpp)
  target_include_directories(idx_score_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(idx_score_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME idx_score_parity COMMAND idx_score_parity)
  # top-K pool selection (ties to lower index, ids ascending) against the same oracle discipline (GPU)
  add_executable(idx_select_parity tests/models/glm5next/kernels/idx_select_parity.cpp)
  target_include_directories(idx_select_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(idx_select_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME idx_select_parity COMMAND idx_select_parity)
  # nope sparse MQA (64 heads over a shared 512 latent, gathered by ids) vs a double full-softmax reference (GPU)
  add_executable(mla_sparse_parity tests/models/glm5next/kernels/mla_sparse_parity.cpp)
  target_include_directories(mla_sparse_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(mla_sparse_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME mla_sparse_parity COMMAND mla_sparse_parity)
  # selected pools -> token-cell ids (pool member gather, tail append, sentinel -> -1) against an order-mirroring oracle (GPU)
  add_executable(cell_expand_parity tests/models/glm5next/kernels/cell_expand_parity.cpp)
  target_include_directories(cell_expand_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(cell_expand_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME cell_expand_parity COMMAND cell_expand_parity)
  # [token][head][width] <-> [head][token][width], exact, and one token alone against its row in a window (GPU)
  add_executable(head_transpose_parity tests/models/glm5next/kernels/head_transpose_parity.cpp)
  target_include_directories(head_transpose_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(head_transpose_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME head_transpose_parity COMMAND head_transpose_parity)
  # the tier's weighted expert-row sum against a double reference, and the plan-word upload against its copy (GPU)
  add_executable(expert_sum_parity tests/models/glm5next/kernels/expert_sum_parity.cpp)
  target_include_directories(expert_sum_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(expert_sum_parity PRIVATE model_glm5next ${_gpu_runtime_target})
  basalt_gpu_test(NAME expert_sum_parity COMMAND expert_sum_parity)
  # the kernels' own cost at the model's geometry: us per call and GB/s over the bytes each moves (GPU)
  if(BASALT_BUILD_BENCH)
    add_executable(glm5next_kernel_bench tests/models/glm5next/kernels/bench.cpp)
    target_include_directories(glm5next_kernel_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(glm5next_kernel_bench PRIVATE model_glm5next ${_gpu_runtime_target})
    basalt_gpu_test(NAME glm5next_kernel_bench COMMAND glm5next_kernel_bench)
  endif()
  # the pack reader against a tiny generated pack - geometry, tensors and experts layout (no GPU)
  add_executable(glm5next_pack_test tests/models/glm5next/pack_test.cpp)
  target_include_directories(glm5next_pack_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_pack_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_pack_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_cpu_test(NAME glm5next_pack COMMAND glm5next_pack_test)
  # GlmModel plan/attach against the tiny pack: geometry to ModelDesc, dense tensors to the device (needs a GPU)
  add_executable(glm5next_model_load_test tests/models/glm5next/model_load_test.cpp)
  target_include_directories(glm5next_model_load_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_model_load_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_model_load_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME glm5next_model_load COMMAND glm5next_model_load_test)
  # the whole forward pass over the runnable tiny pack (needs a device)
  add_executable(glm5next_forward_test tests/models/glm5next/forward_test.cpp)
  target_include_directories(glm5next_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_forward_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_forward_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME glm5next_forward COMMAND glm5next_forward_test)
  # prompt MoE zero-copy, gather_q8, and fused clamped SwiGLU-MMQ parity at real geometry (needs a device)
  add_executable(glm5next_prompt_moe_parity tests/models/glm5next/prompt_moe_parity.cpp)
  target_include_directories(glm5next_prompt_moe_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_prompt_moe_parity PRIVATE model_glm5next ${_gpu_runtime_target} warnings)
  basalt_gpu_test(NAME glm5next_prompt_moe_parity COMMAND glm5next_prompt_moe_parity)
  # the prefill plan's arithmetic (no GPU)
  add_executable(glm5next_prefill_plan_test src/models/glm5next/prefill_plan_test.cpp)
  target_include_directories(glm5next_prefill_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME glm5next_prefill_plan_test COMMAND glm5next_prefill_plan_test)
  # cache sizing from geometry (pure arithmetic, no GPU)
  add_executable(glm5next_cache_test tests/models/glm5next/cache_test.cpp)
  target_include_directories(glm5next_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_cache_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_cache_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_cpu_test(NAME glm5next_cache COMMAND glm5next_cache_test)
  # the load pipeline: plan placed by the loader lands each weight's bytes exactly on the device (needs a GPU)
  add_executable(glm5next_place_test tests/models/glm5next/place_test.cpp)
  target_include_directories(glm5next_place_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_place_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_place_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME glm5next_place COMMAND glm5next_place_test)
  # the three cache buffers: alloc, (sequence,layer) layout, zero-init (needs a GPU)
  add_executable(glm5next_cache_buf_test tests/models/glm5next/cache_buf_test.cpp)
  target_include_directories(glm5next_cache_buf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_cache_buf_test PRIVATE model_glm5next model_file ${_gpu_runtime_target})
  target_compile_definitions(glm5next_cache_buf_test PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  basalt_gpu_test(NAME glm5next_cache_buf COMMAND glm5next_cache_buf_test)
  # what the adapter answers, through the registry and the tool grammar built from it (no GPU)
  add_executable(glm5next_adapter_test tests/models/glm5next/adapter_test.cpp)
  target_include_directories(glm5next_adapter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(glm5next_adapter_test PRIVATE model_glm5next model_file grammar ${_gpu_runtime_target})
  basalt_cpu_test(NAME glm5next_adapter COMMAND glm5next_adapter_test)
endif()
endif()

if(BASALT_MODEL_QWEN35MOE)
# qwen35moe: the dense stack's routed-expert layers, registered from the qwen35 library (one adapter, two architecture ids)
add_library(model_qwen35moe INTERFACE)
target_link_libraries(model_qwen35moe INTERFACE model_qwen35)
endif()

if(BASALT_MODEL_NEMOTRONH)
  include(src/models/nemotronh/nemotronh.cmake)
endif()

# The composition root links the built models and sees their ids (BASALT_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp src/models/registry_table.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(models PUBLIC engine_session)   # registry_table.cpp registers with the model registry
foreach(_m IN LISTS BASALT_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC BASALT_MODEL_${_up}=1)
endforeach()

if(BASALT_MODEL_DEEPSEEK41)
# DeepSeek-V4.1 kernels and their tests (own file)
include(src/models/deepseek41/kernels/kernels.cmake)
if(BUILD_TESTING)
  # the DSpark drafter's kernels against CPU references (GPU)
  add_executable(ds41_dspark_parity src/models/deepseek41/dspark_parity.cpp src/models/deepseek41/dspark_parity_sampling.cpp
                 src/models/deepseek41/dspark_parity_batch.cpp)
  target_include_directories(ds41_dspark_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_dspark_parity PRIVATE model_deepseek41 ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_dspark_parity COMMAND ds41_dspark_parity)
  # the layer loop's copy kernels across the bus against the source bytes (GPU)
  add_executable(ds41_ops_parity src/models/deepseek41/ops_parity.cpp)
  target_include_directories(ds41_ops_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_ops_parity PRIVATE model_deepseek41 ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_ops_parity COMMAND ds41_ops_parity)
  # the prompt path's NVFP4 experts (MMQ products, the SwiGLU with the scale tails) against double and the decode path (GPU)
  add_executable(ds41_prefill_ffn_parity src/models/deepseek41/prefill_ffn_parity.cpp)
  target_include_directories(ds41_prefill_ffn_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_prefill_ffn_parity PRIVATE model_deepseek41 ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_prefill_ffn_parity COMMAND ds41_prefill_ffn_parity)
  set_tests_properties(ds41_prefill_ffn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
include(src/models/deepseek41/vision/vision.cmake)
endif()
