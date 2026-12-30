# cmake/oldgpu_kept.cmake - which of Basalt's files a build for older cards compiles (fork-owned).
#
# Basalt's sources stay in the tree as they are, so that merging it stays easy. Qwen4, Mistral 5, Inkling 2, Muse Glimmer,
# Gemma 4 and Hy4-flash run on Tegel's own runtimes here, so Basalt's engine and kernels for them could only be compiled, never run.
#
#   A kernel file (.cu) of Basalt's is compiled when it is listed in TEGEL_KEPT_KERNELS, a C++ file in the folder of one of
#   these models when it is listed in TEGEL_KEPT_SOURCES. Everything else is as Basalt has it. Tegel's own files need
#   no entry: src/oldgpu, src/backend, src/models/nemotronh, and names with `oldgpu` or `backend_ext`.
#
# After a merge a new file of Basalt's is therefore left out by itself. When something here needs it, the link names the
# missing function: add its file. After each link the program is checked: a kernel file of Basalt's in it
# that is not listed stops the build with its name (cmake/check_kept_kernels.cmake).
if(NOT BASALT_TEGEL_OLDGPU)
  return()
endif()

set(TEGEL_KEPT_KERNELS
  src/core/device.cu
  src/core/pinned.cu   # for tests
  src/core/region_copy.cu
  # shared kernels
  src/kernels/cuda/dense_ops.cu
  src/kernels/cuda/elementwise.cu
  src/kernels/cuda/exl3_kernels.cu
  src/kernels/cuda/expert_plan.cu
  src/kernels/cuda/gdn_commit.cu
  src/kernels/cuda/gqa_attn.cu
  src/kernels/cuda/iq_kernels.cu
  src/kernels/cuda/logprobs.cu
  src/kernels/cuda/mhc.cu
  src/kernels/cuda/mhc_plain.cu
  src/kernels/cuda/moe_ffn.cu
  src/kernels/cuda/native_bf16.cu
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/native_mmvq_mx.cu
  src/kernels/cuda/native_mmvq_wide_kquant.cu
  src/kernels/cuda/native_mmvq_wide_q80.cu
  src/kernels/cuda/nvfp4_planes.cu
  src/kernels/cuda/q6k_vhead.cu
  src/kernels/cuda/q80_screen.cu
  src/kernels/cuda/route_tail_skip.cu
  src/kernels/cuda/router.cu
  src/kernels/cuda/row_norm.cu
  src/kernels/cuda/sampler.cu
  src/kernels/cuda/wait_abort.cu
  src/prefill/moe_mmq.cu
  src/prefill/mmq/mmq_host.cu
  src/prefill/mmq/quantize.cu
  src/prefill/mmq/quantize_swiglu.cu
  src/prefill/mmq/instances/*.cu
  src/vision/*.cu
  # models without a runtime of Tegel's
  src/models/deepseek41/*.cu
  src/models/ernie55/*.cu
  src/models/glm5next/*.cu
  # what Tegel's runtimes take from the four models
  src/models/hy4flash/kernels/ops.cu   # the peer library's swiglu_split_clamped
  src/models/inkling2/kernels/dflash2.cu
  src/models/mistral5/kernels/ops.cu
  src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/streams.cu
  src/models/mistral5/kernels/vision.cu
  src/models/museglimmer/kernels/glue.cu
  src/models/qwen4exp/kernels/kv_stream.cu
  src/models/qwen4exp/kernels/native_rope.cu
  src/models/qwen4exp/kernels/qsa_decode_attn.cu
  src/models/qwen4exp/kernels/rope.cu)

set(TEGEL_KEPT_SOURCES
  src/models/gemma4/adapter.cpp
  src/models/gemma4/pack.cpp
  src/models/gemma4/vision.cpp
  src/models/hy4flash/adapter.cpp
  src/models/hy4flash/context_policy_test.cpp
  src/models/hy4flash/pack.cpp
  src/models/hy4flash/pretok_hy4.cpp
  src/models/hy4flash/pretok_test.cpp
  src/models/hy4flash/vision.cpp
  src/models/hy4flash/vision_test.cpp
  src/models/inkling2/adapter.cpp
  src/models/inkling2/dflash2.cpp
  src/models/inkling2/pack.cpp
  src/models/inkling2/pretok_inkling2.cpp
  src/models/inkling2/vision.cpp
  src/models/mistral5/adapter.cpp
  src/models/mistral5/pack.cpp
  src/models/mistral5/vision.cpp
  src/models/museglimmer/adapter.cpp
  src/models/museglimmer/pack.cpp
  src/models/museglimmer/vision/preprocess.cpp
  src/models/qwen4exp/adapter.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/conversation/*.cpp
  src/models/qwen4exp/decode/kv_arena.cpp
  src/models/qwen4exp/decode/layer.cpp
  src/models/qwen4exp/decode/native_dense.cpp
  src/models/qwen4exp/flags.cpp
  src/models/qwen4exp/host_routing.cpp
  src/models/qwen4exp/host_rows.cpp
  src/models/qwen4exp/kernels/kv_disk.cpp
  src/models/qwen4exp/kernels/ngram.cpp
  src/models/qwen4exp/load/engine_run.cpp
  src/models/qwen4exp/load/helpers.cpp)

# Tests of what is kept that need one file more, which the program does not: a `program|file` each.
set(TEGEL_TEST_FILES
  "elementwise_parity|src/kernels/cuda/dequant_bf16.cu"
  "layout_check_test|src/models/qwen4exp/decode/layout.cpp"
  "mistral5_kernels_parity|src/kernels/cuda/mx_screen.cu"
  "mistral5_kernels_parity|src/models/mistral5/kernels/moe_ring.cu"
  "mistral5_kernels_parity|src/models/mistral5/kernels/peer.cu"
  "museglimmer_oldgpu_parity|src/models/museglimmer/kernels/attn.cu"
  "museglimmer_oldgpu_parity|src/models/museglimmer/kernels/attn_mma.cu"
  "native_dense_ple_key_test|src/platform/shared_memory.cpp"
  "prefill_mmq_kq_test|src/kernels/cuda/dequant_bf16.cu"
  "prefill_mmq_kq_test|src/models/qwen4exp/prefill/gemm.cu"
  "prefill_mmq_kq_test|src/models/qwen4exp/prefill/kernels.cu"
  "prefill_mmq_kq_test|src/models/qwen4exp/kernels/native_qsa_indexer.cu"
  "prefill_mmq_kq_test|src/models/qwen4exp/kernels/router_top10.cu")

# Test programs of nothing but files that are left out: not defined here, nor their tests. A new one of Basalt's stops `all` at its
# link: add its name.
set(TEGEL_TESTS_LEFT_OUT
  bf16_gemv_parity conversation_snapshot_test hy4flash_dfly_parity hy4flash_dfly_real hy4flash_dfly_test hy4flash_kernels_parity
  cvec_parity dec_commit_parity dec_gdn_parity dec_moe_parity
  dec_moe_peer_tile_parity decode_cluster_parity dense_tc_parity dequant_bf16_test dequant_f16_parity dm_table_put_parity
  expert_dispatch_test gemma4_kernels_parity gemma4_vision_parity gdn_head_split_parity gdn_parity gr_parity hc8_parity hc_fused_parity head_topk_parity i8p_head_parity
  inkling2_dspark_parity inkling2_experts_parity inkling2_kernels_parity inkling2_kv_int8_parity inkling2_kv_nvfp4_parity
  inkling2_prompt_parity kv_disk_verifier_test kv_hybrid_parity kv_k8v5_parity kv_nvfp4_parity kv_q4_parity kv_q8_parity
  kv_stream_disk_parity kv_stream_parity mid_chain_hold mid_chain_parity mistral5_peer_exchange_parity mistral5_vision_parity
  mixed_gu_parity mtp_plan_bytes_test mtp_rows_parity mtp_store_span_test museglimmer_attn_parity
  museglimmer_attn_w4a4_test museglimmer_forward_test museglimmer_glue_parity museglimmer_kv_nvfp4_parity
  museglimmer_split_test museglimmer_stq_dense_parity museglimmer_stq_prompt_parity museglimmer_vision_kernels_test
  museglimmer_vision_pack_test museglimmer_vision_parity museglimmer_vision_test native_grouped_parity pair_snapshot_parity
  ple_dev_parity ple_key_rows_parity ple_parity ple_win_parity prefill_cancel_stream_sync_test prefill_fused_iq_test
  prefill_fused_moe_test prefill_fused_refusal_test prefill_hc_up_mix_q_test prefill_hc_up_mix_test prefill_layout_test
  prefill_native_bf16_test prefill_ple_warm_race_test prefill_route_count_test prefill_width_test prompt_split_state_test
  q5_projection_parity q5k_head_parity q6k_head_parity q80_proxy_parity q80_vhead_parity qsa_dec_attn_parity
  qsa_dec_fused_parity qsa_front_parity qsa_mid_parity qsa_parity qsa_prompt_attn_parity qsa_scores_parity qsa_seg_parity
  qsa_topk_active_parity qsa_topk_parity qsa_two_pass_parity qsa_verify_attn_parity quantize_act_parity
  qwen4exp_dmtp_forward_test qwen4exp_late_sizes_test route_plan_parity route_prior_parity route_window_parity
  router_top10_parity s2_expert_grouped_parity s2_gemv_q8_parity s_gemv_parity s_gemv_q8k_parity shared_expert_parity
  tp_allreduce_parity)

# Whether Basalt's file `source` (from the top folder) is left out here.
function(_tegel_left_out source out)
  set(kept TRUE)
  if(NOT source MATCHES "oldgpu|backend_ext|^src/backend/|^src/models/nemotronh/")
    if(source MATCHES "^src/.*\\.cu$")
      set(kept FALSE)
      set(list ${TEGEL_KEPT_KERNELS})
    elseif(source MATCHES "^src/models/(gemma4|hy4flash|inkling2|mistral5|museglimmer|qwen4exp)/.*\\.cpp$")
      set(kept FALSE)
      set(list ${TEGEL_KEPT_SOURCES})
    endif()
    if(NOT kept)
      foreach(entry IN LISTS list)
        string(REPLACE "." "\\." entry "${entry}")
        string(REPLACE "*" ".*" entry "${entry}")
        if(source MATCHES "^${entry}$")
          set(kept TRUE)
          break()
        endif()
      endforeach()
    endif()
  endif()
  if(kept)
    set(${out} FALSE PARENT_SCOPE)
  else()
    set(${out} TRUE PARENT_SCOPE)
  endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE)   # cmake/check_kept_kernels.cmake, which reads the lists
  return()
endif()

# The commands that define a program, for the names of TEGEL_TESTS_LEFT_OUT without effect; every other call goes on to CMake as
# it is (each argument in brackets, so that a list in one stays one argument). Basalt's files need no condition around each test.
foreach(command add_executable target_link_libraries target_include_directories target_compile_definitions target_compile_options
        set_target_properties)
  cmake_language(EVAL CODE "
    function(${command} name)
      if(name IN_LIST TEGEL_TESTS_LEFT_OUT)
        return()
      endif()
      set(call \"\")
      math(EXPR last \"\${ARGC} - 1\")
      foreach(i RANGE \${last})
        string(APPEND call \" [==[\${ARGV\${i}}]==]\")
      endforeach()
      cmake_language(EVAL CODE \"_${command}(\${call})\")
    endfunction()")
endforeach()
# basalt_cpu_test and basalt_gpu_test note the tests they left out in TEGEL_NO_TESTS
function(set_tests_properties)
  get_property(absent GLOBAL PROPERTY TEGEL_NO_TESTS)
  set(call "")
  set(names TRUE)
  set(some FALSE)
  math(EXPR last "${ARGC} - 1")
  foreach(i RANGE ${last})
    if("${ARGV${i}}" STREQUAL "PROPERTIES")
      set(names FALSE)
    elseif(names)
      if("${ARGV${i}}" IN_LIST absent)
        continue()
      endif()
      set(some TRUE)
    endif()
    string(APPEND call " [==[${ARGV${i}}]==]")
  endforeach()
  if(some)
    cmake_language(EVAL CODE "_set_tests_properties(${call})")
  endif()
endfunction()

# Takes the files that are not kept out of every library of `dir`. A library that has none left gets an empty source, so that
# what links it needs no change. Notes the kernel files that stay, by library, for the check of the program.
function(_tegel_leave_out dir)
  get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(NOT type MATCHES "^(STATIC|OBJECT)_LIBRARY$")
      continue()
    endif()
    get_target_property(sources ${target} SOURCES)
    set(kept "")
    foreach(source IN LISTS sources)
      get_filename_component(path "${source}" ABSOLUTE BASE_DIR "${dir}")
      file(RELATIVE_PATH path "${CMAKE_SOURCE_DIR}" "${path}")
      _tegel_left_out("${path}" left_out)
      if(left_out)
        set_property(GLOBAL APPEND PROPERTY TEGEL_LEFT_OUT "${path}")
        get_target_property(every_card ${target} TEGEL_KEEP_PROFILE_ARCHS)
        if(every_card)
          set_property(GLOBAL APPEND PROPERTY TEGEL_LEFT_OUT_EVERY_CARD "${path}")
        endif()
        continue()
      endif()
      list(APPEND kept "${source}")
      if(path MATCHES "\\.cu$")
        set_property(GLOBAL APPEND_STRING PROPERTY TEGEL_KERNEL_FILES "${target}|${path}\n")
      endif()
    endforeach()
    if(NOT kept)
      set(kept ${CMAKE_SOURCE_DIR}/src/oldgpu/stubs/empty.cpp)
    endif()
    set_property(TARGET ${target} PROPERTY SOURCES ${kept})
  endforeach()
  get_property(folders DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(folder IN LISTS folders)
    _tegel_leave_out("${folder}")
  endforeach()
endfunction()

function(_tegel_keep_only_what_runs)
  _tegel_leave_out("${CMAKE_SOURCE_DIR}")
  get_property(left_out_every_card GLOBAL PROPERTY TEGEL_LEFT_OUT_EVERY_CARD)
  foreach(entry IN LISTS TEGEL_TEST_FILES)
    string(REPLACE "|" ";" entry "${entry}")
    list(GET entry 0 program)
    list(GET entry 1 file)
    if(TARGET ${program})
      target_sources(${program} PRIVATE ${file})
      # for the card types the file's library has: every one of the profile, or those of Basalt's kernels
      get_target_property(every_card ${program} TEGEL_KEEP_PROFILE_ARCHS)
      if(every_card OR file IN_LIST left_out_every_card)
        set_target_properties(${program} PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
      else()
        set_target_properties(${program} PROPERTIES CUDA_ARCHITECTURES "${TEGEL_UPSTREAM_CUDA_ARCHS}")
      endif()
    endif()
  endforeach()
  get_property(left_out GLOBAL PROPERTY TEGEL_LEFT_OUT)
  list(LENGTH left_out count)
  message(STATUS "tegel: ${count} of Basalt's files left out, which no card of this build runs (cmake/oldgpu_kept.cmake)")
  get_property(kernels GLOBAL PROPERTY TEGEL_KERNEL_FILES)
  file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/generated/kernel_files.txt" CONTENT "${kernels}" @ONLY)
endfunction()

# the finished program against the list, from the linker's own account of what went in (GNU ld)
function(_tegel_check_program)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    return()
  endif()
  set(map "${CMAKE_BINARY_DIR}/generated/tegel.map")
  target_link_options(basalt PRIVATE "-Wl,-Map=${map}")
  set(all_models OFF)
  if("${BASALT_MODELS}" STREQUAL "${BASALT_BUILTIN_MODELS}")
    set(all_models ON)
  endif()
  add_custom_command(TARGET basalt POST_BUILD
    COMMAND ${CMAKE_COMMAND} -DBASALT_TEGEL_OLDGPU=ON "-DMAP=${map}" "-DLIBRARIES=${CMAKE_BINARY_DIR}/generated/kernel_files.txt"
            -DALL_MODELS=${all_models} -P ${CMAKE_SOURCE_DIR}/cmake/check_kept_kernels.cmake
    VERBATIM)
endfunction()
# at the end of CMakeLists.txt, when every target is there
cmake_language(DEFER CALL _tegel_keep_only_what_runs)
cmake_language(DEFER CALL _tegel_check_program)
