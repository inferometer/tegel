# src/oldgpu/oldgpu.cmake - what the models share on cards without FP8 tensor cores: dense products, hybrid layers and the
# tier of routed experts. A model brings its own kernels and an ExpertModel.
add_library(tegel_oldgpu STATIC src/oldgpu/dense.cpp src/oldgpu/memory.cpp src/oldgpu/dflash2.cpp src/oldgpu/head_part.cpp src/oldgpu/pack_form.cpp src/oldgpu/behind.cpp src/oldgpu/host_mlp.cpp src/oldgpu/card_rates.cpp src/oldgpu/growing_kv.cpp src/oldgpu/cell_copies.cpp src/oldgpu/table_row.cpp
  src/oldgpu/rows.cu src/oldgpu/blocks.cu src/oldgpu/gdn.cu src/oldgpu/attend.cu src/oldgpu/attend_cores.cu src/oldgpu/routing.cu src/oldgpu/routing_host.cpp src/oldgpu/hyper.cu src/oldgpu/hyper_host.cpp src/oldgpu/experts_layout.cpp
  src/oldgpu/mla.cu src/oldgpu/mla_cores.cu src/oldgpu/mla_host.cpp src/oldgpu/heads_product.cu src/oldgpu/heads_product_host.cpp src/oldgpu/pooled_index.cu src/oldgpu/pooled_index_host.cpp
  src/oldgpu/row_experts.cu src/oldgpu/row_experts_fp.cu src/oldgpu/row_experts.cpp src/oldgpu/expert_product.cpp src/oldgpu/expert_side.cpp src/oldgpu/experts.cpp
  src/oldgpu/mxfp4_columns.cu src/oldgpu/q4_columns.cu src/oldgpu/by_column.cu src/oldgpu/mxfp4_by_column.cu src/oldgpu/q4_by_column.cu src/oldgpu/q8_columns.cu src/oldgpu/q8_window.cu src/oldgpu/down_by_column.cpp src/oldgpu/top_logits.cu src/oldgpu/gqa.cu
  ${_prompt_host_srcs})
target_include_directories(tegel_oldgpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(tegel_oldgpu PUBLIC tegel_ram_experts tegel_rows basalt_backend_common mmq tiers core platform ${_gpu_runtime_target})
set_target_properties(tegel_oldgpu PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
if(BUILD_TESTING)
  foreach(t dense_parity hybrid_parity mxfp4_columns_parity q4_columns_parity q8_columns_parity q8_window_parity experts_test growing_kv_plain_test kernels_test top_logits_test head_part_test dflash2_test cell_copies_test routing_parity hyper_parity mla_parity heads_product_parity pooled_index_parity)
    add_executable(oldgpu_${t} tests/oldgpu/${t}.cpp)
    target_link_libraries(oldgpu_${t} PRIVATE tegel_oldgpu)
    basalt_gpu_test(MUST_RUN NAME oldgpu_${t} COMMAND oldgpu_${t})
    set_tests_properties(oldgpu_${t} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endforeach()
  add_executable(oldgpu_experts_layout_test tests/oldgpu/experts_layout_test.cpp)   # host only: it links the library and touches no card
  target_link_libraries(oldgpu_experts_layout_test PRIVATE tegel_oldgpu warnings)
  basalt_cpu_test(NAME oldgpu_experts_layout_test COMMAND oldgpu_experts_layout_test)
  # rows of the embedding, n-gram and Engram tables: decoded whole against element by element, and against the formats' definitions (host only)
  add_executable(oldgpu_table_row_test tests/oldgpu/table_row_test.cpp src/oldgpu/table_row.cpp)
  target_include_directories(oldgpu_table_row_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(oldgpu_table_row_test PRIVATE basalt_backend_common warnings)
  basalt_cpu_test(NAME oldgpu_table_row_test COMMAND oldgpu_table_row_test)
  add_library(oldgpu_staged_build OBJECT tests/oldgpu/staged_build.cpp)   # compiled, never run: staged_model.hpp with a stage
  target_link_libraries(oldgpu_staged_build PRIVATE tegel_oldgpu model warnings)
  target_link_libraries(oldgpu_top_logits_test PRIVATE model warnings)
  target_link_libraries(oldgpu_head_part_test PRIVATE model warnings)
  target_link_libraries(oldgpu_cell_copies_test PRIVATE model warnings)
endif()
