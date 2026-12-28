# src/models/nemotronh/nemotronh.cmake - Nemotron-H / Cascade 3: the adapter, the pack reader and the runtime.
add_library(model_nemotronh STATIC src/models/nemotronh/adapter.cpp src/models/nemotronh/pack.cpp)
target_include_directories(model_nemotronh PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_nemotronh PUBLIC model tokenizer core ${_gpu_runtime_target})
# model (ModelAdapter::start) uses core::Loader while core's static library is ordered ahead of model in executables;
# a rescan link group keeps the two host libraries resolving each other in static links. CMake places the group behind
# every library outside it, so platform, which core uses, is in it too.
# MSVC's linker looks through every library again by itself, and CMake has no such group for it.
if(NOT MSVC)
  target_link_libraries(model_nemotronh PUBLIC "$<LINK_GROUP:RESCAN,core,model,platform>")
endif()
if(BASALT_TEGEL_OLDGPU)   # the runtime for cards without FP8 tensor cores
  add_library(nemotronh_kernels STATIC src/models/nemotronh/oldgpu/mamba.cu src/models/nemotronh/oldgpu/attend.cu
    src/models/nemotronh/oldgpu/glue.cu)
  target_include_directories(nemotronh_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
  target_link_libraries(nemotronh_kernels PUBLIC ${_gpu_runtime_target})
  set_target_properties(nemotronh_kernels PROPERTIES TEGEL_KEEP_PROFILE_ARCHS TRUE CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_sources(model_nemotronh PRIVATE src/models/nemotronh/oldgpu/stage.cpp src/models/nemotronh/oldgpu/model.cpp)
  target_link_libraries(model_nemotronh PUBLIC nemotronh_kernels tegel_oldgpu engine_session)
  if(BUILD_TESTING)
    add_executable(nemotronh_oldgpu_parity src/models/nemotronh/oldgpu/kernels_parity.cpp)
    target_link_libraries(nemotronh_oldgpu_parity PRIVATE nemotronh_kernels core)
    basalt_gpu_test(MUST_RUN NAME nemotronh_oldgpu_parity COMMAND nemotronh_oldgpu_parity)
    set_tests_properties(nemotronh_oldgpu_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
if(BUILD_TESTING)
  add_executable(nemotronh_test tests/models/nemotronh/nemotronh_test.cpp)
  target_include_directories(nemotronh_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(nemotronh_test PRIVATE model_nemotronh model tokenizer artifact model_file platform warnings
    ${_gpu_runtime_target})
  basalt_cpu_test(NAME nemotronh_test COMMAND nemotronh_test)
endif()
