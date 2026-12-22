# src/models/nemotronh/nemotronh.cmake - Nemotron-H / Cascade 3 adapter, pack reader, old-GPU session and glue.
add_library(model_nemotronh STATIC
  src/models/nemotronh/adapter.cpp
  src/models/nemotronh/pack.cpp
  src/models/nemotronh/model.cpp
  src/models/nemotronh/session.cpp
  src/models/nemotronh/glue.cu)
target_include_directories(model_nemotronh PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_nemotronh PUBLIC model tokenizer core ${_gpu_runtime_target})
# The session calls the T0 backend stage ops, so the model carries the compiled old-GPU backend libraries (or the
# common backend library in upstream builds). Keep the glue CUDA kernels at the full profile arch set.
set_target_properties(model_nemotronh PROPERTIES INFERRUM_KEEP_PROFILE_ARCHS TRUE)
if(BASALT_INFERRUM_OLDGPU AND DEFINED CMAKE_CUDA_ARCHITECTURES)
  set_target_properties(model_nemotronh PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()
if(BASALT_INFERRUM_OLDGPU)
  inferrum_link_backends(model_nemotronh)
endif()
# model (ModelAdapter::start) uses core::Loader while core's static library is ordered ahead of model in executables;
# a rescan link group keeps the two host libraries resolving each other in static links.
target_link_libraries(model_nemotronh PUBLIC "$<LINK_GROUP:RESCAN,core,model>")
if(BUILD_TESTING)
  add_executable(nemotronh_test tests/models/nemotronh/nemotronh_test.cpp)
  target_include_directories(nemotronh_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(nemotronh_test PRIVATE model_nemotronh model tokenizer artifact model_file platform warnings
    ${_gpu_runtime_target})
  target_compile_definitions(nemotronh_test PRIVATE
    BASALT_NEMOTRONH_BACKEND_TEST=$<BOOL:${BASALT_INFERRUM_OLDGPU}>)
  if(BASALT_INFERRUM_OLDGPU)
    inferrum_link_backends(nemotronh_test)
  else()
    target_link_libraries(nemotronh_test PRIVATE basalt_backend_common)
  endif()
  basalt_cpu_test(NAME nemotronh_test COMMAND nemotronh_test)
endif()
