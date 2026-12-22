# src/models/nemotronh/nemotronh.cmake - the Nemotron-H / Nemotron Cascade 3 adapter, pack reader and model skeleton.
add_library(model_nemotronh STATIC src/models/nemotronh/adapter.cpp src/models/nemotronh/pack.cpp
  src/models/nemotronh/model.cpp)
target_include_directories(model_nemotronh PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_nemotronh PUBLIC model tokenizer core ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(nemotronh_test tests/models/nemotronh/nemotronh_test.cpp)
  target_include_directories(nemotronh_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
  target_link_libraries(nemotronh_test PRIVATE model_nemotronh model tokenizer artifact model_file platform warnings
    ${_gpu_runtime_target})
  basalt_cpu_test(NAME nemotronh_test COMMAND nemotronh_test)
endif()
