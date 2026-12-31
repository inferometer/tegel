# cmake/doctor.cmake - `basalt doctor` (src/program/cli/doctor*.cpp), the checks `basalt serve` also runs first, and its
# tests. Included after the `basalt` target is made.
target_sources(basalt PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_run.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/config_check.cpp)
target_link_libraries(basalt PRIVATE cublas_library)

if(BUILD_TESTING)
  # the judgements over a made-up machine: driver versions, card tables
  add_executable(doctor_test ${CMAKE_CURRENT_LIST_DIR}/../tests/program/doctor_test.cpp
                             ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp)
  target_include_directories(doctor_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(doctor_test PRIVATE warnings)
  basalt_cpu_test(NAME doctor_test COMMAND doctor_test)
  # the help names what this build's doctor asks for
  if(BASALT_TEGEL_OLDGPU)
    basalt_cpu_test(NAME help_names_the_cards_test COMMAND basalt --help)
    set_tests_properties(help_names_the_cards_test PROPERTIES
      PASS_REGULAR_EXPRESSION "the NVIDIA driver \\((535|580) or newer\\), a GTX 1" FAIL_REGULAR_EXPRESSION "a Blackwell GPU")
  endif()
  add_executable(platform_cublas_library_test ${CMAKE_CURRENT_LIST_DIR}/../tests/platform/cublas_library_test.cpp)
  target_link_libraries(platform_cublas_library_test PRIVATE cublas_library)
  basalt_embed_manifest(platform_cublas_library_test)
  basalt_cpu_test(NAME platform_cublas_library_test COMMAND platform_cublas_library_test)
  # The program itself on a path that names no file: it starts whatever the machine has (no cuBLAS, no driver), and its
  # Python half (the interpreter `basalt serve` would use) names the path with its fix; the exit code is 1.
  basalt_cpu_test(NAME doctor_missing_model_test COMMAND basalt doctor --model ${CMAKE_BINARY_DIR}/no-such.basalt)
  set_tests_properties(doctor_missing_model_test PROPERTIES WILL_FAIL ON)
  basalt_cpu_test(NAME doctor_missing_model_line_test COMMAND basalt doctor --model ${CMAKE_BINARY_DIR}/no-such.basalt)
  set_tests_properties(doctor_missing_model_line_test PROPERTIES PASS_REGULAR_EXPRESSION
    "tegel doctor: error: model: file not found: [^\n]*no-such\\.basalt \\(--model\\): give the path of an existing \\.basalt model file")
  if(NOT BASALT_PYTHON_ENV)   # an interpreter without the server's packages cannot read the settings
    set_tests_properties(doctor_missing_model_line_test PROPERTIES
      SKIP_REGULAR_EXPRESSION "tegel doctor: error: the Python environment of [^\n]* lacks ")
  endif()

  # A source build finds the cuBLAS of the toolkit it was built with through its RUNPATH (cmake/cublas.cmake): the
  # program carries the folder, and doctor loads cuBLAS from it with LD_LIBRARY_PATH unset and the loader's cache off
  # (the dynamic loader run by hand with --inhibit-cache), so ld.so.conf cannot be what found it.
  if(BASALT_CUDA_RUNPATH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    string(REGEX REPLACE "([][+.*()^$?|\\\\])" "\\\\\\1" _cuda_lib_re "${CUDAToolkit_LIBRARY_DIR}")
    basalt_cpu_test(NAME runpath_readelf_test COMMAND ${CMAKE_READELF} -d $<TARGET_FILE:basalt>)
    set_tests_properties(runpath_readelf_test PROPERTIES PASS_REGULAR_EXPRESSION "\\(RUNPATH\\)[^\n]*\\[${_cuda_lib_re}\\]")
    find_file(BASALT_LD_SO NAMES ld-linux-x86-64.so.2 ld-linux-aarch64.so.1 PATHS /lib64 /lib /usr/lib64 /usr/lib
              NO_DEFAULT_PATH NO_CACHE)
    basalt_cpu_test(NAME runpath_cublas_test
                    COMMAND ${CMAKE_COMMAND} -E env --unset=LD_LIBRARY_PATH
                            ${BASALT_LD_SO} --inhibit-cache $<TARGET_FILE:basalt> doctor)
    # TEGEL: a toolkit folder without cuBLAS (the old-card runtimes need none) has nothing to find: the test is skipped
    file(GLOB _toolkit_cublas "${CUDAToolkit_LIBRARY_DIR}/libcublas.so.*")
    if(_toolkit_cublas)
      set_tests_properties(runpath_cublas_test PROPERTIES PASS_REGULAR_EXPRESSION
        "tegel doctor: cuBLAS [0-9.]+ \\(${_cuda_lib_re}/libcublas\\.so\\.[0-9]+\\)")
    else()
      set_tests_properties(runpath_cublas_test PROPERTIES SKIP_REGULAR_EXPRESSION "tegel doctor: warning: cuBLAS is not installed")
    endif()
  endif()
endif()
if(BUILD_TESTING AND BASALT_TEGEL_OLDGPU)
  # the program with a test where its server is; run by hand, as it needs a model: leaving_chat_test --model PACK
  get_target_property(_program_sources basalt SOURCES)
  list(FILTER _program_sources EXCLUDE REGEX "generate\\.cpp$")
  add_executable(leaving_chat_test EXCLUDE_FROM_ALL tests/program/leaving_chat_test.cpp ${_program_sources})
  get_target_property(_program_includes basalt INCLUDE_DIRECTORIES)
  target_include_directories(leaving_chat_test PRIVATE src src/program ${CMAKE_BINARY_DIR}/stamp ${_program_includes})
  get_target_property(_program_libraries basalt LINK_LIBRARIES)
  target_link_libraries(leaving_chat_test PRIVATE ${_program_libraries})
  add_dependencies(leaving_chat_test git_stamp)
endif()
if(BUILD_TESTING AND BASALT_TEGEL_OLDGPU AND BASALT_MODEL_QWEN4EXP)
  # the program with a test where its server is; run by hand, as it needs a model: qwen4exp_stopped_read_test --model PACK
  get_target_property(_program_sources basalt SOURCES)
  list(FILTER _program_sources EXCLUDE REGEX "generate\\.cpp$")
  add_executable(qwen4exp_stopped_read_test EXCLUDE_FROM_ALL tests/models/qwen4exp/oldgpu_stopped_read_test.cpp ${_program_sources})
  get_target_property(_program_includes basalt INCLUDE_DIRECTORIES)
  target_include_directories(qwen4exp_stopped_read_test PRIVATE src src/program ${CMAKE_BINARY_DIR}/stamp ${_program_includes})
  get_target_property(_program_libraries basalt LINK_LIBRARIES)
  target_link_libraries(qwen4exp_stopped_read_test PRIVATE ${_program_libraries})
  add_dependencies(qwen4exp_stopped_read_test git_stamp)
  # the same with a copy window that is cut twice: qwen4exp_copy_cut_test --model PACK
  add_executable(qwen4exp_copy_cut_test EXCLUDE_FROM_ALL tests/models/qwen4exp/oldgpu_copy_cut_test.cpp ${_program_sources})
  target_include_directories(qwen4exp_copy_cut_test PRIVATE src src/program ${CMAKE_BINARY_DIR}/stamp ${_program_includes})
  target_link_libraries(qwen4exp_copy_cut_test PRIVATE ${_program_libraries})
  add_dependencies(qwen4exp_copy_cut_test git_stamp)
  # and with prompts nobody asks logits of: qwen4exp_unread_test --model PACK
  add_executable(qwen4exp_unread_test EXCLUDE_FROM_ALL tests/models/qwen4exp/oldgpu_unread_test.cpp ${_program_sources})
  target_include_directories(qwen4exp_unread_test PRIVATE src src/program ${CMAKE_BINARY_DIR}/stamp ${_program_includes})
  target_link_libraries(qwen4exp_unread_test PRIVATE ${_program_libraries})
  add_dependencies(qwen4exp_unread_test git_stamp)
endif()
