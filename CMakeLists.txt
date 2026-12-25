cmake_minimum_required(VERSION 3.28)
project(ane_dictate VERSION 0.10.2 LANGUAGES C CXX OBJCXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  message(FATAL_ERROR "ane-dictate requires macOS on Apple silicon (arm64)")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
include(GNUInstallDirs)
# Homebrew configures with CMAKE_BUILD_TYPE=None, which carries no optimization flags; the decoder is several times
# slower unoptimized.
set(release_flags $<$<OR:$<CONFIG:None>,$<CONFIG:>>:-O3 -DNDEBUG>)
include(CheckCCompilerFlag)
include(CheckCXXCompilerFlag)
include(CheckOBJCXXCompilerFlag)
check_cxx_compiler_flag("-Wfunction-effects" ANE_HAS_WFUNCTION_EFFECTS)
check_cxx_compiler_flag("-Wunreachable-code" ANE_HAS_WUNREACHABLE_CODE)
check_cxx_compiler_flag("-Wcovered-switch-default" ANE_HAS_WCOVERED_SWITCH_DEFAULT)
check_cxx_compiler_flag("-Wswitch-enum" ANE_HAS_WSWITCH_ENUM)
check_cxx_compiler_flag("-Wglobal-constructors" ANE_HAS_WGLOBAL_CONSTRUCTORS)
check_cxx_compiler_flag("-Wexit-time-destructors" ANE_HAS_WEXIT_TIME_DESTRUCTORS)
check_cxx_compiler_flag("-Wundef" ANE_HAS_WUNDEF)
check_cxx_compiler_flag("-Wvla" ANE_HAS_WVLA)
check_cxx_compiler_flag("-Wimplicit-fallthrough" ANE_HAS_WIMPLICIT_FALLTHROUGH)
check_cxx_compiler_flag("-Wformat=2" ANE_HAS_WFORMAT2)
check_cxx_compiler_flag("-Wnon-virtual-dtor" ANE_HAS_WNON_VIRTUAL_DTOR)
check_cxx_compiler_flag("-Woverloaded-virtual" ANE_HAS_WOVERLOADED_VIRTUAL)
check_cxx_compiler_flag("-Wextra-semi" ANE_HAS_WEXTRA_SEMI)
check_objcxx_compiler_flag("-Warc-repeated-use-of-weak" ANE_HAS_WARC_REPEATED_USE_OF_WEAK)
check_objcxx_compiler_flag("-Wimplicit-retain-self" ANE_HAS_WIMPLICIT_RETAIN_SELF)
check_c_compiler_flag("-Wstrict-prototypes" ANE_HAS_WSTRICT_PROTOTYPES)
check_c_compiler_flag("-Wmissing-prototypes" ANE_HAS_WMISSING_PROTOTYPES)
set(realtime_effect_flags $<$<BOOL:${ANE_HAS_WFUNCTION_EFFECTS}>:-Wfunction-effects>)
set(unreachable_code_flags $<$<BOOL:${ANE_HAS_WUNREACHABLE_CODE}>:-Wunreachable-code>)
set(covered_switch_flags $<$<BOOL:${ANE_HAS_WCOVERED_SWITCH_DEFAULT}>:-Wcovered-switch-default>)
set(global_ctor_flags
  $<$<AND:$<COMPILE_LANGUAGE:CXX,OBJCXX>,$<BOOL:${ANE_HAS_WGLOBAL_CONSTRUCTORS}>>:-Wglobal-constructors>
  $<$<AND:$<COMPILE_LANGUAGE:CXX,OBJCXX>,$<BOOL:${ANE_HAS_WEXIT_TIME_DESTRUCTORS}>>:-Wexit-time-destructors>)
set(objcxx_arc_flags
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
  $<$<AND:$<COMPILE_LANGUAGE:OBJCXX>,$<BOOL:${ANE_HAS_WARC_REPEATED_USE_OF_WEAK}>>:-Warc-repeated-use-of-weak>
  $<$<AND:$<COMPILE_LANGUAGE:OBJCXX>,$<BOOL:${ANE_HAS_WIMPLICIT_RETAIN_SELF}>>:-Wimplicit-retain-self>)
set(fsm_switch_flags $<$<BOOL:${ANE_HAS_WSWITCH_ENUM}>:-Wswitch-enum>)
set(extra_safety_flags
  $<$<BOOL:${ANE_HAS_WUNDEF}>:-Wundef>
  $<$<BOOL:${ANE_HAS_WVLA}>:-Wvla>
  $<$<BOOL:${ANE_HAS_WIMPLICIT_FALLTHROUGH}>:-Wimplicit-fallthrough>
  $<$<BOOL:${ANE_HAS_WFORMAT2}>:-Wformat=2>
  $<$<BOOL:${ANE_HAS_WEXTRA_SEMI}>:-Wextra-semi>
  $<$<AND:$<COMPILE_LANGUAGE:CXX,OBJCXX>,$<BOOL:${ANE_HAS_WNON_VIRTUAL_DTOR}>>:-Wnon-virtual-dtor>
  $<$<AND:$<COMPILE_LANGUAGE:CXX,OBJCXX>,$<BOOL:${ANE_HAS_WOVERLOADED_VIRTUAL}>>:-Woverloaded-virtual>
  $<$<AND:$<COMPILE_LANGUAGE:C>,$<BOOL:${ANE_HAS_WSTRICT_PROTOTYPES}>>:-Wstrict-prototypes>
  $<$<AND:$<COMPILE_LANGUAGE:C>,$<BOOL:${ANE_HAS_WMISSING_PROTOTYPES}>>:-Wmissing-prototypes>)
set(compile_firewall_flags -include ${CMAKE_CURRENT_SOURCE_DIR}/src/core/compile_firewall.h)
set(strict_flags
  -Wall -Wextra -Wpedantic -Wshadow -Werror
  ${extra_safety_flags}
  ${compile_firewall_flags}
  ${realtime_effect_flags}
  ${unreachable_code_flags}
  ${covered_switch_flags}
  ${global_ctor_flags}
  ${objcxx_arc_flags}
  ${release_flags})

add_link_options("LINKER:-fatal_warnings")

option(ANE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(ANE_SANITIZERS)
  set(sanitizer_flags -fsanitize=address,undefined -fno-omit-frame-pointer)
  add_compile_options(${sanitizer_flags})
  add_link_options(-fsanitize=address,undefined)
endif()

# 1. Pure domain core: ZERO macOS framework, GPU, ANE, or audio-hardware dependencies.
# Every transitive dependency of dictate_ffi is portable to iOS; desktop CLI/XDG config lives in dictate_config.
add_library(dictate_core STATIC
  src/core/audio_io.cpp
  src/core/diag_trace.cpp
  src/core/stream.cpp
  src/core/stream_agreement.cpp
  src/core/stream_audio.cpp
  src/core/transcript.cpp
  src/core/voice_commands.cpp)
target_include_directories(dictate_core PUBLIC src)
target_compile_options(dictate_core PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_core PRIVATE DICTATE_PURE_CXX_TU=1 DICTATE_NO_APPLE_UMBRELLA_TU=1)

# 1b. Desktop CLI/XDG configuration (not linked into dictate_ffi or iOS).
add_library(dictate_config STATIC
  src/core/config.cpp)
target_include_directories(dictate_config PUBLIC src)
target_compile_options(dictate_config PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_config PRIVATE DICTATE_PURE_CXX_TU=1 DICTATE_NO_APPLE_UMBRELLA_TU=1)
target_link_libraries(dictate_config PUBLIC dictate_core)

# 2a. Portable ANE tensor & safetensors primitives (NEON FP16 conversions, 4x4 block transpose, SafetensorsFile).
# Zero private ANE or macOS-only dependencies; shared by Cohere CoreML and ane-dictate-ios.
add_library(dictate_ane_io STATIC
  src/ane/fp16.cpp
  src/ane/safetensors.cpp)
target_include_directories(dictate_ane_io PUBLIC src)
target_compile_options(dictate_ane_io PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_ane_io PRIVATE DICTATE_PURE_CXX_TU=1 DICTATE_NO_APPLE_UMBRELLA_TU=1)

# 2b. Shared NEON SDOT INT8/Q4 linear-algebra kernels & interactive LaneTeam threadpool.
add_library(dictate_int8 STATIC
  src/asr/int8_gemv.cpp
  src/asr/q4_b64_gemv.cpp
  src/asr/w1_b64_gemv.cpp
  src/asr/lane_team.cpp)
target_include_directories(dictate_int8 PUBLIC src)
target_compile_options(dictate_int8 PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_int8 PRIVATE ACCELERATE_NEW_LAPACK DICTATE_PURE_CXX_TU=1)
target_link_libraries(dictate_int8 PRIVATE "-framework Accelerate")

# 3. ASR facade: canonical bundle manifest inspection, quiet-point chunking, and backend interface.
add_library(dictate_asr STATIC src/asr/bundle_manifest.cpp src/asr/transcriber.cpp src/asr/long_audio.cpp)
target_include_directories(dictate_asr PUBLIC src)
target_compile_options(dictate_asr PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_asr PRIVATE DICTATE_PURE_CXX_TU=1 DICTATE_NO_APPLE_UMBRELLA_TU=1)
target_link_libraries(dictate_asr PUBLIC dictate_core)

# 3a. Cohere Transcribe 2.0 CoreML ANE backend (CoreML ANE encoder + CPU INT8/Q4 GQA/SwiGLU decoder, 0% GPU).
add_library(dictate_cohere_core STATIC
  src/asr/cohere/cohere_align.cpp
  src/asr/cohere/cohere_cpu.cpp
  src/asr/cohere/cohere_frontend.cpp
  src/asr/cohere/cohere_kernels.cpp
  src/asr/cohere/cohere_loader.cpp
  src/asr/cohere/cohere_vocab.cpp
  src/asr/cohere/coverage.cpp)
target_include_directories(dictate_cohere_core PUBLIC src)
target_compile_options(dictate_cohere_core PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_cohere_core PRIVATE ACCELERATE_NEW_LAPACK DICTATE_PURE_CXX_TU=1)
target_link_libraries(dictate_cohere_core PUBLIC dictate_core dictate_asr dictate_ane_io dictate_int8 PRIVATE "-framework Accelerate")

add_library(dictate_cohere_coreml STATIC
  src/asr/cohere/cohere_coreml.mm
  src/asr/cohere/cohere_coreml_loader.mm
  src/asr/cohere/e5rt_cache.cpp
  src/asr/cohere/e5rt_platform.mm)
target_include_directories(dictate_cohere_coreml PUBLIC src)
target_compile_options(dictate_cohere_coreml PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_cohere_coreml PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_cohere_coreml PUBLIC dictate_core dictate_asr
  PRIVATE dictate_cohere_core "-framework CoreML" "-framework Foundation" "-framework Accelerate")

# 3b. Narrow C99 Hourglass FFI (CoreML-only portable boundary consumed by iOS bridge and C11 callers).
add_library(dictate_ffi STATIC
  src/ffi/dictate_ffi.cpp
  src/ffi/ffi_manifest.cpp
  src/ffi/ffi_primitives.cpp)
target_include_directories(dictate_ffi PUBLIC src)
target_compile_options(dictate_ffi PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_ffi PRIVATE DICTATE_PURE_CXX_TU=1 DICTATE_NO_APPLE_UMBRELLA_TU=1)
target_link_libraries(dictate_ffi PUBLIC dictate_core PRIVATE dictate_asr dictate_cohere_coreml)

# 4. macOS platform adapters: CoreAudio recorder, CGEventTap hotkeys/typing, AppKit floating HUD. Zero ML deps.
add_library(dictate_platform STATIC
  src/platform/recorder.cpp
  src/platform/audio_file.cpp
  src/platform/macos.cpp
  src/platform/hud.mm)
set_source_files_properties(src/platform/recorder.cpp PROPERTIES COMPILE_OPTIONS "${fsm_switch_flags}")
set_source_files_properties(src/platform/audio_file.cpp PROPERTIES COMPILE_OPTIONS "${fsm_switch_flags}")
set_source_files_properties(src/platform/hud.mm PROPERTIES COMPILE_OPTIONS "${fsm_switch_flags}")
target_include_directories(dictate_platform PUBLIC src)
target_compile_options(dictate_platform PRIVATE ${strict_flags})
target_link_libraries(dictate_platform PUBLIC dictate_core
  PRIVATE "-framework AudioToolbox" "-framework CoreAudio" "-framework AppKit" "-framework ApplicationServices"
          "-framework Carbon" "-framework CoreFoundation" "-framework CoreGraphics" "-framework QuartzCore"
          "-framework Security")

# 5. Daemon: Unix domain socket IPC + kqueue reactor + live dictation FSM.
add_library(dictate_daemon STATIC
  src/daemon/engine_actor.cpp
  src/daemon/ipc.cpp
  src/daemon/server.cpp)
target_include_directories(dictate_daemon PUBLIC src)
target_compile_options(dictate_daemon PRIVATE ${strict_flags} ${fsm_switch_flags})
target_link_libraries(dictate_daemon PUBLIC dictate_core dictate_asr dictate_platform PRIVATE dictate_cohere_coreml)

# 6. CLI composition root & model provisioning.
add_executable(ane-dictate
  src/cli/main.cpp
  src/cli/batch.cpp
  src/cli/download.mm)
target_compile_options(ane-dictate PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(ane-dictate PRIVATE ANE_DICTATE_VERSION="${PROJECT_VERSION}")
target_link_libraries(ane-dictate PRIVATE dictate_config dictate_daemon dictate_cohere_coreml "-framework Foundation" "-framework Network")
# The embedded Info.plist names the microphone use for the macOS privacy prompt of the background service.
target_link_options(ane-dictate PRIVATE
  "LINKER:-sectcreate,__TEXT,__info_plist,${CMAKE_CURRENT_SOURCE_DIR}/src/platform/Info.plist")
set_property(TARGET ane-dictate APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/Info.plist")

# Tests carry CTest labels: "unit" (C++, no model, no device), "integration" (drive a built binary from Python),
# "python" (the pytest suite of the offline tooling) and "model" (skipped, exit 77, without a downloaded model).
enable_testing()

function(add_dictate_unit_test)
  cmake_parse_arguments(ARG "" "TARGET;TEST" "SOURCES;LIBS;DEFS;INCLUDES" ${ARGN})
  add_executable(${ARG_TARGET} ${ARG_SOURCES})
  target_compile_options(${ARG_TARGET} PRIVATE ${strict_flags} ${fsm_switch_flags})
  if(ARG_INCLUDES)
    target_include_directories(${ARG_TARGET} PRIVATE ${ARG_INCLUDES})
  endif()
  if(ARG_DEFS)
    target_compile_definitions(${ARG_TARGET} PRIVATE ${ARG_DEFS})
  endif()
  if(ARG_LIBS)
    target_link_libraries(${ARG_TARGET} PRIVATE ${ARG_LIBS})
  endif()
  add_test(NAME ${ARG_TEST} COMMAND ${ARG_TARGET})
  set_tests_properties(${ARG_TEST} PROPERTIES LABELS "unit" TIMEOUT 60)
endfunction()

add_dictate_unit_test(TARGET stream-test           TEST stream           SOURCES tests/unit/stream_test.cpp LIBS dictate_core)
add_dictate_unit_test(TARGET audio-test            TEST audio            SOURCES tests/unit/audio_test.cpp LIBS dictate_core)
add_dictate_unit_test(TARGET sample-window-test    TEST sample_window    SOURCES tests/unit/sample_window_test.cpp LIBS dictate_core)
add_dictate_unit_test(TARGET recorder-test         TEST recorder         SOURCES tests/unit/recorder_test.cpp LIBS dictate_platform)
add_dictate_unit_test(TARGET config-test           TEST config           SOURCES tests/unit/config_test.cpp LIBS dictate_config)
add_dictate_unit_test(TARGET ipc-test              TEST ipc              SOURCES tests/unit/ipc_test.cpp src/daemon/ipc.cpp INCLUDES src)
add_dictate_unit_test(TARGET transcript-test       TEST transcript       SOURCES tests/unit/transcript_test.cpp LIBS dictate_core)
add_dictate_unit_test(TARGET download-test         TEST download
  SOURCES tests/unit/download_test.cpp src/cli/download.mm src/asr/bundle_manifest.cpp
  INCLUDES src
  LIBS dictate_ane_io "-framework Foundation" "-framework CoreFoundation" "-framework Network")
add_dictate_unit_test(TARGET int8-gemv-test        TEST int8_gemv        SOURCES tests/unit/int8_gemv_test.cpp LIBS dictate_int8)
add_dictate_unit_test(TARGET ane-io-test           TEST ane_io           SOURCES tests/unit/ane_io_test.cpp LIBS dictate_ane_io)
add_dictate_unit_test(TARGET session-fsm-test      TEST session_fsm      SOURCES tests/unit/session_fsm_test.cpp INCLUDES src)
add_dictate_unit_test(TARGET spsc-queue-test       TEST spsc_queue       SOURCES tests/unit/spsc_queue_test.cpp LIBS dictate_core)
add_dictate_unit_test(TARGET long-audio-test       TEST long_audio       SOURCES tests/unit/long_audio_test.cpp LIBS dictate_asr)
add_dictate_unit_test(TARGET coverage-test         TEST coverage
  SOURCES tests/unit/coverage_test.cpp
  LIBS dictate_cohere_core)
add_dictate_unit_test(TARGET cohere-core-test      TEST cohere_core
  SOURCES tests/unit/cohere_core_test.cpp tests/unit/coreml_runtime_check.mm
  INCLUDES src
  DEFS ACCELERATE_NEW_LAPACK LIBS dictate_cohere_coreml dictate_cohere_core "-framework CoreML" "-framework Foundation")
# Real-bundle 2.0B Cohere decode passes exceed 60 s under ThreadSanitizer -j4 contention.
set_tests_properties(long_audio cohere_core PROPERTIES TIMEOUT 180)
add_dictate_unit_test(TARGET cohere-sanitizer-test TEST cohere_sanitizer SOURCES tests/unit/cohere_sanitizer_test.cpp
  DEFS ACCELERATE_NEW_LAPACK LIBS dictate_cohere_coreml dictate_cohere_core)
add_dictate_unit_test(TARGET ffi-test              TEST ffi              SOURCES tests/unit/ffi_test.cpp tests/unit/ffi_c11_abi_check.c LIBS dictate_ffi)
add_dictate_unit_test(TARGET batch-test            TEST batch            SOURCES tests/unit/batch_test.cpp src/cli/batch.cpp INCLUDES src LIBS dictate_asr dictate_platform)
add_dictate_unit_test(TARGET voice-commands-test   TEST voice_commands   SOURCES tests/unit/voice_commands_test.cpp LIBS dictate_core)
add_dictate_unit_test(TARGET diag-trace-test       TEST diag_trace       SOURCES tests/unit/diag_trace_test.cpp LIBS dictate_core)
add_dictate_unit_test(TARGET daemon-reactor-test   TEST daemon_reactor   SOURCES tests/unit/daemon_reactor_test.cpp LIBS dictate_daemon)

# Developer tool, not installed: batch and simulated-live transcription of WAVs as JSON lines, scored by ane-weights eval.
add_executable(eval-stream tools/eval_stream.cpp)
target_compile_options(eval-stream PRIVATE ${strict_flags} ${fsm_switch_flags})
target_link_libraries(eval-stream PRIVATE dictate_cohere_coreml)

find_package(Python3 3.11 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  file(GLOB_RECURSE DICTATE_COMPILE_RULE_INPUTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.mm"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/export/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/*.sh"
    "${CMAKE_CURRENT_SOURCE_DIR}/bench/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/.githooks/*"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/*.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/*.mm"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_coding_rules.py")
  set(DICTATE_RULES_STAMP "${CMAKE_BINARY_DIR}/CMakeFiles/dictate_coding_rules.stamp")
  add_custom_command(
    OUTPUT "${DICTATE_RULES_STAMP}"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_coding_rules.py"
    COMMAND "${CMAKE_COMMAND}" -E touch "${DICTATE_RULES_STAMP}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt" "${CMAKE_CURRENT_SOURCE_DIR}/CODING_RULES.md" ${DICTATE_COMPILE_RULE_INPUTS}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Enforcing compile-time architecture DAG, lock-free, and CODING_RULES invariants")
  add_custom_target(dictate_compile_rules_gate DEPENDS "${DICTATE_RULES_STAMP}")
  add_dependencies(dictate_core dictate_compile_rules_gate)
  add_test(NAME coding_rules
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_coding_rules.py)
  set_tests_properties(coding_rules PROPERTIES LABELS "unit" TIMEOUT 60)
  add_custom_target(arch-diagram
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/scripts/arch_diagram.py
            --export-html ${CMAKE_BINARY_DIR}/architecture/bedrock_atlas.html
            --export-svg  ${CMAKE_BINARY_DIR}/architecture/bedrock_atlas.svg
            --export-json ${CMAKE_BINARY_DIR}/architecture/bedrock_atlas.json
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Exporting ane-dictate Bedrock Layered Architecture Atlas (HTML/SVG/JSON)")
  add_test(NAME eval_stream_cli
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/eval_stream_modes_test.py cli
            $<TARGET_FILE:eval-stream>)
  set_tests_properties(eval_stream_cli PROPERTIES LABELS "integration" TIMEOUT 60)
  add_test(NAME eval_stream_modes
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/eval_stream_modes_test.py modes
            $<TARGET_FILE:eval-stream> ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sample_en.wav)
  set_tests_properties(eval_stream_modes PROPERTIES LABELS "integration;model" SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_test(NAME e2e_stream
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/e2e_stream_test.py
            --eval-stream $<TARGET_FILE:eval-stream>)
  set_tests_properties(e2e_stream PROPERTIES LABELS "integration;model" SKIP_RETURN_CODE 77 TIMEOUT 900)
  add_test(NAME transcribe_cli
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/transcribe_cli_test.py
            --ane-dictate $<TARGET_FILE:ane-dictate>)
  set_tests_properties(transcribe_cli PROPERTIES LABELS "integration;model" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

add_executable(e2e-ui-harness tests/integration/e2e_ui_harness.mm)
target_compile_options(e2e-ui-harness PRIVATE ${strict_flags} ${fsm_switch_flags})
target_link_libraries(e2e-ui-harness PRIVATE dictate_daemon dictate_cohere_coreml "-framework AppKit")
if(Python3_Interpreter_FOUND)
  add_test(NAME e2e_ui
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/e2e_ui_test.py
            --harness $<TARGET_FILE:e2e-ui-harness>
            --wav ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sample_en.wav)
  set_tests_properties(e2e_ui PROPERTIES LABELS "integration;model" SKIP_RETURN_CODE 77 TIMEOUT 600)
else()
  message(WARNING "Python3 >= 3.11 not found: coding_rules and Python-driven integration CTests are not registered")
endif()

# The pytest suite of the offline tooling (python/ane_weights, export/, bench/) using the global Python interpreter.
# Its real-model cases skip themselves without a downloaded model.
set(ANE_PYTEST_PYTHON "")
foreach(_cand python3.13 python3.12 python3)
  find_program(_ane_py_bin "${_cand}")
  if(_ane_py_bin)
    execute_process(COMMAND "${_ane_py_bin}" -c "import pytest" RESULT_VARIABLE _ane_pytest_rc OUTPUT_QUIET ERROR_QUIET)
    if(_ane_pytest_rc EQUAL 0)
      set(ANE_PYTEST_PYTHON "${_ane_py_bin}")
      break()
    endif()
    unset(_ane_py_bin CACHE)
  endif()
endforeach()
if(NOT ANE_PYTEST_PYTHON AND Python3_Interpreter_FOUND)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import pytest" RESULT_VARIABLE _ane_pytest_rc OUTPUT_QUIET ERROR_QUIET)
  if(_ane_pytest_rc EQUAL 0)
    set(ANE_PYTEST_PYTHON "${Python3_EXECUTABLE}")
  endif()
endif()
if(ANE_PYTEST_PYTHON)
  add_test(NAME pytest
    COMMAND ${ANE_PYTEST_PYTHON} -m pytest -q tests/python
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(pytest PROPERTIES LABELS "python" TIMEOUT 1800)
else()
  message(STATUS "pytest not found in global Python: the pytest suite (ctest -L python) is not registered")
endif()

# The share tree keeps the source layout, so python/ane_weights finds export/cohere_coreml.py and bench/latency.py
# two directories above itself in both.
install(TARGETS ane-dictate RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES export/cohere_coreml.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/export)
install(FILES bench/latency.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/bench)
install(FILES scripts/keymap.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/scripts)
install(PROGRAMS scripts/sign_local.sh
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/scripts)
install(DIRECTORY python/ane_weights
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/python
  PATTERN "__pycache__" EXCLUDE)
