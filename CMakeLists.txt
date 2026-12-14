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
include(CheckCXXCompilerFlag)
include(CheckOBJCXXCompilerFlag)
check_cxx_compiler_flag("-Wfunction-effects" ANE_HAS_WFUNCTION_EFFECTS)
check_cxx_compiler_flag("-Wunreachable-code" ANE_HAS_WUNREACHABLE_CODE)
check_cxx_compiler_flag("-Wcovered-switch-default" ANE_HAS_WCOVERED_SWITCH_DEFAULT)
check_cxx_compiler_flag("-Wswitch-enum" ANE_HAS_WSWITCH_ENUM)
check_cxx_compiler_flag("-Wglobal-constructors" ANE_HAS_WGLOBAL_CONSTRUCTORS)
check_objcxx_compiler_flag("-Warc-repeated-use-of-weak" ANE_HAS_WARC_REPEATED_USE_OF_WEAK)
check_objcxx_compiler_flag("-Wimplicit-retain-self" ANE_HAS_WIMPLICIT_RETAIN_SELF)
set(realtime_effect_flags $<$<BOOL:${ANE_HAS_WFUNCTION_EFFECTS}>:-Wfunction-effects>)
set(unreachable_code_flags $<$<BOOL:${ANE_HAS_WUNREACHABLE_CODE}>:-Wunreachable-code>)
set(covered_switch_flags $<$<BOOL:${ANE_HAS_WCOVERED_SWITCH_DEFAULT}>:-Wcovered-switch-default>)
set(global_ctor_flags $<$<AND:$<COMPILE_LANGUAGE:CXX,OBJCXX>,$<BOOL:${ANE_HAS_WGLOBAL_CONSTRUCTORS}>>:-Wglobal-constructors>)
set(objcxx_arc_flags
  $<$<AND:$<COMPILE_LANGUAGE:OBJCXX>,$<BOOL:${ANE_HAS_WARC_REPEATED_USE_OF_WEAK}>>:-Warc-repeated-use-of-weak>
  $<$<AND:$<COMPILE_LANGUAGE:OBJCXX>,$<BOOL:${ANE_HAS_WIMPLICIT_RETAIN_SELF}>>:-Wimplicit-retain-self>)
set(fsm_switch_flags $<$<BOOL:${ANE_HAS_WSWITCH_ENUM}>:-Wswitch-enum>)
set(strict_flags
  -Wall -Wextra -Wpedantic -Wshadow -Werror
  ${realtime_effect_flags}
  ${unreachable_code_flags}
  ${covered_switch_flags}
  ${global_ctor_flags}
  ${objcxx_arc_flags}
  ${release_flags})

option(ANE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(ANE_SANITIZERS)
  set(sanitizer_flags -fsanitize=address,undefined -fno-omit-frame-pointer)
  add_compile_options(${sanitizer_flags})
  add_link_options(-fsanitize=address,undefined)
endif()

# 1. Pure domain core: ZERO macOS framework, GPU, ANE, or audio-hardware dependencies.
add_library(dictate_core STATIC
  src/core/audio_io.cpp
  src/core/config.cpp
  src/core/diag_trace.cpp
  src/core/stream.cpp
  src/core/transcript.cpp
  src/core/voice_commands.cpp)
target_include_directories(dictate_core PUBLIC src)
target_compile_options(dictate_core PRIVATE ${strict_flags} ${fsm_switch_flags})

# 2a. Portable ANE tensor & safetensors primitives (NEON FP16 conversions, 4x4 block transpose, SafetensorsFile).
# Zero private ANE or macOS-only dependencies; shared by Cohere CoreML and ane-dictate-ios.
add_library(dictate_ane_io STATIC
  src/ane/fp16.cpp
  src/ane/safetensors.cpp)
target_include_directories(dictate_ane_io PUBLIC src)
target_compile_options(dictate_ane_io PRIVATE ${strict_flags} ${fsm_switch_flags})

# 2b. Shared NEON SDOT INT8 linear-algebra primitive (used by the Cohere CPU decoder).
add_library(dictate_int8 STATIC src/asr/int8_gemv.cpp)
target_include_directories(dictate_int8 PUBLIC src)
target_compile_options(dictate_int8 PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_int8 PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_int8 PRIVATE "-framework Accelerate")

# 3a. Cohere Transcribe 2.0 CoreML ANE backend (CoreML ANE encoder + CPU INT8 GQA/SwiGLU decoder, 0% GPU).
add_library(dictate_cohere_core STATIC src/asr/cohere/cohere_cpu.cpp)
target_include_directories(dictate_cohere_core PUBLIC src)
target_compile_options(dictate_cohere_core PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_cohere_core PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_cohere_core PUBLIC dictate_core dictate_ane_io dictate_int8 PRIVATE "-framework Accelerate")

add_library(dictate_cohere_coreml STATIC src/asr/cohere/cohere_coreml.mm)
set_source_files_properties(src/asr/cohere/cohere_coreml.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(dictate_cohere_coreml PUBLIC src)
target_compile_options(dictate_cohere_coreml PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(dictate_cohere_coreml PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_cohere_coreml PUBLIC dictate_core
  PRIVATE dictate_cohere_core "-framework CoreML" "-framework Foundation" "-framework Accelerate")

# 3. ASR facade: canonical bundle manifest inspection, quiet-point chunking, and backend factory.
add_library(dictate_asr STATIC src/asr/bundle_manifest.cpp src/asr/transcriber.cpp src/asr/long_audio.cpp)
target_include_directories(dictate_asr PUBLIC src)
target_compile_options(dictate_asr PRIVATE ${strict_flags} ${fsm_switch_flags})
target_link_libraries(dictate_asr PUBLIC dictate_core PRIVATE dictate_cohere_coreml)

# 3b. Narrow C99 Hourglass FFI (CoreML-only portable boundary consumed by iOS bridge and C11 callers).
add_library(dictate_ffi STATIC src/ffi/dictate_ffi.cpp)
target_include_directories(dictate_ffi PUBLIC src)
target_compile_options(dictate_ffi PRIVATE ${strict_flags} ${fsm_switch_flags})
target_link_libraries(dictate_ffi PUBLIC dictate_core PRIVATE dictate_asr dictate_cohere_coreml)

# 4. macOS platform adapters: CoreAudio recorder, CGEventTap hotkeys/typing, AppKit floating HUD. Zero ML deps.
add_library(dictate_platform STATIC
  src/platform/recorder.cpp
  src/platform/audio_file.cpp
  src/platform/macos.cpp
  src/platform/hud.mm)
set_source_files_properties(src/platform/recorder.cpp PROPERTIES COMPILE_OPTIONS "${fsm_switch_flags}")
set_source_files_properties(src/platform/audio_file.cpp PROPERTIES COMPILE_OPTIONS "${fsm_switch_flags}")
set_source_files_properties(src/platform/hud.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;${fsm_switch_flags}")
target_include_directories(dictate_platform PUBLIC src)
target_compile_options(dictate_platform PRIVATE ${strict_flags})
target_link_libraries(dictate_platform PUBLIC dictate_core
  PRIVATE "-framework AudioToolbox" "-framework CoreAudio" "-framework AppKit" "-framework ApplicationServices"
          "-framework Carbon" "-framework CoreFoundation" "-framework CoreGraphics" "-framework QuartzCore"
          "-framework Security")

# 5. Daemon: Unix domain socket IPC + kqueue reactor + live dictation FSM.
add_library(dictate_daemon STATIC
  src/daemon/ipc.cpp
  src/daemon/server.cpp)
target_include_directories(dictate_daemon PUBLIC src)
target_compile_options(dictate_daemon PRIVATE ${strict_flags} ${fsm_switch_flags})
target_link_libraries(dictate_daemon PUBLIC dictate_core dictate_asr dictate_platform)

# 6. CLI composition root & model provisioning.
add_executable(ane-dictate
  src/cli/main.cpp
  src/cli/batch.cpp
  src/cli/download.mm)
set_source_files_properties(src/cli/download.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_compile_options(ane-dictate PRIVATE ${strict_flags} ${fsm_switch_flags})
target_compile_definitions(ane-dictate PRIVATE ANE_DICTATE_VERSION="${PROJECT_VERSION}")
target_link_libraries(ane-dictate PRIVATE dictate_daemon "-framework Foundation" "-framework Network")
# The embedded Info.plist names the microphone use for the macOS privacy prompt of the background service.
target_link_options(ane-dictate PRIVATE
  "LINKER:-sectcreate,__TEXT,__info_plist,${CMAKE_CURRENT_SOURCE_DIR}/src/platform/Info.plist")
set_property(TARGET ane-dictate APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/Info.plist")

# Tests carry CTest labels: "unit" (C++, no model, no device), "integration" (drive a built binary from Python),
# "python" (the pytest suite of the offline tooling) and "model" (skipped, exit 77, without a downloaded model).
enable_testing()
add_executable(stream-test tests/unit/stream_test.cpp)
target_compile_options(stream-test PRIVATE ${strict_flags})
target_link_libraries(stream-test PRIVATE dictate_core)
add_test(NAME stream COMMAND stream-test)

add_executable(audio-test tests/unit/audio_test.cpp)
target_compile_options(audio-test PRIVATE ${strict_flags})
target_link_libraries(audio-test PRIVATE dictate_core)
add_test(NAME audio COMMAND audio-test)

add_executable(sample-window-test tests/unit/sample_window_test.cpp)
target_compile_options(sample-window-test PRIVATE ${strict_flags})
target_link_libraries(sample-window-test PRIVATE dictate_core)
add_test(NAME sample_window COMMAND sample-window-test)

# The event that drives a live session. The registered test needs no audio device; "recorder-test --device" records.
add_executable(recorder-test tests/unit/recorder_test.cpp)
target_compile_options(recorder-test PRIVATE ${strict_flags})
target_link_libraries(recorder-test PRIVATE dictate_platform)
add_test(NAME recorder COMMAND recorder-test)

add_executable(config-test tests/unit/config_test.cpp)
target_compile_options(config-test PRIVATE ${strict_flags})
target_link_libraries(config-test PRIVATE dictate_core)
add_test(NAME config COMMAND config-test)

# ipc.cpp alone: the line protocol needs none of the daemon's model or platform dependencies.
add_executable(ipc-test tests/unit/ipc_test.cpp src/daemon/ipc.cpp)
target_include_directories(ipc-test PRIVATE src)
target_compile_options(ipc-test PRIVATE ${strict_flags})
add_test(NAME ipc COMMAND ipc-test)

add_executable(transcript-test tests/unit/transcript_test.cpp)
target_compile_options(transcript-test PRIVATE ${strict_flags})
target_link_libraries(transcript-test PRIVATE dictate_core)
add_test(NAME transcript COMMAND transcript-test)

# download.mm + bundle_manifest.cpp: manifest parsing, SHA-256 verification, atomic staging, backup exclusion, and URLs.
add_executable(download-test tests/unit/download_test.cpp src/cli/download.mm src/asr/bundle_manifest.cpp)
set_source_files_properties(src/cli/download.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(download-test PRIVATE src)
target_compile_options(download-test PRIVATE ${strict_flags})
target_link_libraries(download-test PRIVATE "-framework Foundation" "-framework CoreFoundation" "-framework Network")
add_test(NAME download COMMAND download-test)

add_executable(int8-gemv-test tests/unit/int8_gemv_test.cpp)
target_compile_options(int8-gemv-test PRIVATE ${strict_flags})
target_link_libraries(int8-gemv-test PRIVATE dictate_int8)
add_test(NAME int8_gemv COMMAND int8-gemv-test)

add_executable(ane-io-test tests/unit/ane_io_test.cpp)
target_compile_options(ane-io-test PRIVATE ${strict_flags})
target_link_libraries(ane-io-test PRIVATE dictate_ane_io)
add_test(NAME ane_io COMMAND ane-io-test)

add_executable(session-fsm-test tests/unit/session_fsm_test.cpp)
set_source_files_properties(tests/unit/session_fsm_test.cpp PROPERTIES COMPILE_OPTIONS "${fsm_switch_flags}")
target_include_directories(session-fsm-test PRIVATE src)
target_compile_options(session-fsm-test PRIVATE ${strict_flags})
add_test(NAME session_fsm COMMAND session-fsm-test)

add_executable(spsc-queue-test tests/unit/spsc_queue_test.cpp)
target_compile_options(spsc-queue-test PRIVATE ${strict_flags})
target_link_libraries(spsc-queue-test PRIVATE dictate_core)
add_test(NAME spsc_queue COMMAND spsc-queue-test)

# transcribe_long() with a model that hears tone bursts: two hours of audio that is never held whole.
add_executable(long-audio-test tests/unit/long_audio_test.cpp)
target_compile_options(long-audio-test PRIVATE ${strict_flags})
target_link_libraries(long-audio-test PRIVATE dictate_asr)
add_test(NAME long_audio COMMAND long-audio-test)

add_executable(cohere-core-test tests/unit/cohere_core_test.cpp)
target_compile_options(cohere-core-test PRIVATE ${strict_flags})
target_compile_definitions(cohere-core-test PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(cohere-core-test PRIVATE dictate_asr $<COMPILE_ONLY:dictate_cohere_core>)
add_test(NAME cohere_core COMMAND cohere-core-test)

add_executable(cohere-sanitizer-test tests/unit/cohere_sanitizer_test.cpp)
target_compile_options(cohere-sanitizer-test PRIVATE ${strict_flags})
target_compile_definitions(cohere-sanitizer-test PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(cohere-sanitizer-test PRIVATE dictate_asr $<COMPILE_ONLY:dictate_cohere_core>)
add_test(NAME cohere_sanitizer COMMAND cohere-sanitizer-test)

add_executable(ffi-test tests/unit/ffi_test.cpp tests/unit/ffi_c11_abi_check.c)
target_compile_options(ffi-test PRIVATE ${strict_flags})
target_link_libraries(ffi-test PRIVATE dictate_ffi dictate_asr)
add_test(NAME ffi COMMAND ffi-test)

add_executable(batch-test tests/unit/batch_test.cpp src/cli/batch.cpp)
target_include_directories(batch-test PRIVATE src)
target_compile_options(batch-test PRIVATE ${strict_flags})
target_link_libraries(batch-test PRIVATE dictate_asr dictate_platform)
add_test(NAME batch COMMAND batch-test)

add_executable(voice-commands-test tests/unit/voice_commands_test.cpp)
target_compile_options(voice-commands-test PRIVATE ${strict_flags})
target_link_libraries(voice-commands-test PRIVATE dictate_core)
add_test(NAME voice_commands COMMAND voice-commands-test)

add_executable(diag-trace-test tests/unit/diag_trace_test.cpp)
target_compile_options(diag-trace-test PRIVATE ${strict_flags})
target_link_libraries(diag-trace-test PRIVATE dictate_core)
add_test(NAME diag_trace COMMAND diag-trace-test)

add_executable(daemon-reactor-test tests/unit/daemon_reactor_test.cpp)
target_compile_options(daemon-reactor-test PRIVATE ${strict_flags})
target_link_libraries(daemon-reactor-test PRIVATE dictate_daemon)
add_test(NAME daemon_reactor COMMAND daemon-reactor-test)

set_tests_properties(stream audio sample_window recorder config ipc transcript download int8_gemv ane_io
  cohere_core cohere_sanitizer ffi batch session_fsm spsc_queue long_audio voice_commands diag_trace daemon_reactor
  PROPERTIES LABELS "unit" TIMEOUT 60)

# Developer tool, not installed: batch and simulated-live transcription of WAVs as JSON lines, scored by ane-weights eval.
add_executable(eval-stream tools/eval_stream.cpp)
target_compile_options(eval-stream PRIVATE ${strict_flags} ${fsm_switch_flags})
target_link_libraries(eval-stream PRIVATE dictate_asr)
# The --mode parser runs everywhere; the single-load equivalence of --mode both needs a downloaded model and is
# skipped (exit 77) without one.
find_package(Python3 3.11 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME coding_rules
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_coding_rules.py)
  set_tests_properties(coding_rules PROPERTIES LABELS "unit" TIMEOUT 60)
  add_test(NAME eval_stream_cli
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/eval_stream_modes_test.py cli
            $<TARGET_FILE:eval-stream>)
  set_tests_properties(eval_stream_cli PROPERTIES LABELS "integration")
  add_test(NAME eval_stream_modes
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/eval_stream_modes_test.py modes
            $<TARGET_FILE:eval-stream> ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sample_en.wav)
  set_tests_properties(eval_stream_modes PROPERTIES LABELS "integration;model" SKIP_RETURN_CODE 77 TIMEOUT 600)
  # Real speech (synthesized with say) across pauses and abrupt stops through the real model; skipped without one.
  add_test(NAME e2e_stream
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/e2e_stream_test.py
            --eval-stream $<TARGET_FILE:eval-stream>)
  set_tests_properties(e2e_stream PROPERTIES LABELS "integration;model" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

if(Python3_Interpreter_FOUND)
  # 'ane-dictate transcribe' on real speech in seven containers, five formats and a 45-minute recording.
  add_test(NAME transcribe_cli
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/transcribe_cli_test.py
            --ane-dictate $<TARGET_FILE:ane-dictate>)
  set_tests_properties(transcribe_cli PROPERTIES LABELS "integration;model" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

add_executable(e2e-ui-harness tests/integration/e2e_ui_harness.mm)
set_source_files_properties(tests/integration/e2e_ui_harness.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_compile_options(e2e-ui-harness PRIVATE ${strict_flags})
target_link_libraries(e2e-ui-harness PRIVATE dictate_daemon "-framework AppKit")
if(Python3_Interpreter_FOUND)
  add_test(NAME e2e_ui
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/e2e_ui_test.py
            --harness $<TARGET_FILE:e2e-ui-harness>
            --wav ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sample_en.wav)
  set_tests_properties(e2e_ui PROPERTIES LABELS "integration;model" SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()

# The pytest suite of the offline tooling (python/ane_weights, export/, bench/), in the project environment uv
# builds from pyproject.toml. Its real-model cases skip themselves without a downloaded model.
find_program(UV_EXECUTABLE uv)
if(UV_EXECUTABLE)
  add_test(NAME pytest
    COMMAND ${UV_EXECUTABLE} run pytest -q tests/python
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(pytest PROPERTIES LABELS "python" TIMEOUT 1800)
else()
  message(STATUS "uv not found: the pytest suite (ctest -L python) is not registered")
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
