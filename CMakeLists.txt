cmake_minimum_required(VERSION 3.28)
project(ane_dictate VERSION 0.10.0 LANGUAGES C CXX OBJCXX)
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
include(FetchContent)

set(ANE_NATIVE_SOURCE_DIR "" CACHE PATH "Local ane-native checkout to build instead of fetching the pinned commit")
if(ANE_NATIVE_SOURCE_DIR)
  set(FETCHCONTENT_SOURCE_DIR_ANE_NATIVE "${ANE_NATIVE_SOURCE_DIR}")
endif()
FetchContent_Declare(ane_native
  GIT_REPOSITORY https://github.com/paoloanzn/ane-native.git
  GIT_TAG 68e7e97bb40931991853ea6e5422ca3f8bc36a57
  EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(ane_native)
# Upstream v0.2.0 lacks two fixes this project depends on (all MILBlob v2 record types; reclaiming the stage directory
# of a crashed process). The patch touches no CMake file, so it is applied after the subproject is configured. A tree
# that already carries it (a reconfigure, or the Homebrew formula's own apply) is left alone.
find_package(Git REQUIRED)
set(ane_native_patch "${CMAKE_CURRENT_SOURCE_DIR}/patches/ane-native-v0.2.0.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ane_native_patch}")
# The ceiling keeps git from resolving patch paths against a repository that merely contains the source directory.
get_filename_component(ane_native_parent "${ane_native_SOURCE_DIR}" DIRECTORY)
set(ane_native_apply ${CMAKE_COMMAND} -E env "GIT_CEILING_DIRECTORIES=${ane_native_parent}" "${GIT_EXECUTABLE}" apply)
execute_process(COMMAND ${ane_native_apply} --reverse --check "${ane_native_patch}"
  WORKING_DIRECTORY "${ane_native_SOURCE_DIR}" RESULT_VARIABLE ane_native_patched OUTPUT_QUIET ERROR_QUIET)
if(ane_native_patched EQUAL 0)
  message(STATUS "ane-native: patches/ane-native-v0.2.0.patch already applied")
else()
  execute_process(COMMAND ${ane_native_apply} "${ane_native_patch}"
    WORKING_DIRECTORY "${ane_native_SOURCE_DIR}" RESULT_VARIABLE ane_native_apply_result ERROR_VARIABLE ane_native_apply_error)
  if(NOT ane_native_apply_result EQUAL 0)
    message(FATAL_ERROR "ane-native: patches/ane-native-v0.2.0.patch neither applies to ${ane_native_SOURCE_DIR} nor is "
      "already applied there (expected upstream paoloanzn/ane-native 68e7e97 or v0.2.0):\n${ane_native_apply_error}")
  endif()
  message(STATUS "ane-native: applied patches/ane-native-v0.2.0.patch")
endif()
# Homebrew configures with CMAKE_BUILD_TYPE=None, which carries no optimization flags; the decoders are several times
# slower unoptimized.
set(release_flags $<$<OR:$<CONFIG:None>,$<CONFIG:>>:-O3 -DNDEBUG>)
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-Wfunction-effects" ANE_HAS_WFUNCTION_EFFECTS)
set(realtime_effect_flags $<$<BOOL:${ANE_HAS_WFUNCTION_EFFECTS}>:-Wfunction-effects>)
set(strict_flags -Wall -Wextra -Wpedantic -Wshadow -Werror ${realtime_effect_flags} ${release_flags})
target_compile_options(ane_native PRIVATE ${release_flags})

option(ANE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(ANE_SANITIZERS)
  set(sanitizer_flags -fsanitize=address,undefined -fno-omit-frame-pointer)
  add_compile_options(${sanitizer_flags})
  add_link_options(-fsanitize=address,undefined)
  target_compile_options(ane_native PRIVATE ${sanitizer_flags})
endif()

option(ANE_DICTATE_MLX "Enable optional MLX GPU Parakeet backend" ON)
if(ANE_DICTATE_MLX)
  if(EXISTS /opt/homebrew/opt/mlx)
    list(APPEND CMAKE_PREFIX_PATH /opt/homebrew/opt/mlx)
  endif()
  find_package(MLX CONFIG QUIET)
  if(NOT MLX_FOUND)
    message(WARNING "MLX not found (brew install mlx, or set CMAKE_PREFIX_PATH); building without parakeet-mlx (parakeet-ane remains default)")
  endif()
endif()

# 1. Pure domain core: ZERO macOS framework, GPU, ANE, or audio-hardware dependencies.
add_library(dictate_core STATIC
  src/core/audio_io.cpp
  src/core/config.cpp
  src/core/stream.cpp
  src/core/transcript.cpp)
target_include_directories(dictate_core PUBLIC src)
target_compile_options(dictate_core PRIVATE ${strict_flags})

# 2a. Portable ANE tensor & safetensors primitives (NEON FP16 conversions, 4x4 block transpose, SafetensorsFile).
# Zero private ANE or macOS-only dependencies; shared by Whistle, Parakeet, and ane-dictate-ios.
add_library(dictate_ane_io STATIC
  src/ane/fp16.cpp
  src/ane/safetensors.cpp)
target_include_directories(dictate_ane_io PUBLIC src)
target_compile_options(dictate_ane_io PRIVATE ${strict_flags})

# 2b. macOS direct ANE MIL 1.3 IR & canonical MILBlob v2 packer (0xdeadbeef 64B-aligned records, < 4 GiB - 1 cap).
add_library(dictate_ane_ir STATIC
  src/ane/mil_blob.cpp
  src/ane/mil_ir.cpp)
target_include_directories(dictate_ane_ir PUBLIC src)
target_compile_options(dictate_ane_ir PRIVATE ${strict_flags})
target_compile_definitions(dictate_ane_ir PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_ane_ir PUBLIC dictate_ane_io PRIVATE "-framework Accelerate")

# 2c. Shared NEON SDOT INT8 linear-algebra primitive (used by both Whistle and Parakeet CPU decoders).
add_library(dictate_int8 STATIC src/asr/int8_gemv.cpp)
target_include_directories(dictate_int8 PUBLIC src)
target_compile_options(dictate_int8 PRIVATE ${strict_flags})
target_compile_definitions(dictate_int8 PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_int8 PRIVATE "-framework Accelerate")

# 3a. Whistle ANE speech backend (MIL 1.3 / ane-native FP16 encoder + CPU INT8 decoder).
add_library(dictate_whistle STATIC
  src/asr/whistle/frontend.cpp
  src/asr/whistle/encoder.cpp
  src/asr/whistle/decoder.cpp
  src/asr/whistle/backend.cpp)
target_include_directories(dictate_whistle PUBLIC src)
target_compile_options(dictate_whistle PRIVATE ${strict_flags})
target_compile_definitions(dictate_whistle PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_whistle PUBLIC dictate_core PRIVATE dictate_ane_io dictate_int8 ane::ane_native "-framework Accelerate")

# 3b. Shared Parakeet core: Accelerate mel, vocab parser, Aho-Corasick hotwords, CPU INT8 TDT decoder, SentencePiece.
add_library(dictate_parakeet_core STATIC
  src/asr/parakeet/frontend.cpp
  src/asr/parakeet/vocab_config.cpp
  src/asr/parakeet/hotwords.cpp
  src/asr/parakeet/tdt_decoder.cpp
  src/asr/parakeet/common.cpp)
target_include_directories(dictate_parakeet_core PUBLIC src)
target_compile_options(dictate_parakeet_core PRIVATE ${strict_flags})
target_compile_definitions(dictate_parakeet_core PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_parakeet_core PUBLIC dictate_core dictate_ane_io dictate_int8 PRIVATE "-framework Accelerate")

# 3c. Parakeet TDT 0.6B v3 ANE backend (default; 0% GPU, MIL 1.3 W8A16/FP16 FastConformer on ANE + CPU INT8 decoder).
add_library(dictate_parakeet_ane STATIC
  src/asr/parakeet/parakeet_ane.cpp)
target_include_directories(dictate_parakeet_ane PUBLIC src)
target_compile_options(dictate_parakeet_ane PRIVATE ${strict_flags})
target_compile_definitions(dictate_parakeet_ane PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_parakeet_ane PUBLIC dictate_core PRIVATE dictate_parakeet_core dictate_ane_ir ane::ane_native "-framework Accelerate")

# 3c2. Parakeet TDT 0.6B v3 CoreML ANE backend (CoreML ANE encoder + CPU INT8 decoder).
add_library(dictate_parakeet_coreml STATIC src/asr/parakeet/parakeet_coreml.mm)
set_source_files_properties(src/asr/parakeet/parakeet_coreml.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(dictate_parakeet_coreml PUBLIC src)
target_compile_options(dictate_parakeet_coreml PRIVATE ${strict_flags})
target_compile_definitions(dictate_parakeet_coreml PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_parakeet_coreml PUBLIC dictate_core
  PRIVATE dictate_parakeet_core "-framework CoreML" "-framework Foundation" "-framework Accelerate")

# 3c3. Cohere Transcribe 2.0 Nano CoreML ANE backend (CoreML ANE encoder + CPU INT8 4L GQA/SwiGLU decoder, 0% GPU).
add_library(dictate_cohere_core STATIC src/asr/cohere/cohere_cpu.cpp)
target_include_directories(dictate_cohere_core PUBLIC src)
target_compile_options(dictate_cohere_core PRIVATE ${strict_flags})
target_compile_definitions(dictate_cohere_core PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_cohere_core PUBLIC dictate_core dictate_ane_io dictate_int8 PRIVATE "-framework Accelerate")

add_library(dictate_cohere_coreml STATIC src/asr/cohere/cohere_coreml.mm)
set_source_files_properties(src/asr/cohere/cohere_coreml.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(dictate_cohere_coreml PUBLIC src)
target_compile_options(dictate_cohere_coreml PRIVATE ${strict_flags})
target_compile_definitions(dictate_cohere_coreml PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_cohere_coreml PUBLIC dictate_core
  PRIVATE dictate_cohere_core "-framework CoreML" "-framework Foundation" "-framework Accelerate")

# 3d. Parakeet TDT 0.6B v3 MLX GPU backend (optional C++20 module).
if(ANE_DICTATE_MLX AND MLX_FOUND)
  add_library(dictate_parakeet_mlx STATIC src/asr/parakeet/parakeet_mlx.cpp)
  target_include_directories(dictate_parakeet_mlx PUBLIC src)
  target_compile_features(dictate_parakeet_mlx PRIVATE cxx_std_20)
  target_compile_options(dictate_parakeet_mlx PRIVATE ${strict_flags})
  target_compile_definitions(dictate_parakeet_mlx PRIVATE ACCELERATE_NEW_LAPACK)
  target_link_libraries(dictate_parakeet_mlx PUBLIC dictate_core PRIVATE dictate_parakeet_core mlx "-framework Accelerate")
endif()

# 3. ASR facade: canonical bundle manifest inspection, quiet-point chunking, and backend factory.
add_library(dictate_asr STATIC src/asr/bundle_manifest.cpp src/asr/transcriber.cpp src/asr/long_audio.cpp)
target_include_directories(dictate_asr PUBLIC src)
target_compile_options(dictate_asr PRIVATE ${strict_flags})
target_link_libraries(dictate_asr PUBLIC dictate_core PRIVATE dictate_whistle dictate_parakeet_ane dictate_parakeet_coreml dictate_cohere_coreml)
if(TARGET dictate_parakeet_mlx)
  target_link_libraries(dictate_asr PRIVATE dictate_parakeet_mlx)
  target_compile_definitions(dictate_asr PUBLIC ANE_DICTATE_MLX=1)
endif()

# 3e. Narrow C99 Hourglass FFI (CoreML-only portable boundary consumed by iOS bridge and C11 callers).
add_library(dictate_ffi STATIC src/ffi/dictate_ffi.cpp)
target_include_directories(dictate_ffi PUBLIC src)
target_compile_options(dictate_ffi PRIVATE ${strict_flags})
target_link_libraries(dictate_ffi PUBLIC dictate_core PRIVATE dictate_asr dictate_parakeet_coreml dictate_cohere_coreml)

# 4. macOS platform adapters: CoreAudio recorder, CGEventTap hotkeys/typing, AppKit floating HUD. Zero ML deps.
add_library(dictate_platform STATIC
  src/platform/recorder.cpp
  src/platform/audio_file.cpp
  src/platform/macos.cpp
  src/platform/hud.mm)
set_source_files_properties(src/platform/hud.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(dictate_platform PUBLIC src)
target_compile_options(dictate_platform PRIVATE ${strict_flags})
target_link_libraries(dictate_platform PUBLIC dictate_core
  PRIVATE "-framework AudioToolbox" "-framework CoreAudio" "-framework AppKit" "-framework ApplicationServices"
          "-framework Carbon" "-framework CoreFoundation" "-framework CoreGraphics" "-framework QuartzCore")

# 5. Daemon: Unix domain socket IPC + kqueue reactor + live dictation FSM.
add_library(dictate_daemon STATIC
  src/daemon/ipc.cpp
  src/daemon/server.cpp)
target_include_directories(dictate_daemon PUBLIC src)
target_compile_options(dictate_daemon PRIVATE ${strict_flags})
target_link_libraries(dictate_daemon PUBLIC dictate_core dictate_asr dictate_platform)

# 6. CLI composition root & model provisioning.
add_executable(ane-dictate
  src/cli/main.cpp
  src/cli/batch.cpp
  src/cli/download.mm)
set_source_files_properties(src/cli/download.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_compile_options(ane-dictate PRIVATE ${strict_flags})
target_compile_definitions(ane-dictate PRIVATE ANE_DICTATE_VERSION="${PROJECT_VERSION}")
target_link_libraries(ane-dictate PRIVATE dictate_daemon "-framework Foundation" "-framework Network")
if(TARGET dictate_parakeet_mlx)
  # libmlx.dylib loads mlx.metallib from its own directory; the installed binary finds both there.
  set_target_properties(ane-dictate PROPERTIES INSTALL_RPATH "${MLX_LIBRARY_DIRS}")
endif()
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

add_executable(parakeet-core-test
  tests/unit/parakeet_core_test.cpp)
target_compile_options(parakeet-core-test PRIVATE ${strict_flags})
target_compile_definitions(parakeet-core-test PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(parakeet-core-test PRIVATE
  dictate_asr $<COMPILE_ONLY:dictate_ane_ir> $<COMPILE_ONLY:dictate_parakeet_core> $<COMPILE_ONLY:ane::ane_native>)
add_test(NAME parakeet_core COMMAND parakeet-core-test)

add_executable(session-fsm-test tests/unit/session_fsm_test.cpp)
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

set_tests_properties(stream audio sample_window recorder config ipc transcript download int8_gemv parakeet_core
  cohere_core cohere_sanitizer ffi batch session_fsm spsc_queue long_audio PROPERTIES LABELS "unit")

# Developer tool, not installed: batch and simulated-live transcription of WAVs as JSON lines, scored by ane-weights eval.
add_executable(eval-stream tools/eval_stream.cpp)
target_compile_options(eval-stream PRIVATE ${strict_flags})
target_link_libraries(eval-stream PRIVATE dictate_asr)
# The --mode parser runs everywhere; the single-load equivalence of --mode both needs a downloaded model and is
# skipped (exit 77) without one.
find_package(Python3 3.11 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME coding_rules
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_coding_rules.py)
  set_tests_properties(coding_rules PROPERTIES LABELS "unit")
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

# The share tree keeps the source layout, so python/ane_weights finds export/parakeet_coreml.py and bench/latency.py
# two directories above itself in both.
install(TARGETS ane-dictate RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES export/whistle/export.py export/whistle/ir.py export/whistle/reference.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/export/whistle)
install(FILES export/parakeet_coreml.py export/cohere_coreml.py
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
