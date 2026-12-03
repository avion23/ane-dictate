cmake_minimum_required(VERSION 3.28)
project(ane_dictate VERSION 0.8.0 LANGUAGES CXX OBJCXX)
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
include(GNUInstallDirs)
include(FetchContent)

set(ANE_NATIVE_SOURCE_DIR "" CACHE PATH "Local ane-native checkout to build instead of fetching the pinned commit")
if(ANE_NATIVE_SOURCE_DIR)
  set(FETCHCONTENT_SOURCE_DIR_ANE_NATIVE "${ANE_NATIVE_SOURCE_DIR}")
endif()
FetchContent_Declare(ane_native
  GIT_REPOSITORY https://github.com/avion23/ane-native.git
  GIT_TAG 68426f1dc3819e5149eeeae43b5a0adbf17b75b0
  EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(ane_native)
# Homebrew configures with CMAKE_BUILD_TYPE=None, which carries no optimization flags; the decoders are several times
# slower unoptimized.
set(release_flags $<$<OR:$<CONFIG:None>,$<CONFIG:>>:-O3 -DNDEBUG>)
set(strict_flags -Wall -Wextra -Wpedantic ${release_flags})
target_compile_options(ane_native PRIVATE ${release_flags})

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
  src/core/stream.cpp)
target_include_directories(dictate_core PUBLIC src)
target_compile_options(dictate_core PRIVATE ${strict_flags})

# 2. Shared NEON SDOT INT8 linear-algebra primitive (used by both Whistle and Parakeet CPU decoders).
add_library(dictate_int8 STATIC src/asr/int8_gemv.cpp)
target_include_directories(dictate_int8 PUBLIC src)
target_compile_options(dictate_int8 PRIVATE ${strict_flags})
target_compile_definitions(dictate_int8 PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_int8 PRIVATE "-framework Accelerate")

# 3a. Whistle ANE speech backend (MIL 1.3 / ane-native encoder + CPU INT8 decoder).
add_library(dictate_whistle STATIC
  src/asr/whistle/frontend.cpp
  src/asr/whistle/encoder.cpp
  src/asr/whistle/decoder.cpp
  src/asr/whistle/backend.cpp)
target_include_directories(dictate_whistle PUBLIC src)
target_compile_options(dictate_whistle PRIVATE ${strict_flags})
target_compile_definitions(dictate_whistle PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_whistle PUBLIC dictate_core PRIVATE dictate_int8 ane::ane_native "-framework Accelerate")

# 3b. Shared Parakeet core: safetensors reader, Accelerate mel, CPU INT8 TDT decoder, SentencePiece detokenizer.
add_library(dictate_parakeet_core STATIC src/asr/parakeet/common.cpp)
target_include_directories(dictate_parakeet_core PUBLIC src)
target_compile_options(dictate_parakeet_core PRIVATE ${strict_flags})
target_compile_definitions(dictate_parakeet_core PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_parakeet_core PUBLIC dictate_core dictate_int8 PRIVATE "-framework Accelerate")

# 3c. Parakeet TDT 0.6B v3 ANE backend (default; 0% GPU, MIL 1.3 W8A16/FP16 FastConformer on ANE + CPU INT8 decoder).
add_library(dictate_parakeet_ane STATIC src/asr/parakeet/parakeet_ane.cpp)
target_include_directories(dictate_parakeet_ane PUBLIC src)
target_compile_options(dictate_parakeet_ane PRIVATE ${strict_flags})
target_compile_definitions(dictate_parakeet_ane PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_parakeet_ane PUBLIC dictate_core PRIVATE dictate_parakeet_core ane::ane_native "-framework Accelerate")

# 3d. Parakeet TDT 0.6B v3 MLX GPU backend (optional C++20 module).
if(ANE_DICTATE_MLX AND MLX_FOUND)
  add_library(dictate_parakeet_mlx STATIC src/asr/parakeet/parakeet_mlx.cpp)
  target_include_directories(dictate_parakeet_mlx PUBLIC src)
  target_compile_features(dictate_parakeet_mlx PRIVATE cxx_std_20)
  target_compile_options(dictate_parakeet_mlx PRIVATE ${strict_flags})
  target_compile_definitions(dictate_parakeet_mlx PRIVATE ACCELERATE_NEW_LAPACK)
  target_link_libraries(dictate_parakeet_mlx PUBLIC dictate_core PRIVATE dictate_parakeet_core mlx "-framework Accelerate")
endif()

# 3. ASR facade: quiet-point chunking and backend factory.
add_library(dictate_asr STATIC src/asr/transcriber.cpp)
target_include_directories(dictate_asr PUBLIC src)
target_compile_options(dictate_asr PRIVATE ${strict_flags})
target_compile_definitions(dictate_asr PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(dictate_asr PUBLIC dictate_core PRIVATE dictate_whistle dictate_parakeet_ane "-framework Accelerate")
if(TARGET dictate_parakeet_mlx)
  target_link_libraries(dictate_asr PRIVATE dictate_parakeet_mlx)
  target_compile_definitions(dictate_asr PUBLIC ANE_DICTATE_MLX=1)
endif()

# 4. macOS platform adapters: CoreAudio recorder, CGEventTap hotkeys/typing, AppKit floating HUD. Zero ML deps.
add_library(dictate_platform STATIC
  src/platform/recorder.cpp
  src/platform/macos.cpp
  src/platform/hud.mm)
set_source_files_properties(src/platform/hud.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(dictate_platform PUBLIC src)
target_compile_options(dictate_platform PRIVATE ${strict_flags})
target_link_libraries(dictate_platform PUBLIC dictate_core
  PRIVATE "-framework AudioToolbox" "-framework AppKit" "-framework ApplicationServices"
          "-framework CoreFoundation" "-framework CoreGraphics" "-framework QuartzCore")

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
  src/cli/download.cpp)
target_compile_options(ane-dictate PRIVATE ${strict_flags})
target_compile_definitions(ane-dictate PRIVATE ANE_DICTATE_VERSION="${PROJECT_VERSION}")
target_link_libraries(ane-dictate PRIVATE dictate_daemon)
if(TARGET dictate_parakeet_mlx)
  # libmlx.dylib loads mlx.metallib from its own directory; the installed binary finds both there.
  set_target_properties(ane-dictate PROPERTIES INSTALL_RPATH "${MLX_LIBRARY_DIRS}")
endif()
# The embedded Info.plist names the microphone use for the macOS privacy prompt of the background service.
target_link_options(ane-dictate PRIVATE
  "LINKER:-sectcreate,__TEXT,__info_plist,${CMAKE_CURRENT_SOURCE_DIR}/src/platform/Info.plist")
set_property(TARGET ane-dictate APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/Info.plist")

enable_testing()
add_executable(stream-test tests/stream_test.cpp)
target_compile_options(stream-test PRIVATE ${strict_flags})
target_link_libraries(stream-test PRIVATE dictate_core)
add_test(NAME stream COMMAND stream-test)

add_executable(audio-test tests/audio_test.cpp)
target_compile_options(audio-test PRIVATE ${strict_flags})
target_link_libraries(audio-test PRIVATE dictate_core)
add_test(NAME audio COMMAND audio-test)

add_executable(config-test tests/config_test.cpp)
target_compile_options(config-test PRIVATE ${strict_flags})
target_link_libraries(config-test PRIVATE dictate_core)
add_test(NAME config COMMAND config-test)

# ipc.cpp alone: the line protocol needs none of the daemon's model or platform dependencies.
add_executable(ipc-test tests/ipc_test.cpp src/daemon/ipc.cpp)
target_include_directories(ipc-test PRIVATE src)
target_compile_options(ipc-test PRIVATE ${strict_flags})
add_test(NAME ipc COMMAND ipc-test)

add_executable(int8-gemv-test tests/int8_gemv_test.cpp)
target_compile_options(int8-gemv-test PRIVATE ${strict_flags})
target_link_libraries(int8-gemv-test PRIVATE dictate_int8)
add_test(NAME int8_gemv COMMAND int8-gemv-test)

add_executable(parakeet-core-test tests/parakeet_core_test.cpp)
target_compile_options(parakeet-core-test PRIVATE ${strict_flags})
target_link_libraries(parakeet-core-test PRIVATE dictate_parakeet_core)
add_test(NAME parakeet_core COMMAND parakeet-core-test)

install(TARGETS ane-dictate RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/export.py scripts/ir.py scripts/reference.py scripts/keymap.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/scripts)
