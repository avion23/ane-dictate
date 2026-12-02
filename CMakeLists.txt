cmake_minimum_required(VERSION 3.28)
project(ane_dictate VERSION 0.6.0 LANGUAGES CXX OBJCXX)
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
  GIT_TAG bbca4b4d22712a670e1c54baa832d9350f84440e
  EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(ane_native)
# Homebrew configures with CMAKE_BUILD_TYPE=None, which carries no optimization flags; the decoder is several times
# slower unoptimized.
set(release_flags $<$<OR:$<CONFIG:None>,$<CONFIG:>>:-O3 -DNDEBUG>)
target_compile_options(ane_native PRIVATE ${release_flags})

option(ANE_DICTATE_MLX "Enable MLX Parakeet backend" ON)
if(ANE_DICTATE_MLX)
  if(EXISTS /opt/homebrew/opt/mlx)
    list(APPEND CMAKE_PREFIX_PATH /opt/homebrew/opt/mlx)
  endif()
  find_package(MLX CONFIG QUIET)
  if(NOT MLX_FOUND)
    message(WARNING "MLX not found (brew install mlx, or set CMAKE_PREFIX_PATH); building without the Parakeet backend")
  endif()
endif()

add_executable(ane-dictate src/main.cpp src/config.cpp src/server.cpp src/audio.cpp src/stream.cpp src/macos.cpp
  src/hud.mm src/transcriber.cpp src/backend_whistle.cpp src/frontend.cpp src/encoder.cpp src/decoder.cpp)
set_source_files_properties(src/hud.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_compile_definitions(ane-dictate PRIVATE ACCELERATE_NEW_LAPACK ANE_DICTATE_VERSION="${PROJECT_VERSION}")
if(ANE_DICTATE_MLX AND MLX_FOUND)
  # MLX needs C++20; it stays inside this library, whose header is C++17.
  add_library(parakeet_mlx STATIC src/parakeet_mlx.cpp)
  target_compile_features(parakeet_mlx PRIVATE cxx_std_20)
  target_compile_options(parakeet_mlx PRIVATE -Wall -Wextra -Wpedantic ${release_flags})
  target_compile_definitions(parakeet_mlx PRIVATE ACCELERATE_NEW_LAPACK)
  target_link_libraries(parakeet_mlx PRIVATE mlx "-framework Accelerate")
  target_link_libraries(ane-dictate PRIVATE parakeet_mlx)
  target_compile_definitions(ane-dictate PRIVATE ANE_DICTATE_MLX=1)
  # libmlx.dylib loads mlx.metallib from its own directory; the installed binary finds both there.
  set_target_properties(ane-dictate PROPERTIES INSTALL_RPATH "${MLX_LIBRARY_DIRS}")
endif()
target_compile_options(ane-dictate PRIVATE -Wall -Wextra -Wpedantic ${release_flags})
# The embedded Info.plist names the microphone use for the macOS privacy prompt of the background service.
target_link_options(ane-dictate PRIVATE
  "LINKER:-sectcreate,__TEXT,__info_plist,${CMAKE_CURRENT_SOURCE_DIR}/src/Info.plist")
set_property(TARGET ane-dictate APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/Info.plist")
target_link_libraries(ane-dictate PRIVATE ane::ane_native
  "-framework Accelerate" "-framework AppKit" "-framework AudioToolbox" "-framework CoreFoundation"
  "-framework ApplicationServices" "-framework CoreGraphics" "-framework QuartzCore")

enable_testing()
add_executable(stream-test tests/stream_test.cpp src/stream.cpp)
target_include_directories(stream-test PRIVATE src)
target_compile_options(stream-test PRIVATE -Wall -Wextra -Wpedantic ${release_flags})
add_test(NAME stream COMMAND stream-test)

add_executable(audio-test tests/audio_test.cpp src/audio.cpp)
target_include_directories(audio-test PRIVATE src)
target_compile_options(audio-test PRIVATE -Wall -Wextra -Wpedantic ${release_flags})
target_link_libraries(audio-test PRIVATE "-framework AudioToolbox")
add_test(NAME audio COMMAND audio-test)

add_executable(config-test tests/config_test.cpp src/config.cpp)
target_include_directories(config-test PRIVATE src)
target_compile_options(config-test PRIVATE -Wall -Wextra -Wpedantic ${release_flags})
add_test(NAME config COMMAND config-test)

install(TARGETS ane-dictate RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/export.py scripts/ir.py scripts/reference.py scripts/keymap.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/scripts)
