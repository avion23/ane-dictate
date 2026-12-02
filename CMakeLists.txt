cmake_minimum_required(VERSION 3.28)
project(ane_dictate VERSION 0.1.0 LANGUAGES CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  message(FATAL_ERROR "ane-dictate requires macOS on Apple silicon (arm64)")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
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

add_executable(ane-dictate src/main.cpp src/server.cpp src/audio.cpp src/stream.cpp src/macos.cpp
  src/frontend.cpp src/encoder.cpp src/decoder.cpp)
target_compile_definitions(ane-dictate PRIVATE ACCELERATE_NEW_LAPACK ANE_DICTATE_VERSION="${PROJECT_VERSION}")
target_compile_options(ane-dictate PRIVATE -Wall -Wextra -Wpedantic ${release_flags})
# The embedded Info.plist names the microphone use for the macOS privacy prompt of the background service.
target_link_options(ane-dictate PRIVATE
  "LINKER:-sectcreate,__TEXT,__info_plist,${CMAKE_CURRENT_SOURCE_DIR}/src/Info.plist")
set_property(TARGET ane-dictate APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/Info.plist")
target_link_libraries(ane-dictate PRIVATE ane::ane_native
  "-framework Accelerate" "-framework AudioToolbox" "-framework CoreFoundation" "-framework ApplicationServices"
  "-framework CoreGraphics")

enable_testing()
add_executable(stream-test tests/stream_test.cpp src/stream.cpp)
target_include_directories(stream-test PRIVATE src)
target_compile_options(stream-test PRIVATE -Wall -Wextra -Wpedantic ${release_flags})
add_test(NAME stream COMMAND stream-test)

install(TARGETS ane-dictate RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/export.py scripts/ir.py scripts/reference.py scripts/keymap.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/ane-dictate/scripts)
