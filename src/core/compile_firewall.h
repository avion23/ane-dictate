#pragma once

// Compile-time layer, language, and Apple-framework firewall force-included (-include)
// before translation units by CMakeLists.txt.

#if defined(DICTATE_PURE_CXX_TU) && defined(__OBJC__)
#error "Pure C++ portable target (dictate_core / dictate_config / dictate_ane_io / dictate_int8 / dictate_asr / dictate_cohere_core / dictate_ffi) cannot compile Objective-C or Objective-C++"
#endif

#if defined(DICTATE_PURE_CXX_TU) && defined(__clang__)
// Poison CoreML, Metal, AppKit, and AudioToolbox/speaker identifiers in all pure C++ targets
// (including dictate_cohere_core which may use Accelerate vDSP, never CoreML/Metal/AppKit/Audio).
#pragma clang poison MLModel MLModelConfiguration MLMultiArray MLFeatureProvider
#pragma clang poison MTLDevice MTLCommandQueue MTLCreateSystemDefaultDevice
#pragma clang poison NSBeep NSSpeechSynthesizer AVSpeechSynthesizer NSSound
#pragma clang poison AudioServicesPlaySystemSound AudioServicesPlayAlertSound AudioOutputUnitStart
#endif

#if defined(DICTATE_NO_APPLE_UMBRELLA_TU) && defined(__clang__)
// Foundation/core/ANE-IO/ASR/FFI targets additionally forbid CoreFoundation/CoreGraphics/Accelerate umbrellas.
#pragma clang poison CGEventTapCreate CFRunLoopRun vDSP_dotpr
#endif
