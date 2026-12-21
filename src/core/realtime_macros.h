#pragma once

// Compile-time Function Effect Analysis attributes (Clang 20+ / Apple Clang 21+).
// Functions marked DICTATE_NONBLOCKING are statically verified under -Werror -Wfunction-effects
// to never allocate heap memory, acquire locks, throw exceptions, or call blocking/unverified routines.
#if defined(__cplusplus)
  #if defined(__has_cpp_attribute)
    #if __has_cpp_attribute(clang::nonblocking)
      #define DICTATE_NONBLOCKING [[clang::nonblocking]]
    #endif
    #if __has_cpp_attribute(clang::nonallocating)
      #define DICTATE_NONALLOCATING [[clang::nonallocating]]
    #endif
  #endif
#else
  #if defined(__has_attribute)
    #if __has_attribute(nonblocking)
      #define DICTATE_NONBLOCKING __attribute__((nonblocking))
    #endif
    #if __has_attribute(nonallocating)
      #define DICTATE_NONALLOCATING __attribute__((nonallocating))
    #endif
  #endif
#endif

#ifndef DICTATE_NONBLOCKING
  #define DICTATE_NONBLOCKING
#endif

#ifndef DICTATE_NONALLOCATING
  #define DICTATE_NONALLOCATING
#endif
