# ANE Tensor, Weight & MIL Primitives (`src/ane/`)

## What
Shared Apple Neural Engine binary16 tensor conversion & planar block-transpose primitives (`fp16.hpp`), strict `SafetensorsFile` loader (`safetensors.hpp`), canonical `MILBlob v2` packer (`mil_blob.hpp`), and MIL 1.3 IR emitter (`mil_ir.hpp`).

## Physical Boundaries & Invariants
- **Portable layer (`fp16.cpp`, `safetensors.cpp`):** Zero macOS-only headers and zero private `AppleNeuralEngine.framework` symbols; linked by `dictate_parakeet_core`, `dictate_cohere_core`, `dictate_whistle`, and `dictate_ffi`.
- **macOS direct ANE IR layer (`mil_blob.cpp`, `mil_ir.cpp`):** Emits UTF-8 `program(1.3) { func ...<ios18> }` MIL text (`<= 16 MiB`) and 64-byte-aligned `0xdeadbeef` `MILBlob v2` records (`FP16` `type=1`, `INT8` `type=4`) consumed by [`paoloanzn/ane-native`](https://github.com/paoloanzn/ane-native) (`_ANEInMemoryModel`).
- **Hardware & daemon ceilings enforced:**
  - Total packed `MILBlob v2` bytes strictly `<= 2^32 - 1` (`4 GiB - 1` byte, guarding against macOS `aned`'s 32-bit `verifyBundleAtPath` hash overflow).
  - Zero `FP32` ANE IOSurface transfers: all ANE inputs and outputs are planar `(1, C, 1, T)` IEEE binary16 transferred via `ane_write_f16` / `ane_read_f16` (`memcpy` inside `IOSurfaceLock`) and widened/transposed on CPU via 4x4 NEON `transpose_planar_f16_to_row_checked`.
  - Zero upward dependencies: `src/ane/` depends only on the C++17 standard library, ARM NEON, and `Accelerate`.
