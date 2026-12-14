# ANE Tensor & Weight Primitives (`src/ane/`)

## What
Shared Apple Neural Engine binary16 tensor conversion & planar block-transpose primitives (`fp16.hpp`) and strict `SafetensorsFile` loader (`safetensors.hpp`).

## Physical Boundaries & Invariants
- **Portable layer (`fp16.cpp`, `safetensors.cpp`):** Zero macOS-only headers and zero private `AppleNeuralEngine.framework` symbols; linked by `dictate_cohere_core` and `dictate_ffi` across macOS and iOS.
- **Binary16 surface discipline:** All ANE inputs and outputs are planar `(1, C, 1, T)` IEEE binary16 validated at ingress (`to_f16` / `to_f16_bits` / `all_finite_f16`) and widened/transposed on CPU via 4x4 NEON `transpose_planar_f16_to_row_checked`.
- **Zero upward dependencies:** `src/ane/` depends only on the C++17 standard library, ARM NEON, and header-only `src/core/` primitives (`json.hpp`, `utf8.hpp`).
