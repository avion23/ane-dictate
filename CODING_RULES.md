# CODING_RULES.md — Systems & Data-Oriented Engineering Rules

Engineering rules for `ane-dictate` and embedded CoreML/FFI callers, mechanically enforced by `CMakeLists.txt` (`-Werror`) and `tests/python/test_coding_rules.py`.

## 1. Minimal Scope & Zero Mutable Globals
- Keep every type, function, and state variable at the narrowest lexical, class, or translation-unit scope required.
- Mutable global and file-scope variables are forbidden; pass explicit state structs or single-owner context values (compiler-enforced `-Wglobal-constructors` on C++/ObjC++; linter-enforced file/namespace-scope ratchet `V_candidate ⊆ MUTABLE_GLOBAL_BASELINE` across `src/`).
- Every symbol and state field must prevent a concrete wrong output, violated invariant, or missed real-time deadline; delete unused or superseded code outright.

## 2. Explicit Finite State Machines & Exhaustive `switch`
- Model stateful lifecycles (`LiveStream`, `SessionFsm`) as explicit value-type finite state machines (`(State, Event) -> (NextState, Effect)`) using exhaustive `switch` statements over `enum class` states and events (compiler-enforced `-Wswitch`, `-Wcovered-switch-default`, and repo-wide `-Wswitch-enum` across all production, tool, and test C++/ObjC++ targets except open Apple `CGEventType` dispatch in `src/platform/macos.cpp`; linter-enforced zero `default:` across all C/C++/ObjC++ files in `src/`, `tools/`, and `tests/` outside `DEFAULT_LABEL_BASELINE = {'src/platform/macos.cpp': 1}`, zero shadow booleans).
- Inject monotonic timestamps/sample counts as data rather than reading ambient wall clocks inside state transitions (linter-enforced across discovered FSM files).

## 3. Lean Regular Interfaces & Downward Module DAG
- Keep public boundary headers small and regular (`<= 8` entry points per module boundary), separating cold-path parsing/configuration from hot-path execution.
- Dependencies flow strictly downward across physical OS and hardware boundaries:
  1. `src/core/`: Pure C++17 domain types, PCM I/O, wait-free SPSC ring, sample window, and `LiveStream` FSM (`0` Apple framework, GPU, or ANE headers).
  2. `src/ane/`: Portable NEON binary16 conversions and strict `SafetensorsFile` (`0` private `_ANE*` symbols).
  3. `src/asr/`: Canonical `bundle_manifest`, NEON SDOT INT8 GEMV, long-audio chunker, and the Cohere Transcribe 2.0 CoreML ANE backend behind `Transcriber` (`0` includes from `ffi/`, `platform/`, `daemon/`, or `cli/`).
  3b. `src/ffi/`: Pure C99/C11 Hourglass ABI (`dictate_ffi.h`) wrapping `core/` + `asr/` for iOS/Swift and external callers (`0` includes from `platform/`, `daemon/`, or `cli/`, `0` C++ headers in `dictate_ffi.h`).
  4. `src/platform/` & `src/daemon/`: macOS audio/event/HUD adapters, Unix socket IPC, and `kqueue` reactor.
  5. `src/cli/`: Composition root.

## 4. Value Semantics vs. Explicit Ownership Transfer
- Pass small plain data (`<= 64` bytes) and non-owning spans/views by value.
- Transfer single ownership explicitly (`std::move`) for large buffers, models, and contiguous pre-sized scratch structs (`CohereMelScratch`, `CohereSubsampling::Scratch`, `CohereDecoder::Scratch`).
- Zero heap allocations, file stats, or regex compilations inside real-time audio callbacks or per-frame loops; real-time audio/ring/HUD primitives carry `DICTATE_NONBLOCKING` (`[[clang::nonblocking]]`) verified at compile time under `-Werror -Wfunction-effects`.

## 5. Small Bounded Queues Over Locks
- **Zero locks or blocking primitives:** `std::mutex`, `std::recursive_mutex`, `std::shared_mutex`, `std::timed_mutex`, `std::recursive_timed_mutex`, `std::shared_timed_mutex`, `std::lock_guard`, `std::unique_lock`, `std::scoped_lock`, `std::shared_lock`, `std::condition_variable`, `std::condition_variable_any`, `std::counting_semaphore`, `std::binary_semaphore`, `std::latch`, `std::barrier`, `pthread_mutex*`, `pthread_rwlock*`, `pthread_cond*`, `pthread_spin*`, `os_unfair_lock*`, `os_unfair_recursive_lock*`, `OSAllocatedUnfairLock`, `OSSpinLock*`, `NSLock`, `NSRecursiveLock`, `NSCondition`, `NSConditionLock`, `@synchronized`, `DispatchSemaphore`, `dispatch_semaphore_*`, and POSIX `sem_wait`/`sem_open`/`sem_init` are forbidden.
- Transfer data across threads via small bounded wait-free SPSC queues (`SpscRing`, `SpscSampleRing`) and single-owner event loops (`kqueue` / serial dispatch queues) with explicit non-blocking overflow policies (latest-wins, priority-coalesce, or immediate drop). Sleep-based polling (`sleep_for`, `sleep_until`, `usleep`, `sleep`) in `src/`, low/default GCD or pthread QoS tiers (`QOS_CLASS_{BACKGROUND,UTILITY,DEFAULT,UNSPECIFIED}`, `DISPATCH_QUEUE_PRIORITY_{LOW,BACKGROUND,DEFAULT}`, `PRIO_DARWIN_BG`) in `src/` and `tools/`, unpromoted `std::thread` spawns missing `QOS_CLASS_USER_INTERACTIVE` in `src/`, and unbalanced `NSNotificationCenter`/`CFNotificationCenter` observers in `src/` are banned and mechanically enforced by `tests/python/test_coding_rules.py`.

## 6. Numerical Precision & Mechanical Verification
- Keep disk/ANE/CPU roles explicit: quantized or `F16` disk tensors, planar `(1, C, 1, T)` IEEE binary16 ANE IOSurfaces with NEON `Inf`/`NaN` boundary checks, and `FP32` CPU reductions where conditioning requires it (STFT power, Welford variance, LayerNorm, softmax, recurrent/joint accumulation).
- Compile cleanly under warnings-as-errors (`-Wall -Wextra -Wpedantic -Wshadow -Wunreachable-code -Wcovered-switch-default -Wfunction-effects -Werror`, plus `-Wglobal-constructors` on C++/ObjC++, repo-wide `-Wswitch-enum` on production targets, and `-Warc-repeated-use-of-weak -Wimplicit-retain-self` on `.mm` targets) and run shell scripts under `set -euo pipefail` with zero `|| true` silent fallbacks.
- **Linter completeness & self-tests:** `tests/python/test_coding_rules.py` enforces scan completeness (`∅ ≠ F_required ⊆ F_scanned`) across tracked `src/`, `export/`, `python/ane_weights/`, `scripts/`, and discovered FSM files, and self-tests every static detector against positive/negative cases.
- **One release version:** `CMakeLists.txt` (`project(ane_dictate VERSION X.Y.Z ...)`), `pyproject.toml` (`[project] version`), `python/ane_weights/__init__.py` (`__version__`), and `Formula/ane-dictate.rb` (`vX.Y.Z.tar.gz`) declare the exact same semantic version string; bump all four in one commit.
- **Vocab-verified token IDs & live final-word gate:** Never hardcode magic vocabulary token indices in `export/` (derive and verify from tokenizer/vocab), and keep `tests/python/test_live_final_word_gate.py` passing before merging `LiveStream` or Cohere streaming changes.
