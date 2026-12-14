# Homebrew 2026 Distribution & Maintenance Guide

Actionable standards for distributing and maintaining `ane-dictate` under **Homebrew 5.0–7.0+** on Apple Silicon macOS.

## 1. Formula vs. Cask

`ane-dictate` ships as a **Homebrew Formula** ([`Formula/ane-dictate.rb`](../Formula/ane-dictate.rb)), not a Cask:

| Packaging | Appropriate for | `ane-dictate` fit |
|---|---|---|
| **Formula** | Compiled CLI binaries, `launchd` background services (`service do`), bottles built from source via `cmake` + `*std_cmake_args`, files installed under `#{bin}` and `#{pkgshare}`. | **Primary target** — `ane-dictate` is a C++17/Objective-C++ CLI + `kqueue` daemon with an embedded `Info.plist` ([`src/platform/Info.plist`](../src/platform/Info.plist)) and zero `.app` bundle. |
| **Cask** | Pre-built, Developer ID–signed, notarized macOS `.app` bundles distributed as `.dmg`/`.zip`/`.pkg` archives. | Only if a standalone macOS `.app` GUI bundle is published in the future. |

## 2. Homebrew 6.0+ Tap Trust

Homebrew 6.0+ enforces explicit trust for third-party taps (stored in `${XDG_CONFIG_HOME}/homebrew/trust.json` or `~/.homebrew/trust.json`).

- **Recommended install command:** Use the fully qualified tap/formula name so Homebrew resolves the package unambiguously:
  ```sh
  brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
  brew install avion23/ane-dictate/ane-dictate
  ```
- **Least-privilege persistent trust:** Prefer per-formula trust over trusting an entire tap:
  ```sh
  brew trust --formula avion23/ane-dictate/ane-dictate
  ```
- **Never bypass Tap Trust globally:** Do not document or export `HOMEBREW_NO_REQUIRE_TAP_TRUST`.

## 3. Apple Silicon Tier-1 Bottles (`ghcr.io`) & Build-Provenance Attestations

`ane-dictate` requires Apple Silicon (`depends_on arch: :arm64`, `depends_on :macos`). Pre-built bottles target Apple Silicon Tier-1 macOS runners (`macos-15` / `arm64_sequoia`, `macos-26` / `arm64_tahoe`) and are published to GitHub Container Registry (`ghcr.io`) via [`.github/workflows/release-bottles.yml`](../.github/workflows/release-bottles.yml):

1. **Build bottles in CI:** `brew test-bot --only-formulae --only-json-tab` compiles from the tagged release tarball, runs `test do`, and emits `*.bottle*.tar.gz` + `*.bottle.json`.
2. **Attest provenance (Sigstore SLSA v1):** `actions/attest-build-provenance@v2` signs and publishes a Sigstore/SLSA v1 provenance attestation binding each bottle's SHA-256 digest to the exact GitHub Actions workflow run and source commit (verifiable via `gh attestation verify <bottle.tar.gz> --owner avion23`).
3. **Upload bottles to `ghcr.io`:** `brew pr-upload --root-url="https://ghcr.io/v2/avion23/ane-dictate"` publishes bottle blobs and updates the formula's `bottle do` block. Note: Homebrew 7.0's `--attestation-bundle` flag hardcodes `Verifier::POLICIES` to official `Homebrew/*` repositories and rejects third-party taps, so third-party taps publish provenance via `actions/attest-build-provenance@v2` and invoke `brew pr-upload` without `--attestation-bundle`.

## 4. Prefix Relocation & the 13-Byte Apple Silicon Limit

On Apple Silicon, Homebrew's default prefix `/opt/homebrew` is **13 bytes** long. When a bottle embeds `/opt/homebrew` inside Mach-O `LC_LOAD_DYLIB`, `LC_RPATH`, or compiled string literals, relocating that bottle into a longer custom prefix (for example, `/path/to/custom/homebrew`) fails unless header padding allows rewriting—or the binary breaks at runtime.

`ane-dictate` avoids relocation hazards by construction:

- **Zero non-system shared libraries:** The Cohere 2.0 CoreML build links only Apple OS frameworks (`CoreML`, `Accelerate`, `CoreAudio`, `AudioToolbox`, `AppKit`, `ApplicationServices`, `Carbon`, `CoreFoundation`, `CoreGraphics`, `QuartzCore`, `Foundation`, `Network`) and static project targets.
- **Zero hardcoded `/opt/homebrew` paths:** [`Formula/ane-dictate.rb`](../Formula/ane-dictate.rb) uses `*std_cmake_args`, `opt_bin`, `opt_pkgshare`, and `var` exclusively; [`CMakeLists.txt`](../CMakeLists.txt) never embeds `/opt/homebrew` into the installed binary.
- Result: bottles relocate cleanly across arbitrary prefixes (`cellar :any_skip_relocation` when verified by `brew bottle`).

## 5. Developer ID Signing, Notarization & TCC Accessibility Preservation

macOS TCC (Transparency, Consent, and Control) binds **Accessibility** (`CGEventTap` hotkeys/typing) and **Microphone** grants to an executable's **designated requirement** (`identifier` + signing certificate anchor). Ad-hoc signatures (`codesign -s -`) have only a `cdhash`, which changes on every `brew upgrade`, causing macOS to silently drop the Accessibility grant.

Two supported signing paths preserve TCC grants across upgrades:

1. **Release distribution (Developer ID + Notarization):**
   - Sign with a `Developer ID Application` certificate, Hardened Runtime (`--options runtime`), secure timestamp (`--timestamp`), and the fixed bundle identifier `io.github.avion23.ane-dictate` (matching the embedded `__TEXT,__info_plist` in [`src/platform/Info.plist`](../src/platform/Info.plist)).
   - Submit the zipped binary to Apple's Notary Service with `xcrun notarytool submit --wait --keychain-profile <profile>`.
   - Automated via [`scripts/release_macos.sh`](../scripts/release_macos.sh) (`--sign` / `--notarize`). Note that plain Mach-O executables (unlike `.app`/`.dmg`/`.pkg`) cannot be stapled with `xcrun stapler`; Gatekeeper verifies notarization online via the ticket hash.
2. **Local / self-built Homebrew installs:**
   - Run [`scripts/sign_local.sh`](../scripts/sign_local.sh) with `--init` once to generate a local Code Signing certificate in the login keychain and sign the installed binary with `--identifier io.github.avion23.ane-dictate`.
   - Re-run `sign_local.sh` (without `--init`) after each `brew upgrade ane-dictate`, followed by `brew services restart ane-dictate`.

## 6. Immutable GitHub Releases & Version Parity

Homebrew 5.0–7.0+ expects release tarballs to be permanently immutable:

- **Enable Immutable Releases** in GitHub repository settings (and never delete, force-move, or re-upload a `vX.Y.Z` tag). Changing a tagged tarball invalidates `sha256` in [`Formula/ane-dictate.rb`](../Formula/ane-dictate.rb) and triggers checksum-mismatch failures for users and `brew audit --online`.
- **Single release version:** Bump `CMakeLists.txt`, `pyproject.toml`, `python/ane_weights/__init__.py`, and `Formula/ane-dictate.rb` in one commit. Version parity is enforced mechanically by [`tests/python/test_coding_rules.py`](../tests/python/test_coding_rules.py) and [`scripts/release_macos.sh`](../scripts/release_macos.sh).
- **Release checklist:** Run [`scripts/release_macos.sh`](../scripts/release_macos.sh) before tagging and after pushing the tag (`--fetch-tarball --online`).

## 7. Validation Commands

Homebrew 7.0 enforces strict command separation: `brew style` accepts a file path directly, while `brew audit` requires a tap formula name (path-based `brew audit` is disabled).

```sh
# 1. RuboCop formula style check directly on the repository file (must report 0 offenses)
brew style Formula/ane-dictate.rb

# 2. Strict offline audit on the synced tap formula
brew audit --strict --formula avion23/ane-dictate/ane-dictate

# 3. Full online audit (URL reachability, GitHub release metadata, livecheck)
brew audit --strict --online --formula avion23/ane-dictate/ane-dictate

# 4. End-to-end tap validation (typecheck, style, audit, test) from inside the tap repo
brew lgtm --online

# 5. Execute the formula's `test do` block against an installed build
brew test avion23/ane-dictate/ane-dictate

# 6. Run the local release checklist (clean tree, version parity, SHA-256, style, audit)
scripts/release_macos.sh --check
```

## 8. 2026 Anti-Patterns

| Anti-pattern | Why it fails in Homebrew 5.0–7.0+ | Required practice for `ane-dictate` |
|---|---|---|
| Telling users to set `HOMEBREW_NO_REQUIRE_TAP_TRUST=1` | Disables Tap Trust globally and violates Homebrew 6.0+ security defaults. | Document `brew install avion23/ane-dictate/ane-dictate` and `brew trust --formula avion23/ane-dictate/ane-dictate`. |
| Hardcoding `/opt/homebrew` in CMake or Formula | Breaks Homebrew 7.0's 13-byte Apple Silicon prefix relocation limit on custom prefixes. | Use `*std_cmake_args`, `opt_bin`, `opt_pkgshare`, and `var`; link only system frameworks. |
| Calling `brew audit Formula/ane-dictate.rb` | Disabled in Homebrew 7.0 (`Calling brew audit [path ...] is disabled`). | Audit by tap formula name (`brew audit --strict --formula avion23/ane-dictate/ane-dictate`); use `brew style Formula/ane-dictate.rb` for file checks. |
| Re-tagging or mutating a `vX.Y.Z` GitHub release | Breaks `sha256` verification, cached downloads, and immutable release guarantees. | Cut a new patch tag (`vX.Y.(Z+1)`) and keep GitHub Immutable Releases enabled. |
| Shipping ad-hoc–signed daemon binaries without identity guidance | macOS TCC revokes Accessibility permissions on every `brew upgrade`. | Use Developer ID + notarization for releases, or [`scripts/sign_local.sh`](../scripts/sign_local.sh) for local installs. |
| Passing `--attestation-bundle` to `brew pr-upload` on a third-party tap (or skipping `actions/attest-build-provenance`) | Homebrew 7.0 hardcodes `Verifier::POLICIES` to official Homebrew orgs and aborts `brew pr-upload --attestation-bundle` for third-party taps, while omitting `actions/attest-build-provenance` loses SLSA provenance. | Publish Sigstore SLSA v1 attestations via `actions/attest-build-provenance@v2` (verifiable with `gh attestation verify`) and run `brew pr-upload --root-url=...` without `--attestation-bundle`. |
| Masking failures with `\|\| true` in release/CI scripts | Hides broken audits, signing failures, or checksum drift (and fails `test_coding_rules.py`). | Run under `set -euo pipefail` and fail loudly on missing identities, profiles, or audit errors. |
| Downloading large ML weights inside `Formula#install` | Violates Homebrew's deterministic build sandbox and bloats bottles by gigabytes. | Fetch SHA-256-verified ANE bundles post-install via `ane-dictate download --model cohere`. |
