# Homebrew Distribution & Maintenance Best Practices (2026 Reference)

> Reference guide for packaging, signing, and maintaining [`Formula/ane-dictate.rb`](../Formula/ane-dictate.rb) and any future macOS tap artifacts under Homebrew 5.0–7.0+.

## 1. Overview & 2026 Platform Shifts

Distributing and maintaining macOS software through Homebrew in 2026 requires designing around two structural shifts introduced across Homebrew 5.0 through 7.0 (released between November 2025 and September 2026): **strict supply-chain trust enforcement** and **Apple Silicon-first platform targeting**.

- **Explicit Tap Trust (Homebrew 6.0.0+):** Third-party taps no longer execute Ruby automatically upon tapping; users must trust a canonical package or tap explicitly.
- **Mandatory Code Signing & Gatekeeper Compliance (Homebrew 5.0.0–6.0.0+):** Unsigned casks were deprecated in Homebrew 5.0.0, with Gatekeeper-failing casks scheduled for disablement starting in September 2026.
- **Apple Silicon Tier 1 / Intel Tier 3 (September 2026):** Intel macOS (`x86_64`) moved to Tier 3 without routine CI or bottle builds (scheduled for full removal in September 2027), making Apple Silicon (`arm64`) the sole Tier 1 macOS target.
- **Build-Provenance Attestations (Homebrew 7.0.0+):** Homebrew verifies build-provenance attestations for supported third-party tap bottles and enforces strict build-time prefix relocation metadata.

---

## 2. Package Architecture & Tap Strategy

### 2.1 Formula vs. Cask vs. Hybrid Tap

Homebrew strictly separates source-built CLI tools and libraries (**Formulae**, stored in `Formula/`) from precompiled native macOS applications and binary-only software (**Casks**, stored in `Casks/`). Selecting the wrong package type causes immediate audit rejections or broken upgrades.

| Dimension | Homebrew Formula (`Formula/`) | Homebrew Cask (`Casks/`) | Hybrid Tap (`Formula/` + `Casks/`) |
|---|---|---|---|
| **Primary artifact** | CLI binary, library, or background daemon built from source | Native macOS `.app` bundle, `.pkg` installer, or binary-only release | Separate CLI formula and GUI cask in one tap repository |
| **Official repo eligibility** | `homebrew/core`: open source (DFSG-compatible) only; no `.app` bundles | `homebrew/cask`: compiled upstream release; Gatekeeper-compliant | Each file evaluated independently if ever upstreamed |
| **Private repo support** | Custom/private tap only, with authenticated Git URL or internal mirror | Custom/private tap only, with authenticated download or internal mirror | Supported via private tap (`brew tap user/repo <url>`) |
| **Binary distribution** | Prebuilt bottles via `ghcr.io` + `brew test-bot` | Direct upstream release archive or installer (`app`, `pkg`, `binary`) via `url` + `sha256` | Bottles for CLI formula; release artifact for `.app` cask |
| **Background daemon** | Native `service do` block managed by `brew services` | Managed by installer (`pkg`/`installer`) with required `uninstall` stanza, or app-managed | Formula handles `service do`; cask manages GUI `.app` |
| **Self-update handling** | Must be disabled; Homebrew owns all upgrades | Supports `auto_updates` stanza (opt-in upgrade unless bundle version is stale in 6.0+) | Choose one update mechanism per application to avoid conflicts |

Because `ane-dictate` compiles from Apache-2.0 source into a standalone Apple Silicon CLI + `launchd` background daemon without a `.app` bundle, a **Formula** (`Formula/ane-dictate.rb`) is the correct primary packaging model. If a standalone GUI `.app` bundle is ever shipped alongside it, that `.app` belongs in `Casks/` (optionally exposing a companion CLI via `binary` if it simply wraps the bundle).

### 2.2 Third-Party Taps & the Homebrew 6.0+ Tap Trust Model

A tap is a Git repository defaulting to `main` (migrated from `master` across Homebrew 4.6.0–5.2.0; users with stale remotes can repair via `brew tap --repair`) containing `Formula/`, `Casks/`, and optional `Aliases/` subdirectories. On GitHub, naming a dedicated tap repository `homebrew-<name>` (dashes are allowed anywhere in tap names since Homebrew 5.1.0) lets users run `brew tap <user>/<name>` or install directly in one command.

Under the Homebrew 6.0.0+ Tap Trust model:

- **Prefer fully qualified installs in documentation:** Instruct users to run `brew install <user>/<tap>/<formula>` (or `brew install --cask <user>/<tap>/<cask>`), which trusts only that single canonical package without trusting the entire tap.
- **Scope explicit trust narrowly:** Users who prefer short-name installs (`brew install <pkg>`) after `brew tap` should grant per-item trust via `brew trust --formula <user>/<tap>/<formula>` (or `--cask` / `--command`), reserving whole-tap `brew trust <user>/<tap>` for taps they administer or fully trust.
- **Document canonical names:** Trust binds strictly to the canonical package name and does not transfer across aliases or renames.
- **Never advise disabling Tap Trust:** Both `HOMEBREW_NO_REQUIRE_TAP_TRUST` and `HOMEBREW_REQUIRE_TAP_TRUST` are deprecated and scheduled for removal.

### 2.3 Private vs. Public Repository Delivery

For private or internal fleet distribution, Homebrew's Fleet Management and Package Policies guides recommend hosting the tap and release artifacts over SSH/authenticated HTTPS (`brew tap <org>/<tap> <git-url>`), an internal mirror, or MDM-provisioned credentials (`as-brew-user` / `brew as-console-user`). Avoid subclassing private Homebrew internals (such as `CurlDownloadStrategy`, `Tap`, or `CoreTap`), which are undocumented internal APIs that may break without warning. For public distribution of closed-source macOS binaries, publish signed, Gatekeeper-passing archives to a public release endpoint and package them as a Cask.

---

## 3. Official Acceptance, Formula & Cask Standards

### 3.1 Official Acceptance & Notability Thresholds

Submitting a package to `homebrew/core` or `homebrew/cask` requires satisfying Homebrew's shared Package Acceptance Policy:

- **Public-presence notability:** Standard third-party submissions require at least `30` forks, `30` watchers, or `75` stars on GitHub. **Maintainer self-submissions** (PRs by the repository owner or a committer whose email domain matches `homepage`, `url`, or `head`, tightened in Homebrew 5.1.0) require **3× higher traction**: at least **`90` forks, `90` watchers, or `225` stars**.
- **`homebrew/core` rules:** DFSG-compatible open-source license, builds from source across CI without downstream-only patches, immutable tagged release archives (no moving branches), no self-updater, and zero dependencies on casks or proprietary software.
- **`homebrew/cask` rules:** Verifiable upstream distribution, full compatibility with the latest major macOS release, strict code-signing and Gatekeeper compliance, and active upstream maintenance for any versioned (`@`-suffixed) release line. `requires_rosetta` casks are deprecated while macOS 27 is current and targeted for removal on macOS 28.

### 3.2 Formula Cookbook Standards

A compliant formula lives in an all-lowercase file (`Formula/ane-dictate.rb`) with a strict CamelCase Ruby class name (`class AneDictate < Formula`):

- **Metadata & SPDX licensing:** Concise one-line `desc` (not repeating the formula name), valid `homepage`, immutable versioned `url` + `sha256`, and a valid SPDX `license` expression (`:any_of`, `:all_of`, `:with` for exceptions).
- **Dependencies & pinned resources:** Declare all build/runtime dependencies via `depends_on`. Use `pkgconf` (replaced `pkg-config` in Homebrew 4.5.0), never depend on `*-full` formulae (rejected since 5.1.0), and pin vendored dependencies with checksummed `resource` blocks rather than unpinned network fetches during `install`.
- **Safe build invocation:** Pass arguments separately to `system` (e.g., `system "cmake", "-S", ".", "-B", "build", *std_cmake_args`) to avoid shell-escaping hazards. For simple post-install tasks in `homebrew/core`, Homebrew 6.0.0–7.0.0 favors declarative, literal-only `post_install_steps`.
- **Meaningful `test do` block:** Validate actual runtime behavior with `assert_equal` / `assert_match` against `shell_output`. When spawning background daemons in tests, use `with_test_process` with separate argument strings so Homebrew reliably terminates and reaps the child process.

### 3.3 Cask Cookbook Canonical Stanza Order (If Shipping a `.app` Cask)

| Order Group | Stanzas (in Canonical Sequence) | Key Rules and 2026 Constraints |
|---|---|---|
| **1. Platform selectors** | `arch`, `os` (`on_arm`, `on_intel`, macOS releases oldest first, `macos`, `linux`) | Use `arch` / `on_arm` selectors for Apple Silicon-only ANE releases |
| **2. Identity & source** | `version`, `sha256`, `on_<...>`, `language`, `url`, `name`, `desc`, `homepage` | Versioned URLs require `sha256`; non-ASCII characters in `url` are prohibited |
| **3. Lifecycle & deps** | `livecheck`, `no_autobump!`, `deprecate!`, `disable!`, `auto_updates`, `conflicts_with`, `depends_on` | Sort multiple `depends_on` alphabetically by type then value; `depends_on maximum_macos:` added in 6.0 |
| **4. Artifacts & completions** | `container`, `rename`, `suite`, `app`, `app_image`, `pkg`, `generated_script`, `installer`, `binary`, `command_wrapper`, `manpage`, shell completions, `generate_completions_from_executable`, `input_method`, `keyboard_layout`, `prefpane` | At least one artifact stanza is required; `generate_completions_from_executable` added in 6.0 |
| **5. Cleanup & notes** | `*_flight_steps`, `uninstall`, `zap`, `caveats` | `*_flight_steps` are sandboxed sequences in 6.0+; installer casks require complete `uninstall`; `zap` is reserved for `--zap` |

---

## 4. Engineering, Signing, Bottles & Validation (2026)

### 4.1 Immutable Releases, Versioning & `auto_updates`

Every release must map to an immutable Git tag and GitHub Release whose archive filename includes the version string. **Never retag or overwrite a published release asset in place:** Homebrew treats a `sha256` change without a version bump as a "retagged cask/formula" supply-chain security incident. In Casks with a built-in updater, declare `auto_updates true` (Homebrew 6.0.0+ skips `auto_updates` casks during `brew upgrade` unless `--greedy` is set or the installed bundle version is stale); in Formulae, self-updating must always be disabled so Homebrew owns all upgrades.

### 4.2 Code Signing, Notarization & TCC Permissions

In 2026, code signing and passing macOS Gatekeeper assessment are mandatory for casks (unsigned casks deprecated in 5.0.0; Gatekeeper-failing casks scheduled for disablement in September 2026; `.pkg` installers must carry valid certificates). Distributing precompiled macOS binaries outside the Mac App Store that pass Gatekeeper on modern macOS requires Developer ID signing and Apple notarization.

For an ANE dictation tool that uses **Accessibility** (and **Microphone**) permissions, consistent code signing is equally critical for UX: macOS ties TCC grants to the binary's designated code-signing requirement, so unsigned or ad-hoc-signed binaries lose their Accessibility grant on every `brew upgrade`. Source-built local formulae must either instruct users to re-sign with a persistent local certificate after upgrades (as `scripts/sign_local.sh` does) or distribute consistently signed bottles/casks.

### 4.3 Bottles, Provenance Attestations & Relocation Limits

For source-built tap formulae, publishing precompiled Apple Silicon bottles via `brew test-bot` and `brew pr-pull` GitHub Actions workflows to GitHub Packages (`ghcr.io`) eliminates end-user compilation:

- **Provenance attestations (Homebrew 7.0.0+):** Publish build-provenance attestations alongside `ghcr.io` bottles (`bottle do root_url "https://ghcr.io/v2/<user>/<tap>" end`) so Homebrew 7.0.0+ verifies supply-chain provenance on install.
- **Apple Silicon-only CI:** With Intel macOS on Tier 3 (no routine CI or bottles), targeting Tier 1 Apple Silicon macOS runners (`arm64`) matches ANE hardware directly.
- **13-byte Apple Silicon prefix relocation limit (Homebrew 7.0.0):** Homebrew 7.0.0 enforces build-time relocation metadata with a 13-byte prefix limit on Apple Silicon macOS unless marked `:any` or `:any_skip_relocation`. Never hardcode `/opt/homebrew` inside compiled binaries or model loaders so bottles remain cleanly relocatable.

### 4.4 Local & CI Validation Suite

Always run Homebrew validation locally with `HOMEBREW_NO_INSTALL_FROM_API=1` so Homebrew evaluates the working-tree formula/cask rather than cached API JSON:

```bash
# Formula validation
HOMEBREW_NO_INSTALL_FROM_API=1 brew install --build-from-source <user>/<tap>/<formula>
brew test <user>/<tap>/<formula>
brew audit --strict --new --online <user>/<tap>/<formula>
brew style --fix --formula <user>/<tap>/<formula>

# Combined 5.0+ lint/audit check & vulnerability scan (7.0+)
brew lgtm --online
brew vulns
```

For Casks, run the matching `brew install --cask`, `brew uninstall --cask`, `brew audit --new --cask`, and `brew style --fix --cask` commands. In CI, pair `brew style --changed` with a `livecheck` block (`GithubLatest` or `GithubReleases`; Homebrew 5.1.0+ also enables automatic bumping of embedded `resource` blocks when `livecheck` is present).

### 4.5 Background `launchd` Services & Security Hygiene

Use a declarative `service do` block (`run [opt_bin/"ane-dictate", "serve"]`, `keep_alive`, `process_type :interactive`) managed by built-in `brew services` (bundled in core Homebrew since 4.5.0) rather than writing manual LaunchAgent plists in `install`. Keep privileges minimal, never store credentials in plain-text `/etc/homebrew/brew.env`, use `HOMEBREW_NO_SUDO=1` / `brew as-console-user` in managed fleets, and scan dependencies with `brew vulns` (OSV.dev in Homebrew 7.0.0).

---

## 5. Homebrew Anti-Patterns to Avoid

| Anti-Pattern | Why It Fails or Violates 2026 Rules | Recommended Practice |
|---|---|---|
| Shipping unsigned casks or advising Gatekeeper bypasses | Unsigned casks deprecated in 5.0.0; Gatekeeper-failing casks targeted for disablement in Sep 2026; breaks Accessibility grants per upgrade | Sign with a valid certificate and ensure every macOS artifact passes Gatekeeper |
| Retagging or overwriting GitHub Release assets in place | Flagged as a "retagged" supply-chain security incident | Bump version and publish a new immutable GitHub Release tag |
| Using `version :latest` with `sha256 :no_check` | Disables checksum verification, breaks `brew upgrade`, fails `HOMEBREW_CASK_OPTS_REQUIRE_SHA` | Pin explicit versions with `sha256` checksums and a `livecheck` block |
| Using `url do` blocks in casks or raw arbitrary Ruby hooks | `url do` deprecated in 4.4.0; 6.0+/7.0+ sandboxes cask hooks and validates serialized `*_steps` | Use declarative `url` strings and constrained `post_install_steps` / `*_flight_steps` |
| Advising `HOMEBREW_NO_REQUIRE_TAP_TRUST=1` | Deprecated in 6.0+ and scheduled for removal; weakens supply-chain security | Document `brew install <user>/<tap>/<pkg>` or `brew trust --formula/--cask` |
| Subclassing private Homebrew Ruby APIs for private repos | `Tap`, `CoreTap`, and internal download strategies are private APIs that break without warning | Use SSH/authenticated Git tap URLs, internal mirrors, or MDM credentials |
| Packaging a `.app` bundle or self-updater inside a Formula | Rejected by Acceptable Formulae; conflicts with Homebrew upgrade ownership | Package `.app` bundles as Casks; disable self-updaters in Formulae |
| Submitting private or low-traction repos to official taps | Self-submissions require public DFSG/verifiable builds plus 90 forks/watchers or 225 stars | Distribute via a custom `main`-branched GitHub tap until mature |
| Using `pkg-config`, depending on `*-full`, or skipping `test do` | `homebrew/core` uses `pkgconf` (4.5.0+); `*-full` rejected (5.1.0+); `brew audit` requires functional tests | Depend on `pkgconf`, avoid `*-full` deps, and write real `test do` assertions |
| Putting secrets in `brew.env` or running `--zap` routinely | `brew.env` is readable plain text; `--zap` deletes user data and preferences | Provision credentials via system/MDM secret stores; reserve `--zap` for full manual removal |

---

## 6. Audit of `Formula/ane-dictate.rb` Against 2026 Standards

Checking the current [`Formula/ane-dictate.rb`](../Formula/ane-dictate.rb) in this public repository against the 2026 standards above:

### Already Compliant
- **Correct package architecture:** Source-built CLI + `launchd` daemon (`service do`), SPDX `Apache-2.0`, `depends_on arch: :arm64`, `depends_on :macos`, `depends_on "cmake" => :build`, `depends_on "mlx"`, and checksummed `resource "ane-native"` (zero unpinned fetches).
- **Safe `install` & `test do`:** Array-argument `system` invocations, immutable tag archive + `sha256`, real `shell_output` runtime assertions (`--version`, `--help`, `status` exit code `1`).
- **Relocation hygiene:** Runtime binaries load models from `$HOME/Library/Application Support/ane-dictate/` rather than hardcoded `/opt/homebrew` paths, keeping future bottles compatible with Homebrew 7.0's 13-byte Apple Silicon relocation limit.
- **Accessibility upgrade resilience:** `caveats` documents persistent local signing via `scripts/sign_local.sh` so source upgrades preserve macOS Accessibility grants.

### Concrete Gaps to Close Next
1. **Add a `livecheck` block:** Add `livecheck { url :stable; strategy :github_latest }` to `Formula/ane-dictate.rb` for automated release/resource bump tracking (Homebrew 5.1.0+).
2. **Update `desc` and `caveats` for Cohere Transcribe 2.0:** `desc` and `caveats` still list only Parakeet TDT + Whistle; add `ane-dictate download --model cohere|cohere-q4|cohere-nano` alongside Parakeet.
3. **Document Homebrew 6.0+ Tap Trust installs:** Recommend fully qualified `brew install avion23/ane-dictate/ane-dictate` (or `brew trust --formula avion23/ane-dictate/ane-dictate`) in `README.md`, never `HOMEBREW_NO_REQUIRE_TAP_TRUST=1`.
4. **Add CI formula validation & Apple Silicon `ghcr.io` bottles:** Run `HOMEBREW_NO_INSTALL_FROM_API=1 brew audit --strict --online`, `brew style --formula`, and `brew lgtm --online` in GitHub Actions, and consider publishing `arm64` `ghcr.io` bottles with Homebrew 7.0 build-provenance attestations via `brew test-bot` + `brew pr-pull` when tagging the next immutable release (`v0.11.0`).
5. **Keep in custom tap until official notability:** Maintain distribution via this `main`-branched GitHub tap (or a dedicated `avion23/homebrew-ane-dictate` tap) until the project reaches Homebrew's self-submission notability threshold (`>= 90` forks/watchers or `>= 225` stars).
