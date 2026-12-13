class AneDictate < Formula
  desc "Local Apple Silicon ANE dictation with Cohere Transcribe 2.0"
  homepage "https://github.com/avion23/ane-dictate"
  url "https://github.com/avion23/ane-dictate/archive/refs/tags/v0.10.2.tar.gz"
  sha256 "54921415d13532919e987d554fb329e5b3f08bdfc7e40c81ecd60832abd2cc9a"
  license "Apache-2.0"
  head "https://github.com/avion23/ane-dictate.git", branch: "main"

  livecheck do
    url :stable
    strategy :git
    regex(/^v?(\d+(?:\.\d+)+)$/i)
  end

  bottle do
    root_url "https://ghcr.io/v2/avion23/ane-dictate"
    manifest_sha256 "9cd7a2593b1947d5c677a24ae45bd47aaef12c36b4c837f4d3f9b9434cbc45fb"
    sha256 cellar: :any_skip_relocation, arm64_tahoe:   "489437e31d48aaaf2035cf355708726b7990e6825e523952bb2b21d57b3420b9"
    sha256 cellar: :any_skip_relocation, arm64_sequoia: "9256b4161c17abe0a8c27bc84be629f04664105b8edee2c8bc93b6bfa778b133"
  end

  depends_on "cmake" => :build
  depends_on arch: :arm64
  depends_on :macos

  def install
    system "cmake", "-S", ".", "-B", "build", *std_cmake_args
    system "cmake", "--build", "build"
    system "cmake", "--install", "build"
  end

  service do
    run [opt_bin/"ane-dictate", "serve"]
    keep_alive crashed: true
    process_type :interactive
    log_path var/"log/ane-dictate.log"
    error_log_path var/"log/ane-dictate.log"
  end

  def caveats
    <<~EOS
      Download a SHA-256-verified Cohere Transcribe 2.0 ANE model once (over unmetered Wi-Fi):
        ane-dictate download --model cohere        # Cohere Transcribe 2.0 2.0B Q8 ANE (default)
        ane-dictate download --model cohere-q4     # Cohere Transcribe 2.0 2.0B Q4 ANE
        ane-dictate download --model cohere-nano   # Cohere Transcribe 2.0 Nano Q4 ANE

      Start the warm daemon and verify setup:
        brew services start ane-dictate
        ane-dictate doctor

      Homebrew 6.0+ Tap Trust: prefer fully qualified installs or per-formula trust:
        brew install avion23/ane-dictate/ane-dictate
        brew trust --formula avion23/ane-dictate/ane-dictate

      Live dictation: F18 or Ctrl+Cmd+D starts and stops dictation (with a floating
      non-activating HUD); Escape cancels. Words are typed at the cursor without touching
      the clipboard. Typing and Escape require Accessibility permission: allow ane-dictate
      in System Settings -> Privacy & Security -> Accessibility.

      macOS resets Accessibility grants on upgrades unless the binary keeps one signing
      identity. Create a local identity once with --init, then re-run after each upgrade:
        #{opt_pkgshare}/scripts/sign_local.sh --init
        brew services restart ane-dictate

      To remap the MacBook dictation key to F18 (until the next reboot):
        python3 #{opt_pkgshare}/scripts/keymap.py apply

      macOS prompts for Microphone access the first time the daemon records.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/ane-dictate --version")
    assert_match "usage: ane-dictate", shell_output("#{bin}/ane-dictate --help")
    assert_match "no daemon", shell_output("#{bin}/ane-dictate status --socket #{testpath}/none.sock 2>&1", 1)
    assert_path_exists pkgshare/"scripts/sign_local.sh"
  end
end
