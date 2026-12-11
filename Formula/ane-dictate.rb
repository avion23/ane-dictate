class AneDictate < Formula
  desc "Local Apple Silicon ANE dictation (Cohere Transcribe 2.0, Parakeet, Whistle)"
  homepage "https://github.com/avion23/ane-dictate"
  url "https://github.com/avion23/ane-dictate/archive/refs/tags/v0.10.0.tar.gz"
  sha256 "60b17740f48f6454ceb2b32401e3980640fb1cdf762da7df639764996652dc0b"
  license "Apache-2.0"
  head "https://github.com/avion23/ane-dictate.git", branch: "main"

  livecheck do
    url :stable
    strategy :github_latest
  end

  depends_on "cmake" => :build
  depends_on arch: :arm64
  depends_on :macos
  depends_on "mlx"

  resource "ane-native" do
    url "https://github.com/paoloanzn/ane-native/archive/refs/tags/v0.2.0.tar.gz"
    sha256 "433303b32525dff48ad53b856a61ab503662f5a28c23fa0410013ef8c462c4a5"
  end

  def install
    resource("ane-native").stage buildpath/"ane-native"
    # The ceiling keeps git from resolving the patch against the ane-dictate checkout of a --HEAD build. CMake finds
    # the tree already patched and leaves it alone.
    with_env(GIT_CEILING_DIRECTORIES: buildpath.to_s) do
      cd buildpath/"ane-native" do
        system "git", "apply", buildpath/"patches/ane-native-v0.2.0.patch"
      end
    end
    system "cmake", "-S", ".", "-B", "build", "-DANE_NATIVE_SOURCE_DIR=#{buildpath}/ane-native", *std_cmake_args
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
      Download a SHA-256-verified ANE model bundle once (over unmetered Wi-Fi):
        ane-dictate download --model cohere        # Cohere Transcribe 2.0 2.0B Q8 ANE (default when installed)
        ane-dictate download --model cohere-q4     # Cohere Transcribe 2.0 2.0B Q4 ANE
        ane-dictate download --model cohere-nano   # Cohere Transcribe 2.0 Nano Q4 ANE
        ane-dictate download                       # Parakeet TDT 0.6B v3 CoreML Q4 ANE (25 languages)

      Or export the smaller Whistle ANE model (about 220 MB, needs uv) for --backend whistle:
        uv run --script #{opt_pkgshare}/export/whistle/export.py --download \\
          --out "$HOME/Library/Application Support/ane-dictate/model"

      Start the warm daemon and verify setup:
        brew services start ane-dictate
        ane-dictate doctor

      Homebrew 6.0+ Tap Trust: prefer fully qualified installs or per-formula trust:
        brew install avion23/ane-dictate/ane-dictate
        brew trust --formula avion23/ane-dictate/ane-dictate

      Live dictation: F18 or Ctrl+Cmd+D starts and stops it (with a floating non-activating HUD),
      Escape cancels; words are typed at the cursor as you speak, without touching the clipboard.
      Typing and Escape need Accessibility: allow ane-dictate in
      System Settings -> Privacy & Security -> Accessibility (attaches automatically once granted).
      Until then F18 / Ctrl+Cmd+D still start and stop recording, but the text is dropped.

      macOS forgets that grant on every upgrade unless the binary keeps one signing identity.
      Create a local one once with --init, then re-run without --init after each upgrade:
        #{opt_pkgshare}/scripts/sign_local.sh --init
        brew services restart ane-dictate

      To make the MacBook dictation key send F18 (until the next reboot):
        python3 #{opt_pkgshare}/scripts/keymap.py apply

      macOS asks for microphone access the first time the daemon records.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/ane-dictate --version")
    assert_match "usage: ane-dictate", shell_output("#{bin}/ane-dictate --help")
    assert_match "no daemon", shell_output("#{bin}/ane-dictate status --socket #{testpath}/none.sock 2>&1", 1)
  end
end
