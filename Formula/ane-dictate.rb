class AneDictate < Formula
  desc "Local live dictation for Apple silicon (Parakeet TDT on ANE/MLX + Whistle on ANE)"
  homepage "https://github.com/avion23/ane-dictate"
  url "https://github.com/avion23/ane-dictate/archive/refs/tags/v0.7.1.tar.gz"
  sha256 "5ea20393704b78f9a88f9bc274cd05bc590e4b6fb829e0e13829a251269e3d28"
  license "Apache-2.0"
  head "https://github.com/avion23/ane-dictate.git", branch: "main"

  depends_on "cmake" => :build
  depends_on arch: :arm64
  depends_on :macos
  depends_on "mlx"

  resource "ane-native" do
    url "https://github.com/avion23/ane-native/archive/68426f1dc3819e5149eeeae43b5a0adbf17b75b0.tar.gz"
    sha256 "5c2f592bae0f5cec339fc08debb6980124c38af766d7e3d9941ba1ae542be1e9"
  end

  def install
    resource("ane-native").stage buildpath/"ane-native"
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
      Download and SHA-256-verify the Parakeet TDT 0.6B v3 model once (2.5 GB, 25 languages):
        ane-dictate download

      Or export the smaller Whistle ANE model (about 220 MB, needs uv) for --backend whistle:
        uv run --script #{opt_pkgshare}/scripts/export.py --download \\
          --out "$HOME/Library/Application Support/ane-dictate/model"

      Start the warm daemon and verify setup:
        brew services start ane-dictate
        ane-dictate doctor

      Live dictation: F18 or Ctrl+Cmd+D starts and stops it (with a floating non-activating HUD),
      Escape cancels; words are typed at the cursor as you speak, without touching the clipboard.
      The hotkeys and typing need Accessibility: allow ane-dictate in
      System Settings -> Privacy & Security -> Accessibility (hotkeys activate automatically).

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
