class AneDictate < Formula
  desc "Local live dictation for Apple silicon (Parakeet TDT via MLX + Whistle on ANE)"
  homepage "https://github.com/avion23/ane-dictate"
  url "https://github.com/avion23/ane-dictate/archive/refs/tags/v0.3.0.tar.gz"
  sha256 "bed6c7804ac292a2d5d652f5c8a4755ad363fcbd426653ec423f17a47a59c4aa"
  license "Apache-2.0"
  head "https://github.com/avion23/ane-dictate.git", branch: "main"

  depends_on "cmake" => :build
  depends_on arch: :arm64
  depends_on :macos
  depends_on "mlx"

  resource "ane-native" do
    url "https://github.com/avion23/ane-native/archive/bbca4b4d22712a670e1c54baa832d9350f84440e.tar.gz"
    sha256 "3bd754b0279445cc17ef25846d9b1b12d250238077df5c4976dc1acbb84e454d"
  end

  def install
    resource("ane-native").stage buildpath/"ane-native"
    system "cmake", "-S", ".", "-B", "build", "-DANE_NATIVE_SOURCE_DIR=#{buildpath}/ane-native", *std_cmake_args
    system "cmake", "--build", "build"
    system "cmake", "--install", "build"
  end

  service do
    run [opt_bin/"ane-dictate", "serve", "--backend", "parakeet", "--precision", "q8"]
    keep_alive crashed: true
    process_type :interactive
    log_path var/"log/ane-dictate.log"
    error_log_path var/"log/ane-dictate.log"
  end

  def caveats
    <<~EOS
      Download the Parakeet TDT 0.6B v3 model once (2.5 GB, 25 European languages):
        mkdir -p "$HOME/Library/Application Support/ane-dictate/parakeet"
        curl -fL -o "$HOME/Library/Application Support/ane-dictate/parakeet/model.safetensors" \\
          https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/main/model.safetensors
        curl -fL -o "$HOME/Library/Application Support/ane-dictate/parakeet/tokenizer.vocab" \\
          https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3/resolve/main/tokenizer.vocab

      Or export the smaller Whistle ANE model (about 220 MB, needs uv) for --backend whistle:
        uv run --script #{opt_pkgshare}/scripts/export.py --download \\
          --out "$HOME/Library/Application Support/ane-dictate/model"

      Start the warm daemon:
        brew services start ane-dictate

      Live dictation: F18 or Ctrl+Cmd+D starts and stops it (with a floating non-activating HUD),
      Escape cancels; words are typed at the cursor as you speak, without touching the clipboard.
      The hotkeys and typing need Accessibility: allow ane-dictate in
      System Settings -> Privacy & Security -> Accessibility, then
        brew services restart ane-dictate
      Grant it again after an upgrade, which changes the binary's path.

      To make the MacBook dictation key send F18 (until the next reboot):
        python3 #{opt_pkgshare}/scripts/keymap.py apply

      macOS asks for microphone access the first time the daemon records.
    EOS
  end

  test do
    assert_match "usage: ane-dictate", shell_output("#{bin}/ane-dictate --help")
    assert_match "no daemon", shell_output("#{bin}/ane-dictate status --socket #{testpath}/none.sock 2>&1", 1)
  end
end
