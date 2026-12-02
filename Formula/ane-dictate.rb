class AneDictate < Formula
  desc "Local push-to-talk dictation on the Apple Neural Engine (Whistle speech model)"
  homepage "https://github.com/avion23/ane-dictate"
  url "https://github.com/avion23/ane-dictate/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "868ca346e0738781d38e1f6cd3e25da84f7808666ddeaa43cf8ac772eb1c3b26"
  license "Apache-2.0"
  head "https://github.com/avion23/ane-dictate.git", branch: "main"

  depends_on "cmake" => :build
  depends_on arch: :arm64
  depends_on :macos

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
    run [opt_bin/"ane-dictate", "serve"]
    keep_alive true
    process_type :interactive
    log_path var/"log/ane-dictate.log"
    error_log_path var/"log/ane-dictate.log"
  end

  def caveats
    <<~EOS
      Export the Whistle model once (about 220 MB download, needs uv):
        uv run --script #{opt_pkgshare}/scripts/export.py --download \\
          --out "$HOME/Library/Application Support/ane-dictate/model"

      Start the warm daemon (compiles the model on the Neural Engine in about 20 s):
        brew services start ane-dictate

      Live dictation: F18 or Ctrl+Cmd+D starts and stops it, Escape cancels; words are typed at the
      cursor as you speak, without touching the clipboard. The hotkeys and typing need Accessibility:
      allow ane-dictate in System Settings -> Privacy & Security -> Accessibility, then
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
