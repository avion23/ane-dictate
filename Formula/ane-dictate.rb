class AneDictate < Formula
  desc "Local push-to-talk dictation on the Apple Neural Engine (Whistle speech model)"
  homepage "https://github.com/avion23/ane-dictate"
  license "Apache-2.0"
  head "https://github.com/avion23/ane-dictate.git", branch: "main"

  depends_on "cmake" => :build
  depends_on arch: :arm64
  depends_on :macos

  resource "ane-native" do
    url "https://github.com/paoloanzn/ane-native/archive/b0701f3969f54f2dbbb22ee708a0b185e3a64378.tar.gz"
    sha256 "5f3575dd688e1f17afa7c6da789c7688097cc36438766deea530cba69fb833db"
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

      Hotkeys via Hammerspoon (F18 / Ctrl+Cmd+D toggle, Escape cancels):
        cp #{opt_pkgshare}/hammerspoon/init.lua ~/.hammerspoon/ane-dictate.lua
        echo 'dofile(hs.configdir .. "/ane-dictate.lua")' >> ~/.hammerspoon/init.lua
      To make the MacBook dictation key send F18 (until the next reboot):
        python3 #{opt_pkgshare}/hammerspoon/keymap.py apply

      macOS asks for microphone access the first time the daemon records.
    EOS
  end

  test do
    assert_match "usage: ane-dictate", shell_output("#{bin}/ane-dictate --help")
    assert_match "no daemon", shell_output("#{bin}/ane-dictate status --socket #{testpath}/none.sock 2>&1", 1)
  end
end
