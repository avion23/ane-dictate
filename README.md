# ane-dictate

Local push-to-talk dictation for Apple silicon Macs. A warm daemon keeps the
[Whistle](https://huggingface.co/Cactus-Compute/whistle) speech model loaded: the encoder runs on the Apple Neural
Engine through [ane-native](https://github.com/paoloanzn/ane-native), the greedy decoder on the CPU (FP16 NEON).
A 7 s utterance transcribes in about 30 ms (≈3 ms ANE, ≈25 ms CPU) on an M4 Max. No network, no cloud, no Python at
runtime.

Languages: English, German, French, Spanish, Italian, Dutch, Polish (auto-detected or fixed with `--lang`).

## Install

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install --HEAD avion23/ane-dictate/ane-dictate   # or: cmake -B build && cmake --build build && cmake --install build
uv run --script "$(brew --prefix)/share/ane-dictate/scripts/export.py" --download \
  --out "$HOME/Library/Application Support/ane-dictate/model"
brew services start ane-dictate
```

The export fetches the pinned checkpoint (≈220 MB) into `~/Library/Caches/ane-dictate` and writes `encoder.mil`,
`weight.bin`, `decoder.bin` and `vocab.bin`. The daemon compiles the encoder for the Neural Engine at startup
(≈20 s), then answers every request warm. macOS asks for microphone access on the first recording.

Building from source needs CMake ≥ 3.28. It fetches ane-native at the pinned commit; pass
`-DANE_NATIVE_SOURCE_DIR=/path/to/ane-native` to build offline against a local checkout.

## Use

```sh
ane-dictate serve [--model DIR] [--socket PATH] [--lang auto|en|de|fr|es|it|nl|pl]
ane-dictate start                 # start recording
ane-dictate stop [--lang LANG]    # stop and print the text
ane-dictate abort                 # stop and discard
ane-dictate status                # idle | recording
ane-dictate transcribe [--lang LANG] clip.wav   # mono 16 kHz WAV; standalone if no daemon runs
```

The model directory defaults to `$ANE_DICTATE_MODEL` or `~/Library/Application Support/ane-dictate/model`, the
socket to `$ANE_DICTATE_SOCKET` or `$TMPDIR/ane-dictate.sock` (mode 0600). Recordings are capped at 5 minutes;
audio over 30 s is transcribed in pieces cut at pauses. `stop` prints nothing for a recording under 0.15 s or of
silence. The daemon holds a lock on `<socket>.lock`, so a second one on the same socket exits at once.

### Protocol

One request line per connection on the Unix socket, one reply line (`OK [text]` or `ERR message`):
`START`, `STOP [lang]`, `ABORT`, `STATUS`, `TRANSCRIBE /absolute/path.wav [lang]`.

## Hotkey (Hammerspoon)

```sh
cp "$(brew --prefix)/share/ane-dictate/hammerspoon/init.lua" ~/.hammerspoon/ane-dictate.lua
echo 'dofile(hs.configdir .. "/ane-dictate.lua")' >> ~/.hammerspoon/init.lua
python3 "$(brew --prefix)/share/ane-dictate/hammerspoon/keymap.py" apply   # dictation key -> F18, until reboot
```

F18 (the MacBook dictation key) or Ctrl+Cmd+D starts listening; pressing again transcribes and pastes at the cursor,
then restores the clipboard. Escape cancels.

## License

Apache-2.0. The Whistle weights are downloaded separately under their own license.
