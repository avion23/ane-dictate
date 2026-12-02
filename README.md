# ane-dictate

Local live dictation for Apple silicon Macs. A warm daemon keeps the
[Whistle](https://huggingface.co/Cactus-Compute/whistle) speech model loaded: the encoder runs on the Apple Neural
Engine through [ane-native](https://github.com/paoloanzn/ane-native), the greedy decoder on the CPU (FP16 NEON).
A 7 s utterance transcribes in about 30 ms (≈3 ms ANE, ≈25 ms CPU) on an M4 Max. No network, no cloud, no Python at
runtime, no Hammerspoon.

Languages: English, German, French, Spanish, Italian, Dutch, Polish (auto-detected or fixed with `--lang`).

## Install

```sh
brew tap avion23/ane-dictate https://github.com/avion23/ane-dictate
brew install avion23/ane-dictate/ane-dictate   # or: cmake -B build && cmake --build build && cmake --install build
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
ane-dictate serve [--backend whistle|parakeet] [--precision fp16|q8|q4] [--model DIR] [--socket PATH]
                  [--lang auto|en|de|fr|es|it|nl|pl] [--no-hotkey]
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

### Parakeet backend (GPU)

`--backend parakeet` (or `$ANE_DICTATE_BACKEND`) runs [NVIDIA Parakeet TDT 0.6B
v3](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3) natively on the GPU through MLX (`brew install mlx`
before building; `-DANE_DICTATE_MLX=OFF` builds without it). It detects 25 European languages itself and ignores a
fixed `--lang`. Download `model.safetensors` and `tokenizer.vocab` of `mlx-community/parakeet-tdt-0.6b-v3`
into `~/Library/Application Support/ane-dictate/parakeet` (the default `--model` for this backend).
`--precision` (or `$ANE_DICTATE_PRECISION`) picks fp16 weights (default) or 8/4-bit quantized linear layers; q4 keeps
the subsampling projection at 8 bits. A 7 s utterance takes about 35 ms on an M4 Max.

### Protocol

One request line per connection on the Unix socket, one reply line (`OK [text]` or `ERR message`):
`START`, `STOP [lang]`, `ABORT`, `STATUS`, `TRANSCRIBE /absolute/path.wav [lang]`.

## Live dictation

`ane-dictate serve` installs a global hotkey (disable with `--no-hotkey`):

- **F18** or **Ctrl+Cmd+D** starts dictation. About every 375 ms the daemon re-transcribes the recording and types
  the words that two consecutive transcripts agree on at the cursor (LocalAgreement-2). Typed text is never taken
  back, so a word the model revises later stays as first typed.
- Pressing the hotkey again stops recording, transcribes once more and types the rest.
- **Escape** while dictating cancels and discards whatever has not been typed yet.

Text is typed as synthetic Unicode key events, so the clipboard (and clipboard managers such as CopyClip) is never
touched. Dictation runs in windows of up to 22 s cut at pauses, so it can go on for the 5 minute recording limit.

The hotkey and typing need Accessibility permission. Until it is granted the daemon logs a one-line hint and serves
only the socket. Allow `ane-dictate` in System Settings → Privacy & Security → Accessibility, then restart it with
`brew services restart ane-dictate`. macOS ties the grant to the binary's path, so grant it again after an upgrade.

The MacBook dictation (microphone) key does not reach event taps. Optionally remap it to F18 (until the next reboot):

```sh
python3 "$(brew --prefix)/share/ane-dictate/scripts/keymap.py" apply   # also: reset, status
```

## License

Apache-2.0. The Whistle weights are downloaded separately under their own license.
