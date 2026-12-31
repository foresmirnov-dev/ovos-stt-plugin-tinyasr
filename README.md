# ovos-stt-plugin-tinyasr

Ultra-lightweight offline Speech-to-Text and Language Identification plugin for [OpenVoiceOS (OVOS)](https://openvoiceos.org), powered by **[TinyASR](https://github.com/dkaraush/tinyasr)** (`libtinyasr.so.0` + Silero VAD + TinyLID).

## Highlights

- **Tiny footprint**: ~37 MiB int4 model (`en-ru-uk.tzf`), ~118–145 MiB RSS for STT (vs 384 MiB–1+ GiB for Faster-Whisper). Standalone `TinyASRLangClassifier` loads only `tinylid.bin` + `silero_vad.onnx` (~30 MiB RSS, no `.tzf` model).
- **Fast local CPU inference**: well faster than real time (`RTF ≈ 0.01–0.03`).
- **Fully offline**: declares offline `RuntimeRequirements` (`requires_internet=False`, `requires_network=False`).
- **Silence gating**: integrated Silero VAD + TinyLID prevents hallucinations on silence and pure tones.
- **Native OVOS plugin discovery**: registers `opm.stt`, `opm.stt.config`, `opm.transformer.audio`, and `opm.transformer.audio.config` entry points.
- **Single-pass `transcribe()`**: avoids double decoding/resampling and duplicate TinyLID runs when `lang="auto"`.
- **Dynamic model languages**: `stt.available_languages` reflects the actual loaded `.tzf` model (not just hardcoded defaults).

## 1. Build `libtinyasr.so.0` (ABI v10)

Upstream [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) builds a static archive (`crate-type = ["rlib", "staticlib"]`), so link `libtinyasr.so.0` from `target/release/libtinyasr.a` with `--whole-archive`:

```bash
git clone https://github.com/dkaraush/tinyasr.git
cd tinyasr
git checkout c2e03f26442ab2e4b9e14c3919a85eede2f86d84
cargo build --release --features c-api

mkdir -p ~/.local/lib
gcc -shared \
  -Wl,--whole-archive target/release/libtinyasr.a -Wl,--no-whole-archive \
  -Wl,-soname,libtinyasr.so.0 \
  -o ~/.local/lib/libtinyasr.so.0 \
  -lm -lgcc_s -lc
ln -sf libtinyasr.so.0 ~/.local/lib/libtinyasr.so
```

## 2. Download Models

Download the official quantized model, Silero VAD, and optional TinyLID into `~/.local/share/tinyasr`:

```bash
python3 scripts/download_models.py --model en-ru-uk --model-dir ~/.local/share/tinyasr
```

Flags: `--no-lid` (skip `tinylid.bin`), `--with-para` (also download `tinypar.tpar`), `--force` (re-download).

## 3. Installation

```bash
pip install .
```

## OVOS Configuration (`~/.config/mycroft/mycroft.conf`)

### Speech-to-Text (`TinyASRSTT`)

```json
{
  "stt": {
    "module": "ovos-stt-plugin-tinyasr",
    "ovos-stt-plugin-tinyasr": {
      "lang": "ru",
      "auto_detect": false,
      "beam_size": 4,
      "cpu_threads": 4,
      "model_dir": "~/.local/share/tinyasr"
    }
  }
}
```

### Standalone Language Detector (`TinyASRLangClassifier`)

Loads only `tinylid.bin` + `silero_vad.onnx` (~30 MiB RSS, no `.tzf` model required):

```json
{
  "listener": {
    "audio_transformers": {
      "ovos-audio-transformer-plugin-tinyasr": {
        "cpu_threads": 2,
        "model_dir": "~/.local/share/tinyasr"
      }
    }
  }
}
```

### Configuration Keys

| Key | Default | Applies to | Description |
|---|---|---|---|
| `lang` | OVOS default | STT | Default BCP-47/ISO language code (e.g. `ru`, `en`, `uk`) |
| `auto_detect` | `false` | STT | Run TinyLID automatically when `language` is omitted |
| `beam_size` | `4` | STT | Decoder beam width (`0` = library default, `1` = greedy) |
| `cpu_threads` (alias `threads`) | `4` | STT, LID | CPU threads (`1..256`) |
| `initial_prompt` | `null` | STT | Optional domain/entity biasing text passed to `tinyasr_file_set_context` |
| `model` | first `*.tzf` | STT | Model filename/stem inside `model_dir` or absolute `.tzf` path |
| `model_dir` | `$TINYASR_MODEL_DIR` or `~/.local/share/tinyasr` | STT, LID | Directory containing model files |
| `vad_path` | `<model_dir>/silero_vad.onnx` | STT, LID | Explicit path to `silero_vad.onnx` |
| `lid_path` | `<model_dir>/tinylid.bin` | STT, LID | Explicit path to `tinylid.bin` |
| `para_path` | `null` | STT | Optional path to `tinypar.tpar` |
| `lib_path` | `$TINYASR_LIB` or auto-discovered | STT, LID | Explicit path to `libtinyasr.so.0` |

## Benchmarks (Illustrative)

Measured on a modern x86_64 laptop CPU (`cpu_threads=4, beam_size=4`, `en-ru-uk.tzf`, ABI v10):

| Metric | Result |
|---|---|
| Russian TTS sample (`3.02s`, `ru_sample.wav`) | `RTF ≈ 0.020` (~60 ms), `lang=ru` (`prob=0.957`) |
| English TTS sample (`3.50s`, `en_sample.wav`) | `RTF ≈ 0.014` (~49 ms), `lang=en` (`prob=0.885`) |
| Digital silence (`3.0s`) & pure tone (`1.5s`) | Empty string (0 hallucinations) |
| Standalone `TinyASRLangClassifier` RSS | ~30 MiB |

## Limitations

- **Linux-first**: requires `libtinyasr.so.0` built for **ABI v10**.
- **Utterance-level (non-streaming)**: transcribes completed `AudioData` buffers (`can_stream = False`).
- **Chunked non-integer resampling**: audio longer than 10 seconds at non-integer ratios (e.g. 44.1 kHz → 16 kHz) is FFT-resampled in independent 10-second chunks to bound memory.
- **Language coverage** depends on the loaded `.tzf` model file (e.g. `en-ru-uk.tzf`).

## Running Tests

Install development dependencies:

```bash
pip install -e ".[dev]"
```

Run pure unit tests (no native library or model files required):

```bash
pytest -m "not native" -v
```

Run the full suite including real `libtinyasr.so.0` tests using bundled fixtures (`tests/fixtures/ru_sample.wav`, `tests/fixtures/en_sample.wav`):

```bash
TINYASR_MODEL_DIR=~/.local/share/tinyasr pytest -v
```

Lint:

```bash
ruff check .
```

## Third-Party Licenses

- **ovos-stt-plugin-tinyasr** (this repository): [Apache-2.0](LICENSE)
- **TinyASR / `libtinyasr`**: Apache-2.0 (`https://github.com/dkaraush/tinyasr`)
- **Silero VAD**: MIT (`https://github.com/snakers4/silero-vad`)
- **OpenVoiceOS (`ovos-plugin-manager`, `ovos-utils`)**: Apache-2.0 (`https://github.com/OpenVoiceOS`)
