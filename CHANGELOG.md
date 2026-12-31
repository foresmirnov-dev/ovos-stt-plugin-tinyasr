# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-31

### Added
- Initial release of `ovos-stt-plugin-tinyasr` providing `TinyASRSTT` (`opm.stt`), `TinyASRSTTConfig` (`opm.stt.config`), `TinyASRLangClassifier` (`opm.transformer.audio`), and `TinyASRLangClassifierConfig` (`opm.transformer.audio.config`).
- Thread-safe `ctypes` bindings for `libtinyasr.so.0` (ABI v10) with Silero VAD, TinyLID, dynamic per-instance `available_languages`, and single-pass `transcribe()`.
- Direct `frame_data` decoding for 8/16/24/32-bit PCM (avoiding 8-bit unsigned→signed DC corruption), duck-typed `AudioData` compatibility, bounded FIR decimation, and chunked FFT resampling.
- Dialect-preserving TinyLID candidate matching (e.g. `ku-Sorani` / `ku-Kurmanji`).
- Strict path validation, model size guards (128 MiB), `tinyasr_last_error()` propagation, `scripts/download_models.py`, and GitHub Actions CI.
