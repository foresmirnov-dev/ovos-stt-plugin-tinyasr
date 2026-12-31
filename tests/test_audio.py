"""Tests for PCM decoding and anti-aliased resampling."""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from ovos_stt_plugin_tinyasr.audio import (
    _MAX_FIR_HALF_LEN,
    pcm_bytes_to_float32,
    pcm_to_float32_16k,
    resample_audio,
)


def test_pcm_16bit_mono_and_stereo() -> None:
    t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    raw = (sine * 32767.0).astype("<i2").tobytes()
    out = pcm_to_float32_16k(raw, rate=16000, width=2, channels=1)
    assert out.dtype == np.float32
    assert np.allclose(out, sine, atol=1e-3)

    left = np.full(800, 16384, dtype="<i2")
    right = np.full(800, -16384, dtype="<i2")
    stereo = np.column_stack((left, right)).reshape(-1).tobytes()
    assert np.allclose(pcm_bytes_to_float32(stereo, width=2, channels=2), 0.0, atol=1e-5)


def test_pcm_widths_8_24_32() -> None:
    out8 = pcm_bytes_to_float32(bytes([128, 255, 0]), width=1, channels=1)
    assert np.isclose(out8[0], 0.0, atol=1e-4)
    assert out8[1] > 0.98 and out8[2] <= -0.99

    b24 = bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0xC0])
    assert np.allclose(pcm_bytes_to_float32(b24, width=3, channels=1), [0.0, 0.5, -0.5], atol=1e-5)

    arr32 = np.array([0, 1 << 30, -(1 << 30)], dtype="<i4").tobytes()
    out32 = pcm_bytes_to_float32(arr32, width=4, channels=1)
    assert np.allclose(out32, [0.0, 0.5, -0.5], atol=1e-5)


def test_resample_nyquist_chunked_and_fir_cap() -> None:
    # Even-length 8 kHz -> 16 kHz upsampling Nyquist amplitude must stay ~0.5
    nyq = (0.5 * ((-1.0) ** np.arange(160))).astype(np.float32)
    up = resample_audio(nyq, src_rate=8000, dst_rate=16000)
    assert len(up) == 320
    assert np.isclose(np.max(np.abs(up)), 0.5, atol=1e-3)

    # Even-length downsampling keeps full real Nyquist bin energy (~1.0)
    t_nyq = np.linspace(0, 0.1, 100, endpoint=False, dtype=np.float64)
    sig_nyq = np.cos(2.0 * np.pi * 200.0 * t_nyq).astype(np.float32)
    dn = resample_audio(sig_nyq, src_rate=1000, dst_rate=400)
    assert len(dn) == 40
    assert np.isclose(np.max(np.abs(dn)), 1.0, atol=1e-2)

    # Chunked FFT resampling for > 10 s non-integer audio
    t_long = np.linspace(0, 12.0, 11025 * 12, endpoint=False, dtype=np.float32)
    sig_long = 0.4 * np.sin(2.0 * np.pi * 440.0 * t_long)
    with mock.patch("ovos_stt_plugin_tinyasr.audio.np.fft.rfft", wraps=np.fft.rfft) as spy_rfft:
        out_long = resample_audio(sig_long, src_rate=11025, dst_rate=16000)
    assert spy_rfft.call_count == 2
    assert len(out_long) == 16000 * 12

    # High decimation ratio caps FIR half_len at _MAX_FIR_HALF_LEN
    with mock.patch("ovos_stt_plugin_tinyasr.audio.np.kaiser", wraps=np.kaiser) as spy_kaiser:
        resample_audio(np.zeros(4000, dtype=np.float32), src_rate=192000, dst_rate=4000)
    assert spy_kaiser.call_args.args[0] == 2 * _MAX_FIR_HALF_LEN + 1


def test_resample_tiny_clipping_and_invalid() -> None:
    for n in (1, 2):
        out = resample_audio(np.full(n, 0.25, dtype=np.float32), src_rate=48000, dst_rate=16000)
        assert len(out) == 1 and np.isclose(out[0], 0.25, atol=1e-5)

    sq = np.concatenate([np.ones(400, dtype=np.float32), -np.ones(400, dtype=np.float32)])
    clipped = resample_audio(sq, src_rate=8000, dst_rate=16000)
    assert np.max(clipped) <= 1.0 and np.min(clipped) >= -1.0

    with pytest.raises(ValueError):
        pcm_bytes_to_float32(b"\x00\x00", width=5, channels=1)
    with pytest.raises(ValueError):
        resample_audio(np.zeros(10, dtype=np.float32), src_rate=0, dst_rate=16000)
