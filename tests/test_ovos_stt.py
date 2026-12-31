"""Unit and native tests for ovos-stt-plugin-tinyasr (OPM, P0/P1 regressions, STT, LID)."""

from __future__ import annotations

import os
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from ovos_plugin_manager.audio_transformers import (
    find_audio_transformer_plugins,
    get_audio_transformer_configs,
)
from ovos_plugin_manager.stt import find_stt_plugins, get_stt_configs
from ovos_plugin_manager.utils.audio import AudioData

from ovos_stt_plugin_tinyasr import (
    TinyASREngine,
    TinyASRError,
    TinyASRLangClassifier,
    TinyASRLangClassifierConfig,
    TinyASRSTT,
    TinyASRSTTConfig,
    TinyLIDEngine,
    _audio_data_to_16k_float32,
)
from ovos_stt_plugin_tinyasr.engine import (
    EXPECTED_ABI_VERSION,
    _build_lang_lookup,
    _read_model_bytes,
    find_library,
    find_model_dir,
    resolve_model_paths,
)

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_RU_WAV = _FIXTURES_DIR / "ru_sample.wav"
_EN_WAV = _FIXTURES_DIR / "en_sample.wav"


def _wav_to_audio_data(path: Path) -> AudioData:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        return AudioData(raw, wf.getframerate(), wf.getsampwidth())


def _make_fake_model_dir(tmp_path: Path, *, with_lid: bool = True) -> Path:
    mdir = tmp_path / "models"
    mdir.mkdir()
    (mdir / "demo.tzf").write_bytes(b"tzf")
    (mdir / "silero_vad.onnx").write_bytes(b"vad")
    if with_lid:
        (mdir / "tinylid.bin").write_bytes(b"lid")
    return mdir


def _make_fake_lib(
    tmp_path: Path,
    *,
    abi: int = EXPECTED_ABI_VERSION,
) -> tuple[Path, mock.MagicMock]:
    lib_file = tmp_path / "libtinyasr.so.0"
    lib_file.write_bytes(b"fake")
    fake_lib = mock.MagicMock()
    fake_lib.tinyasr_version.return_value = abi
    fake_lib.tinyasr_last_error.return_value = b""
    fake_lib.tinyasr_load_file.return_value = 0x1001
    fake_lib.tinyasr_lang_count.return_value = 2
    fake_lib.tinyasr_lang.side_effect = lambda _ptr, idx: [b"de", b"fr"][idx]
    fake_lib.tinylid_load.return_value = 0x2002
    fake_lib.tinylid_set_vad.return_value = 0
    fake_lib.tinylid_num_languages.return_value = 2
    fake_lib.tinylid_language.side_effect = lambda _ptr, idx: [b"ku-Sorani", b"ku-Kurmanji"][idx]
    fake_lib.tinylid_detect.return_value = 0
    fake_lib.tinyasr_file_new.return_value = 0x3003
    fake_lib.tinyasr_file_next.return_value = None
    return lib_file, fake_lib


# ---------------------------------------------------------------------------
# Pure unit tests (no native library or model files required)
# ---------------------------------------------------------------------------


def test_all_four_opm_entry_points() -> None:
    stt_plugins = find_stt_plugins()
    assert stt_plugins.get("ovos-stt-plugin-tinyasr") is TinyASRSTT

    stt_configs = get_stt_configs()
    assert "ovos-stt-plugin-tinyasr" in stt_configs
    assert "ru" in TinyASRSTTConfig
    assert TinyASRSTTConfig["ru"][0]["priority"] == 40
    assert TinyASRSTTConfig["ru"][0]["meta"]["priority"] == 40

    tr_plugins = find_audio_transformer_plugins()
    assert tr_plugins.get("ovos-audio-transformer-plugin-tinyasr") is TinyASRLangClassifier

    tr_configs = get_audio_transformer_configs()
    assert "ovos-audio-transformer-plugin-tinyasr" in tr_configs
    assert "ovos-audio-transformer-plugin-tinyasr" in TinyASRLangClassifierConfig


def test_offline_runtime_requirements() -> None:
    for cls in (TinyASRSTT, TinyASRLangClassifier):
        req = cls.runtime_requirements
        assert req.internet_before_load is False
        assert req.network_before_load is False
        assert req.requires_internet is False
        assert req.requires_network is False
        assert req.no_internet_fallback is True
        assert req.no_network_fallback is True


def test_p0_1_8bit_unsigned_audiodata_silence_not_corrupted() -> None:
    """8-bit unsigned WAV silence is 0x80 and must decode to 0.0 (not -1.0 DC)."""
    audio_8bit = AudioData(bytes([0x80] * 1600), 16000, 1)
    samples = _audio_data_to_16k_float32(audio_8bit)
    assert samples.shape == (1600,)
    assert np.allclose(samples, 0.0, atol=1e-5)


def test_p0_2_p0_3_set_valid_langs_and_duck_typed_audiodata(tmp_path: Path) -> None:
    """valid_langs as a set must not raise TypeError; foreign AudioData objects must work."""
    mdir = _make_fake_model_dir(tmp_path, with_lid=True)
    lib_file, fake_lib = _make_fake_lib(tmp_path)

    class _ForeignAudioData:
        def __init__(self) -> None:
            self.frame_data = b"\x00\x00" * 1600
            self.sample_rate = 16000
            self.sample_width = 2

    with mock.patch("ovos_stt_plugin_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        clf = TinyASRLangClassifier(
            config={
                "model_dir": str(mdir),
                "lib_path": str(lib_file),
                "cpu_threads": None,
            }
        )
        try:
            assert clf.engine.threads == 4
            lang, prob = clf.detect(_ForeignAudioData(), valid_langs={"en", "ru"})
            assert isinstance(lang, str)
            assert prob == 0.0
        finally:
            clf.default_shutdown()
            assert clf.engine.is_closed


def test_p1_1_dynamic_instance_available_languages_and_single_pass_transcribe(
    tmp_path: Path,
) -> None:
    """Instance available_languages reflects model languages; transcribe() runs single pass."""
    mdir = _make_fake_model_dir(tmp_path, with_lid=True)
    lib_file, fake_lib = _make_fake_lib(tmp_path)
    fake_lib.tinylid_detect.return_value = 1
    fake_lib.tinylid_detect.side_effect = None

    def _detect_side_effect(_ptr, _pcm, _n, _cand, lang_buf, _len, prob_p):
        lang_buf.value = b"de"
        prob_p._obj.value = 0.91
        return 1

    fake_lib.tinylid_detect.side_effect = _detect_side_effect
    fake_lib.tinyasr_file_next.side_effect = [b'[{"text":"Hallo"}]', None, None]

    with mock.patch("ovos_stt_plugin_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        plugin = TinyASRSTT(
            config={
                "model_dir": str(mdir),
                "lib_path": str(lib_file),
                "lang": "de",
                "beam_size": None,
                "cpu_threads": None,
            }
        )
        try:
            assert TinyASRSTT.available_languages == {"en", "ru", "uk"}
            assert plugin.available_languages == {"de", "fr"}
            assert plugin.beam_size == 4
            assert plugin.cpu_threads == 4

            audio = AudioData(b"\x00\x00" * 1600, 16000, 2)
            hyps = plugin.transcribe(audio, lang="auto")
            assert len(hyps) == 1
            assert hyps[0][0] == "Hallo"
            assert np.isclose(hyps[0][1], 0.91, atol=1e-4)
            # Single-pass: tinylid_detect called ONCE (not twice via detect_language + execute)
            assert fake_lib.tinylid_detect.call_count == 1
        finally:
            plugin.shutdown()


def test_p1_2_tinylid_preserves_kurdish_dialects(tmp_path: Path) -> None:
    mdir = _make_fake_model_dir(tmp_path, with_lid=True)
    lib_file, fake_lib = _make_fake_lib(tmp_path)

    lookup = _build_lang_lookup(["ku-Sorani", "ku-Kurmanji", "en"])
    assert lookup["ku-sorani"] == "ku-Sorani"
    assert lookup["ku-kurmanji"] == "ku-Kurmanji"

    with mock.patch("ovos_stt_plugin_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        with TinyLIDEngine(model_dir=mdir, lib_path=lib_file, threads=1) as lid:
            lid.detect_language(
                np.zeros(1600, dtype=np.float32),
                valid_langs=["ku-sorani", "ku-Kurmanji"],
            )
            cand_bytes = fake_lib.tinylid_detect.call_args.args[3]
            assert cand_bytes == b"ku-Sorani,ku-Kurmanji"


def test_abi_mismatch_paths_and_closed_empty_checks(tmp_path: Path) -> None:
    mdir = _make_fake_model_dir(tmp_path, with_lid=True)
    lib_file, fake_lib = _make_fake_lib(tmp_path, abi=9)

    with mock.patch("ovos_stt_plugin_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        with pytest.raises(TinyASRError, match="ABI version 9"):
            TinyASREngine(model_dir=mdir, lib_path=lib_file, threads=1)
        with pytest.raises(TinyASRError, match="ABI version 9"):
            TinyLIDEngine(model_dir=mdir, lib_path=lib_file, threads=1)
    fake_lib.tinyasr_load_file.assert_not_called()
    fake_lib.tinylid_load.assert_not_called()

    # Path traversal and explicit missing paths
    (tmp_path / "escape.tzf").write_bytes(b"x")
    with pytest.raises(TinyASRError, match="escapes model directory"):
        resolve_model_paths(model="../escape.tzf", model_dir=mdir)
    with pytest.raises(TinyASRError, match="Explicit libtinyasr path not found"):
        find_library(tmp_path / "missing.so")
    with pytest.raises(TinyASRError, match="Explicit model directory not found"):
        find_model_dir(tmp_path / "missing-dir")
    with pytest.raises(TinyASRError, match="not a regular file"):
        _read_model_bytes(tmp_path)

    # Closed check before empty input return
    fake_lib.tinyasr_version.return_value = EXPECTED_ABI_VERSION
    with mock.patch("ovos_stt_plugin_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        eng = TinyASREngine(model_dir=mdir, lib_path=lib_file, threads=1)
        eng.close()
        with pytest.raises(TinyASRError, match="closed"):
            eng.detect_language(np.empty(0, dtype=np.float32))
        with pytest.raises(TinyASRError, match="closed"):
            eng.transcribe(np.empty(0, dtype=np.float32))

        lid = TinyLIDEngine(model_dir=mdir, lib_path=lib_file, threads=1)
        lid.close()
        with pytest.raises(TinyASRError, match="closed"):
            lid.detect_language(np.empty(0, dtype=np.float32))

    # No-LID confidence must be 0.0 (not 1.0)
    mdir_nolid = tmp_path / "models_nolid"
    mdir_nolid.mkdir()
    (mdir_nolid / "demo.tzf").write_bytes(b"tzf")
    (mdir_nolid / "silero_vad.onnx").write_bytes(b"vad")
    with mock.patch("ovos_stt_plugin_tinyasr.engine.ctypes.CDLL", return_value=fake_lib):
        with TinyASREngine(model_dir=mdir_nolid, lib_path=lib_file, threads=1) as eng_nl:
            assert not eng_nl.has_lid
            _, prob = eng_nl.detect_language(np.ones(1600, dtype=np.float32))
            assert prob == 0.0


# ---------------------------------------------------------------------------
# Native tests (require libtinyasr.so.0 + model files via TINYASR_MODEL_DIR)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stt() -> TinyASRSTT:
    plugin = TinyASRSTT(config={"lang": "ru-ru", "cpu_threads": 4, "beam_size": 4})
    yield plugin
    plugin.shutdown()


@pytest.mark.native
def test_silence_and_tone_return_empty_string(stt: TinyASRSTT) -> None:
    silence = AudioData(b"\x00\x00" * (16000 * 3), 16000, 2)
    assert stt.execute(silence, language="ru") == ""
    assert stt.execute(silence, language="en") == ""
    assert stt.execute(silence, language="auto") == ""

    t = np.linspace(0, 1.5, 24000, endpoint=False, dtype=np.float32)
    tone_pcm = (0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2").tobytes()
    assert stt.execute(AudioData(tone_pcm, 16000, 2), language="auto") == ""


@pytest.mark.native
def test_bundled_speech_fixtures_stt_and_standalone_lid(stt: TinyASRSTT) -> None:
    assert _RU_WAV.is_file() and _EN_WAV.is_file()
    ru_audio = _wav_to_audio_data(_RU_WAV)
    en_audio = _wav_to_audio_data(_EN_WAV)

    ru_hyps = stt.transcribe(ru_audio, lang="auto")
    assert len(ru_hyps) == 1
    assert "погод" in ru_hyps[0][0].lower()
    assert ru_hyps[0][1] > 0.7
    assert stt.execute(ru_audio, language="ru-RU") == ru_hyps[0][0]

    en_hyps = stt.transcribe(en_audio, lang="auto")
    assert len(en_hyps) == 1
    assert "light" in en_hyps[0][0].lower()
    assert en_hyps[0][1] > 0.7

    lang, prob = stt.detect_language(ru_audio, valid_langs={"en", "ru"})
    assert lang == "ru" and prob > 0.7

    # Standalone TinyASRLangClassifier (no .tzf loaded)
    clf = TinyASRLangClassifier(config={"cpu_threads": 2})
    try:
        assert isinstance(clf.engine, TinyLIDEngine)
        assert "ku-Sorani" in clf.engine.languages
        with wave.open(str(_EN_WAV), "rb") as wf:
            c_lang, c_prob = clf.detect(
                wf.readframes(wf.getnframes()),
                valid_langs={"en", "ru"},
                sample_rate=wf.getframerate(),
                sample_width=wf.getsampwidth(),
            )
        assert c_lang == "en" and c_prob > 0.7

        # AudioData transform() contract (explicit valid_langs property since test isolates config)
        with mock.patch.object(
            TinyASRLangClassifier,
            "valid_langs",
            new_callable=mock.PropertyMock,
            return_value=["en", "ru"],
        ):
            _, meta = clf.transform(ru_audio)
        assert meta["stt_lang"] == "ru"
        assert meta["lang_probability"] > 0.7
    finally:
        clf.default_shutdown()


@pytest.mark.native
def test_opt_in_external_wav(stt: TinyASRSTT) -> None:
    wav_str = os.environ.get("TINYASR_TEST_WAV")
    if not wav_str or not Path(wav_str).is_file():
        return
    assert stt.execute(_wav_to_audio_data(Path(wav_str)), language="auto").strip() != ""
