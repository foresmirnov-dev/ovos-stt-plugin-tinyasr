"""OpenVoiceOS STT and AudioLanguageDetector plugins backed by TinyASR."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from ovos_plugin_manager.templates.stt import STT
from ovos_plugin_manager.templates.transformers import AudioLanguageDetector
from ovos_plugin_manager.utils.audio import AudioData
from ovos_utils import classproperty
from ovos_utils.log import LOG
from ovos_utils.process_utils import RuntimeRequirements

from .audio import pcm_to_float32_16k
from .engine import AUTO_LANGUAGE, TinyASREngine, TinyASRError, TinyLIDEngine
from .version import __version__

__all__ = [
    "__version__",
    "TinyASRSTT",
    "TinyASRLangClassifier",
    "TinyASRSTTConfig",
    "TinyASRLangClassifierConfig",
    "TinyASREngine",
    "TinyLIDEngine",
    "TinyASRError",
]

_OFFLINE_RUNTIME_REQUIREMENTS = RuntimeRequirements(
    internet_before_load=False,
    network_before_load=False,
    requires_internet=False,
    requires_network=False,
    no_internet_fallback=True,
    no_network_fallback=True,
)


def _cfg_int(value: Any, default: int) -> int:
    if value is None:
        return default
    return int(value)


def _is_audio_data(obj: Any) -> bool:
    """Duck-type AudioData so both OVOS and speech_recognition.AudioData work."""
    return not isinstance(obj, (bytes, bytearray, memoryview)) and (
        hasattr(obj, "frame_data") or hasattr(obj, "get_raw_data")
    )


def _audio_data_to_16k_float32(audio: AudioData | Any) -> np.ndarray:
    """Convert an OVOS or speech_recognition AudioData object to 16 kHz mono float32."""
    rate = int(getattr(audio, "sample_rate", 16000))
    width = int(getattr(audio, "sample_width", 2))
    channels = int(getattr(audio, "channels", 1))
    # Read frame_data directly: AudioData.get_raw_data() converts 8-bit unsigned PCM
    # to signed int8 (turning silence 0x80 into -1.0 DC).
    frame_data = getattr(audio, "frame_data", None)
    if frame_data is not None:
        raw = bytes(frame_data)
    else:
        raw = audio.get_raw_data(convert_width=width)
    return pcm_to_float32_16k(raw, rate=rate, width=width, channels=channels)


class _AvailableLanguagesDescriptor:
    """Return dynamic model languages on instances, default LANGUAGES on the class."""

    def __get__(
        self,
        instance: TinyASRSTT | None,
        owner: type[TinyASRSTT] | None = None,
    ) -> set[str]:
        if instance is not None:
            eng = getattr(instance, "engine", None)
            if eng is not None:
                return set(eng.languages)
        if owner is not None:
            return set(owner.LANGUAGES.keys())
        return set()


class TinyASRSTT(STT):
    """Offline OpenVoiceOS STT plugin using libtinyasr + Silero VAD + TinyLID."""

    LANGUAGES = {
        "en": "english",
        "ru": "russian",
        "uk": "ukrainian",
    }

    available_languages = _AvailableLanguagesDescriptor()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.beam_size = max(0, _cfg_int(self.config.get("beam_size"), 4))
        raw_threads = self.config.get("cpu_threads")
        if raw_threads is None:
            raw_threads = self.config.get("threads")
        self.cpu_threads = _cfg_int(raw_threads, 4)
        self.initial_prompt = self.config.get("initial_prompt")
        self.auto_detect = bool(self.config.get("auto_detect", False))

        self.engine = TinyASREngine(
            model=self.config.get("model"),
            model_dir=self.config.get("model_dir"),
            vad_path=self.config.get("vad_path"),
            lid_path=self.config.get("lid_path"),
            para_path=self.config.get("para_path"),
            lib_path=self.config.get("lib_path"),
            threads=self.cpu_threads,
            beam_size=self.beam_size,
        )
        LOG.info(
            "TinyASRSTT initialized (model=%s, languages=%s, lid=%s, threads=%d)",
            self.engine.model_name,
            ",".join(self.engine.languages),
            self.engine.has_lid,
            self.engine.threads,
        )

    @classproperty
    def runtime_requirements(cls) -> RuntimeRequirements:
        return _OFFLINE_RUNTIME_REQUIREMENTS

    def _resolve_requested_language(self, language: str | None) -> str:
        raw = (
            language
            if language is not None
            else (AUTO_LANGUAGE if self.auto_detect else self.lang)
        )
        cleaned = raw.strip() if isinstance(raw, str) else ""
        if not cleaned or cleaned.lower() == AUTO_LANGUAGE:
            return AUTO_LANGUAGE
        try:
            return self.engine.resolve_language(cleaned)
        except TinyASRError:
            if self.engine.has_lid:
                LOG.warning(
                    "Requested language '%s' is not supported by TinyASR model %s; "
                    "falling back to auto-detection",
                    cleaned,
                    self.engine.model_name,
                )
                return AUTO_LANGUAGE
            fallback = self.engine.languages[0]
            LOG.warning(
                "Requested language '%s' is not supported by TinyASR model %s; "
                "TinyLID unavailable, falling back to '%s'",
                cleaned,
                self.engine.model_name,
                fallback,
            )
            return fallback

    def detect_language(
        self,
        audio: AudioData,
        valid_langs: Iterable[str] | None = None,
    ) -> tuple[str, float]:
        samples = _audio_data_to_16k_float32(audio)
        candidates = list(valid_langs) if valid_langs is not None else None
        lang, prob = self.engine.detect_language(samples, valid_langs=candidates)
        if lang is None:
            fallback = (
                candidates[0].split("-")[0].lower()
                if candidates
                else (self.lang.split("-")[0].lower() if self.lang else self.engine.languages[0])
            )
            return fallback, 0.0
        return lang, prob

    def transcribe(
        self,
        audio: AudioData,
        lang: str | None = None,
    ) -> list[tuple[str, float]]:
        """Single-pass transcription avoiding redundant decode/LID when lang='auto'."""
        samples = _audio_data_to_16k_float32(audio)
        resolved = self._resolve_requested_language(lang)
        result = self.engine.transcribe(
            samples,
            language=resolved,
            beam_size=self.beam_size,
            initial_prompt=self.initial_prompt,
        )
        if result.language_probability is not None:
            confidence = float(result.language_probability)
        else:
            confidence = 1.0 if result.text else 0.0
        return [(result.text, confidence)]

    def execute(self, audio: AudioData, language: str | None = None) -> str:
        samples = _audio_data_to_16k_float32(audio)
        resolved = self._resolve_requested_language(language)
        result = self.engine.transcribe(
            samples,
            language=resolved,
            beam_size=self.beam_size,
            initial_prompt=self.initial_prompt,
        )
        return result.text

    def shutdown(self) -> None:
        self.engine.close()


class TinyASRLangClassifier(AudioLanguageDetector):
    """OVOS audio transformer plugin for spoken language identification via standalone TinyLID.

    Loads only tinylid.bin + silero_vad.onnx (~30 MB RSS) without loading the full .tzf ASR model.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__("ovos-audio-transformer-plugin-tinyasr", 10, config)
        raw_threads = self.config.get("cpu_threads")
        if raw_threads is None:
            raw_threads = self.config.get("threads")
        threads = _cfg_int(raw_threads, 4)
        self.engine = TinyLIDEngine(
            model_dir=self.config.get("model_dir"),
            lid_path=self.config.get("lid_path"),
            vad_path=self.config.get("vad_path"),
            lib_path=self.config.get("lib_path"),
            threads=threads,
        )

    @classproperty
    def runtime_requirements(cls) -> RuntimeRequirements:
        return _OFFLINE_RUNTIME_REQUIREMENTS

    def detect(
        self,
        audio_data: bytes | AudioData | Any,
        valid_langs: Iterable[str] | None = None,
        sample_rate: int | None = None,
        sample_width: int | None = None,
    ) -> tuple[str, float]:
        if _is_audio_data(audio_data):
            samples = _audio_data_to_16k_float32(audio_data)
        else:
            rate = int(sample_rate if sample_rate is not None else self.sample_rate)
            width = int(sample_width if sample_width is not None else self.sample_width)
            channels = int(getattr(self, "channels", 1))
            samples = pcm_to_float32_16k(
                bytes(audio_data),
                rate=rate,
                width=width,
                channels=channels,
            )

        raw_candidates = valid_langs if valid_langs is not None else self.valid_langs
        candidates = list(raw_candidates) if raw_candidates is not None else []
        lang, prob = self.engine.detect_language(samples, valid_langs=candidates or None)
        if lang is None:
            fallback = (
                candidates[0].split("-")[0].lower()
                if candidates
                else (self.engine.languages[0] if self.engine.languages else "en")
            )
            return fallback, 0.0
        return lang, prob

    def default_shutdown(self) -> None:
        self.engine.close()

    def shutdown(self) -> None:
        self.default_shutdown()


TinyASRSTTConfig = {
    lang: [
        {
            "lang": lang,
            "beam_size": 4,
            "cpu_threads": 4,
            "priority": 40,
            "meta": {
                "priority": 40,
                "display_name": "TinyASR (offline int4)",
                "offline": True,
            },
        }
    ]
    for lang in TinyASRSTT.LANGUAGES
}

TinyASRLangClassifierConfig = {
    "ovos-audio-transformer-plugin-tinyasr": [
        {
            "cpu_threads": 4,
            "priority": 10,
            "meta": {
                "priority": 10,
                "display_name": "TinyLID Language Detector (offline)",
                "offline": True,
            },
        }
    ]
}
