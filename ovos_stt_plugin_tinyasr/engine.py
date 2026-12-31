"""Thread-safe, leak-free ctypes bindings for libtinyasr (TinyASR + Silero VAD + TinyLID)."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import stat
import threading
import time
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audio import TARGET_SAMPLE_RATE, pcm_to_float32_16k

EXPECTED_ABI_VERSION = 10
AUTO_LANGUAGE = "auto"
_ERR_BUF_SIZE = 512
_LANG_BUF_SIZE = 64
_DEFAULT_PUSH_SAMPLES = TARGET_SAMPLE_RATE * 10
_MAX_MODEL_BYTES = 128 * 1024 * 1024  # 128 MiB safety guard for in-memory buffers
_MAX_THREADS = 256
_MAX_CONTEXT_CHARS = 4096


class TinyASRError(RuntimeError):
    """Raised when libtinyasr initialization or transcription fails."""


@dataclass(frozen=True)
class TinyASRResult:
    """Result of a TinyASR transcription."""

    text: str
    language: str
    language_probability: float | None = None
    words: list[dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0
    elapsed_s: float = 0.0

    @property
    def rtf(self) -> float:
        return (self.elapsed_s / self.duration_s) if self.duration_s > 0.0 else 0.0


def _sanitize_c_str(value: str | None, *, max_len: int = _MAX_CONTEXT_CHARS) -> str | None:
    if not value:
        return None
    cleaned = value.replace("\x00", "").strip()
    if not cleaned:
        return None
    return cleaned[:max_len]


def _clamp_threads(threads: int) -> int:
    val = int(threads)
    if val < 1 or val > _MAX_THREADS:
        raise TinyASRError(f"Invalid thread count {val}; expected 1..{_MAX_THREADS}")
    return val


def _read_model_bytes(path: Path, *, max_bytes: int = _MAX_MODEL_BYTES) -> bytes:
    """Read a regular model file safely with an upper size limit."""
    try:
        st = path.stat()
    except OSError as exc:
        raise TinyASRError(f"Cannot stat model file {path}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise TinyASRError(f"Model path is not a regular file: {path}")
    if st.st_size <= 0:
        raise TinyASRError(f"Model file is empty: {path}")
    if st.st_size > max_bytes:
        raise TinyASRError(
            f"Model file {path} exceeds size limit ({st.st_size} > {max_bytes} bytes)"
        )
    return path.read_bytes()


def find_library(lib_path: str | os.PathLike[str] | None = None) -> Path:
    """Locate libtinyasr shared library via explicit path, env var, or standard dirs."""
    if lib_path:
        explicit = Path(lib_path).expanduser()
        if not explicit.is_file():
            raise TinyASRError(f"Explicit libtinyasr path not found: {explicit}")
        return explicit

    env_lib = os.environ.get("TINYASR_LIB")
    if env_lib and env_lib.strip():
        explicit_env = Path(env_lib).expanduser()
        if not explicit_env.is_file():
            raise TinyASRError(f"TINYASR_LIB path not found: {explicit_env}")
        return explicit_env

    home_local = Path.home() / ".local" / "lib"
    candidates = [
        home_local / "libtinyasr.so.0",
        home_local / "libtinyasr.so",
        Path("/usr/local/lib/libtinyasr.so.0"),
        Path("/usr/local/lib/libtinyasr.so"),
        Path("/usr/lib/libtinyasr.so.0"),
        Path("/usr/lib/libtinyasr.so"),
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    found = ctypes.util.find_library("tinyasr")
    if found:
        return Path(found)

    searched = ", ".join(str(p) for p in candidates)
    raise TinyASRError(
        f"Could not locate libtinyasr shared library (searched: {searched}). "
        "Install libtinyasr.so.0 in ~/.local/lib or set TINYASR_LIB."
    )


def find_model_dir(model_dir: str | os.PathLike[str] | None = None) -> Path:
    """Locate the TinyASR models directory."""
    if model_dir:
        explicit = Path(model_dir).expanduser()
        if not explicit.is_dir():
            raise TinyASRError(f"Explicit model directory not found: {explicit}")
        return explicit

    env_dir = os.environ.get("TINYASR_MODEL_DIR")
    if env_dir and env_dir.strip():
        explicit_env = Path(env_dir).expanduser()
        if not explicit_env.is_dir():
            raise TinyASRError(f"TINYASR_MODEL_DIR directory not found: {explicit_env}")
        return explicit_env

    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    candidates = [
        xdg_data / "tinyasr",
        Path("/usr/local/share/tinyasr"),
        Path("/usr/share/tinyasr"),
    ]

    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    searched = ", ".join(str(p) for p in candidates)
    raise TinyASRError(
        f"Could not locate TinyASR model directory (searched: {searched}). "
        "Place .tzf and silero_vad.onnx in ~/.local/share/tinyasr or set TINYASR_MODEL_DIR."
    )


def resolve_model_paths(
    model: str | os.PathLike[str] | None = None,
    model_dir: str | os.PathLike[str] | None = None,
    vad_path: str | os.PathLike[str] | None = None,
    lid_path: str | os.PathLike[str] | None = None,
    para_path: str | os.PathLike[str] | None = None,
) -> tuple[Path, Path, Path | None, Path | None]:
    asr_file: Path | None = None
    aux_dir: Path | None = None

    explicit_dir = find_model_dir(model_dir) if model_dir else None

    if model:
        model_candidate = Path(model).expanduser()
        if model_candidate.is_absolute() and model_candidate.is_file():
            asr_file = model_candidate
            aux_dir = explicit_dir or model_candidate.parent
        elif model_candidate.is_absolute():
            raise TinyASRError(f"Model file not found: {model_candidate}")
        else:
            resolved_dir = explicit_dir or find_model_dir(None)
            resolved_root = resolved_dir.resolve()
            model_str = str(model)
            for name in (model_str, f"{model_str}.tzf"):
                p = resolved_dir / name
                try:
                    p_res = p.resolve()
                except OSError:
                    continue
                if not p_res.is_relative_to(resolved_root):
                    raise TinyASRError(f"Model path escapes model directory: {model}")
                if p_res.is_file():
                    asr_file = p_res
                    break
            if asr_file is None:
                raise TinyASRError(f"Model '{model}' not found in {resolved_dir}")
            aux_dir = resolved_dir
    else:
        resolved_dir = explicit_dir or find_model_dir(None)
        tzf_files = sorted(resolved_dir.glob("*.tzf"))
        if not tzf_files:
            raise TinyASRError(f"No .tzf model files found in {resolved_dir}")
        asr_file = tzf_files[0]
        aux_dir = resolved_dir

    assert aux_dir is not None and asr_file is not None

    vad_file = Path(vad_path).expanduser() if vad_path else aux_dir / "silero_vad.onnx"
    if not vad_file.is_file():
        raise TinyASRError(f"Silero VAD model not found at {vad_file}")

    lid_file: Path | None = None
    if lid_path:
        lid_file = Path(lid_path).expanduser()
        if not lid_file.is_file():
            raise TinyASRError(f"TinyLID model not found at {lid_file}")
    else:
        default_lid = aux_dir / "tinylid.bin"
        if default_lid.is_file():
            lid_file = default_lid

    para_file: Path | None = None
    if para_path:
        para_file = Path(para_path).expanduser()
        if not para_file.is_file():
            raise TinyASRError(f"TinyPAR model not found at {para_file}")

    return asr_file, vad_file, lid_file, para_file


def resolve_lid_paths(
    model_dir: str | os.PathLike[str] | None = None,
    lid_path: str | os.PathLike[str] | None = None,
    vad_path: str | os.PathLike[str] | None = None,
) -> tuple[Path, Path | None]:
    """Resolve standalone TinyLID (tinylid.bin) and optional Silero VAD paths."""
    resolved_dir: Path | None = None
    explicit_dir = find_model_dir(model_dir) if model_dir else None

    if lid_path:
        lid_file = Path(lid_path).expanduser()
        if not lid_file.is_file():
            raise TinyASRError(f"TinyLID model not found at {lid_file}")
        resolved_dir = explicit_dir or lid_file.parent
    else:
        resolved_dir = explicit_dir or find_model_dir(None)
        lid_file = resolved_dir / "tinylid.bin"
        if not lid_file.is_file():
            raise TinyASRError(f"TinyLID model not found at {lid_file}")

    vad_file: Path | None = None
    if vad_path:
        vad_file = Path(vad_path).expanduser()
        if not vad_file.is_file():
            raise TinyASRError(f"Silero VAD model not found at {vad_file}")
    else:
        candidate = resolved_dir / "silero_vad.onnx"
        if candidate.is_file():
            vad_file = candidate

    return lid_file, vad_file


def _load_and_verify_library(lib_path: Path) -> tuple[ctypes.CDLL, int]:
    """Load libtinyasr and verify ABI version == EXPECTED_ABI_VERSION before any other calls."""
    lib = ctypes.CDLL(str(lib_path))
    lib.tinyasr_version.argtypes = []
    lib.tinyasr_version.restype = ctypes.c_uint32
    abi_version = int(lib.tinyasr_version())
    if abi_version != EXPECTED_ABI_VERSION:
        raise TinyASRError(
            f"Unsupported libtinyasr ABI version {abi_version} "
            f"(expected {EXPECTED_ABI_VERSION})"
        )
    _configure_library(lib)
    return lib, abi_version


def _configure_library(lib: ctypes.CDLL) -> None:
    c_float_p = ctypes.POINTER(ctypes.c_float)

    if hasattr(lib, "tinyasr_last_error"):
        lib.tinyasr_last_error.argtypes = []
        lib.tinyasr_last_error.restype = ctypes.c_char_p

    lib.tinyasr_load_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_load_file.restype = ctypes.c_void_p

    lib.tinyasr_set_para_file.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_set_para_file.restype = ctypes.c_int

    lib.tinyasr_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_free.restype = None

    lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
    lib.tinyasr_lang_count.restype = ctypes.c_uint32

    lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinyasr_lang.restype = ctypes.c_char_p

    lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinyasr_set_threads.restype = None

    lib.tinyasr_file_new.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_file_new.restype = ctypes.c_void_p

    lib.tinyasr_file_set_context.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_float,
    ]
    lib.tinyasr_file_set_context.restype = None

    lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, c_float_p, ctypes.c_size_t]
    lib.tinyasr_file_push.restype = None

    lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_finish.restype = None

    lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_next.restype = ctypes.c_char_p

    lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_free.restype = None

    lib.tinylid_load.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.tinylid_load.restype = ctypes.c_void_p

    lib.tinylid_free.argtypes = [ctypes.c_void_p]
    lib.tinylid_free.restype = None

    lib.tinylid_num_languages.argtypes = [ctypes.c_void_p]
    lib.tinylid_num_languages.restype = ctypes.c_uint32

    lib.tinylid_language.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinylid_language.restype = ctypes.c_char_p

    lib.tinylid_set_vad.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.tinylid_set_vad.restype = ctypes.c_int32

    lib.tinylid_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinylid_set_threads.restype = None

    lib.tinylid_detect.argtypes = [
        ctypes.c_void_p,
        c_float_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        c_float_p,
    ]
    lib.tinylid_detect.restype = ctypes.c_int32


def _last_error_text(lib: ctypes.CDLL) -> str:
    fn = getattr(lib, "tinyasr_last_error", None)
    if fn is None:
        return ""
    try:
        raw = fn()
        return raw.decode("utf-8", errors="replace").strip() if raw else ""
    except Exception:
        return ""


def _build_lang_lookup(languages: Sequence[str]) -> dict[str, str]:
    """Map normalized exact dialect codes first, then base ISO codes."""
    lookup: dict[str, str] = {}
    for code in languages:
        norm = code.replace("_", "-").lower()
        lookup[norm] = code
    for code in languages:
        base = code.replace("_", "-").split("-")[0].lower()
        lookup.setdefault(base, code)
    return lookup


def _free_native_handles(
    lib: ctypes.CDLL,
    handles: list[int | None],
    lock: threading.Lock,
) -> None:
    with lock:
        lid_ptr = handles[1]
        if lid_ptr:
            handles[1] = None
            lib.tinylid_free(lid_ptr)

        models_ptr = handles[0]
        if models_ptr:
            handles[0] = None
            lib.tinyasr_free(models_ptr)


def join_words(words: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in words:
        token = str(item.get("text", ""))
        if not token:
            continue
        if item.get("join") or not parts or parts[-1].endswith("\n"):
            parts.append(token)
        else:
            parts.append(" " + token)
    return "".join(parts).strip()


class TinyLIDEngine:
    """Lightweight standalone TinyLID + Silero VAD engine (~30 MB RSS, no .tzf loaded)."""

    def __init__(
        self,
        model_dir: str | os.PathLike[str] | None = None,
        lid_path: str | os.PathLike[str] | None = None,
        vad_path: str | os.PathLike[str] | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        threads: int = 4,
    ) -> None:
        self.lib_path = find_library(lib_path)
        self.lid_path, self.vad_path = resolve_lid_paths(
            model_dir=model_dir,
            lid_path=lid_path,
            vad_path=vad_path,
        )
        self.threads = _clamp_threads(threads)
        self._lock = threading.Lock()
        self._lib, self.abi_version = _load_and_verify_library(self.lib_path)

        self._handles: list[int | None] = [None, None]
        self._finalizer = weakref.finalize(
            self, _free_native_handles, self._lib, self._handles, self._lock
        )

        try:
            lid_bytes = _read_model_bytes(self.lid_path)
            lid_ptr = self._lib.tinylid_load(lid_bytes, len(lid_bytes))
            if not lid_ptr:
                extra = _last_error_text(self._lib)
                suffix = f": {extra}" if extra else ""
                raise TinyASRError(f"tinylid_load failed for {self.lid_path}{suffix}")
            self._handles[1] = lid_ptr

            if self.vad_path is not None:
                vad_bytes = _read_model_bytes(self.vad_path)
                if self._lib.tinylid_set_vad(lid_ptr, vad_bytes, len(vad_bytes)) != 0:
                    raise TinyASRError(f"tinylid_set_vad failed for {self.vad_path}")

            self._lib.tinylid_set_threads(lid_ptr, self.threads)

            n_langs = int(self._lib.tinylid_num_languages(lid_ptr))
            langs: list[str] = []
            for i in range(n_langs):
                raw = self._lib.tinylid_language(lid_ptr, i)
                if raw:
                    langs.append(raw.decode("utf-8"))
            self.languages: tuple[str, ...] = tuple(langs)
            self._lang_lookup: dict[str, str] = _build_lang_lookup(self.languages)
        except Exception:
            self.close()
            raise

    @property
    def is_closed(self) -> bool:
        return self._handles[1] is None

    def close(self) -> None:
        _free_native_handles(self._lib, self._handles, self._lock)
        self._finalizer.detach()

    def __enter__(self) -> TinyLIDEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _normalize_candidates(self, valid_langs: Iterable[str]) -> list[str]:
        resolved: list[str] = []
        for raw in valid_langs:
            if not raw or not raw.strip():
                continue
            norm = raw.strip().replace("_", "-").lower()
            if norm in self._lang_lookup:
                resolved.append(self._lang_lookup[norm])
            else:
                base = norm.split("-")[0]
                if base in self._lang_lookup:
                    resolved.append(self._lang_lookup[base])
                else:
                    resolved.append(base)
        return list(dict.fromkeys(c.replace("\x00", "") for c in resolved if c.replace("\x00", "")))

    def detect_language(
        self,
        pcm_f32_16k: np.ndarray,
        valid_langs: Iterable[str] | None = None,
    ) -> tuple[str | None, float]:
        pcm = np.ascontiguousarray(pcm_f32_16k, dtype=np.float32).reshape(-1)
        with self._lock:
            lid_ptr = self._handles[1]
            if not lid_ptr:
                raise TinyASRError("TinyLIDEngine is closed")
            if pcm.size == 0:
                return None, 0.0

            cand_bytes: bytes | None = None
            if valid_langs is not None:
                unique = self._normalize_candidates(valid_langs)
                if unique:
                    cand_bytes = ",".join(unique).encode("utf-8")

            lang_buf = ctypes.create_string_buffer(_LANG_BUF_SIZE)
            prob = ctypes.c_float(0.0)
            rc = int(
                self._lib.tinylid_detect(
                    lid_ptr,
                    pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    pcm.size,
                    cand_bytes,
                    lang_buf,
                    len(lang_buf),
                    ctypes.byref(prob),
                )
            )
            if rc == 1:
                return lang_buf.value.decode("utf-8"), float(prob.value)
            if rc == 0:
                return None, 0.0
            extra = _last_error_text(self._lib)
            suffix = f": {extra}" if extra else ""
            raise TinyASRError(f"tinylid_detect failed with code {rc}{suffix}")


class TinyASREngine:
    """Thread-safe native TinyASR engine."""

    def __init__(
        self,
        model: str | os.PathLike[str] | None = None,
        model_dir: str | os.PathLike[str] | None = None,
        vad_path: str | os.PathLike[str] | None = None,
        lid_path: str | os.PathLike[str] | None = None,
        para_path: str | os.PathLike[str] | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        threads: int = 4,
        beam_size: int = 4,
    ) -> None:
        self.lib_path = find_library(lib_path)
        self.asr_path, self.vad_path, self.lid_path, self.para_path = resolve_model_paths(
            model=model,
            model_dir=model_dir,
            vad_path=vad_path,
            lid_path=lid_path,
            para_path=para_path,
        )
        self.model_name = self.asr_path.stem
        self.threads = _clamp_threads(threads)
        self.beam_size = max(0, int(beam_size))
        self._lock = threading.Lock()
        self._lib, self.abi_version = _load_and_verify_library(self.lib_path)

        self._handles: list[int | None] = [None, None]
        self._finalizer = weakref.finalize(
            self, _free_native_handles, self._lib, self._handles, self._lock
        )

        err_buf = ctypes.create_string_buffer(_ERR_BUF_SIZE)
        models_ptr = self._lib.tinyasr_load_file(
            os.fsencode(self.asr_path),
            os.fsencode(self.vad_path),
            err_buf,
            len(err_buf),
        )
        if not models_ptr:
            reason = (
                err_buf.value.decode("utf-8", errors="replace")
                or _last_error_text(self._lib)
                or "unknown error"
            )
            raise TinyASRError(f"tinyasr_load_file failed: {reason}")
        self._handles[0] = models_ptr

        try:
            if self.para_path is not None:
                ok = self._lib.tinyasr_set_para_file(
                    models_ptr, os.fsencode(self.para_path), err_buf, len(err_buf)
                )
                if ok != 1:
                    reason = (
                        err_buf.value.decode("utf-8", errors="replace")
                        or _last_error_text(self._lib)
                        or "unknown error"
                    )
                    raise TinyASRError(f"tinyasr_set_para_file failed: {reason}")

            self._lib.tinyasr_set_threads(models_ptr, self.threads)

            lang_count = int(self._lib.tinyasr_lang_count(models_ptr))
            langs: list[str] = []
            for i in range(lang_count):
                raw = self._lib.tinyasr_lang(models_ptr, i)
                if raw:
                    langs.append(raw.decode("utf-8"))
            if not langs:
                raise TinyASRError(f"Model {self.asr_path} reports no supported languages")
            self.languages: tuple[str, ...] = tuple(langs)
            self._lang_lookup: dict[str, str] = _build_lang_lookup(self.languages)

            if self.lid_path is not None:
                lid_bytes = _read_model_bytes(self.lid_path)
                lid_ptr = self._lib.tinylid_load(lid_bytes, len(lid_bytes))
                if not lid_ptr:
                    raise TinyASRError(f"tinylid_load failed for {self.lid_path}")
                self._handles[1] = lid_ptr
                vad_bytes = _read_model_bytes(self.vad_path)
                if self._lib.tinylid_set_vad(lid_ptr, vad_bytes, len(vad_bytes)) != 0:
                    raise TinyASRError(f"tinylid_set_vad failed for {self.vad_path}")
                self._lib.tinylid_set_threads(lid_ptr, self.threads)
        except Exception:
            self.close()
            raise

    @property
    def has_lid(self) -> bool:
        return self._handles[1] is not None

    @property
    def is_closed(self) -> bool:
        return self._handles[0] is None

    def close(self) -> None:
        _free_native_handles(self._lib, self._handles, self._lock)
        self._finalizer.detach()

    def __enter__(self) -> TinyASREngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def resolve_language(self, language: str | None) -> str:
        if not language or language.strip().lower() == AUTO_LANGUAGE:
            return self.languages[0]
        cleaned = language.strip().replace("_", "-").lower()
        if cleaned in self._lang_lookup:
            return self._lang_lookup[cleaned]
        base = cleaned.split("-")[0]
        if base in self._lang_lookup:
            return self._lang_lookup[base]
        raise TinyASRError(
            f"Unsupported language '{language}' for model '{self.model_name}' "
            f"(supported: {', '.join(self.languages)})"
        )

    def detect_language(
        self,
        pcm_f32_16k: np.ndarray,
        valid_langs: Iterable[str] | None = None,
    ) -> tuple[str | None, float]:
        pcm = np.ascontiguousarray(pcm_f32_16k, dtype=np.float32).reshape(-1)

        with self._lock:
            if self._handles[0] is None:
                raise TinyASRError("TinyASREngine is closed")
            if pcm.size == 0:
                return None, 0.0

            lid_ptr = self._handles[1]
            if not lid_ptr:
                return self.languages[0], 0.0

            candidates: list[str] = []
            if valid_langs is not None:
                for lang in valid_langs:
                    try:
                        candidates.append(self.resolve_language(lang))
                    except TinyASRError:
                        continue
            if not candidates:
                candidates = list(self.languages)

            cand_bytes = ",".join(dict.fromkeys(candidates)).replace("\x00", "").encode("utf-8")
            lang_buf = ctypes.create_string_buffer(_LANG_BUF_SIZE)
            prob = ctypes.c_float(0.0)
            rc = int(
                self._lib.tinylid_detect(
                    lid_ptr,
                    pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    pcm.size,
                    cand_bytes,
                    lang_buf,
                    len(lang_buf),
                    ctypes.byref(prob),
                )
            )
            if rc == 1:
                return lang_buf.value.decode("utf-8"), float(prob.value)
            if rc == 0:
                return None, 0.0
            extra = _last_error_text(self._lib)
            suffix = f": {extra}" if extra else ""
            raise TinyASRError(f"tinylid_detect failed with code {rc}{suffix}")

    def transcribe(
        self,
        pcm_f32_16k: np.ndarray,
        language: str | None = None,
        *,
        beam_size: int | None = None,
        initial_prompt: str | None = None,
    ) -> TinyASRResult:
        t0 = time.perf_counter()
        pcm = np.ascontiguousarray(pcm_f32_16k, dtype=np.float32).reshape(-1)
        duration_s = float(pcm.size) / float(TARGET_SAMPLE_RATE)

        requested = language.strip() if language else None
        auto_detect = (requested is None) or (requested.lower() == AUTO_LANGUAGE)
        beam = self.beam_size if beam_size is None else max(0, int(beam_size))
        prompt = _sanitize_c_str(initial_prompt)

        with self._lock:
            models_ptr = self._handles[0]
            if not models_ptr:
                raise TinyASRError("TinyASREngine is closed")
            if pcm.size == 0:
                return TinyASRResult(
                    text="",
                    language=self.languages[0],
                    language_probability=0.0,
                    words=[],
                    duration_s=0.0,
                    elapsed_s=time.perf_counter() - t0,
                )

            lang_prob: float | None = None
            if auto_detect:
                lid_ptr = self._handles[1]
                if lid_ptr:
                    cand_bytes = ",".join(self.languages).encode("utf-8")
                    lang_buf = ctypes.create_string_buffer(_LANG_BUF_SIZE)
                    prob_c = ctypes.c_float(0.0)
                    rc = int(
                        self._lib.tinylid_detect(
                            lid_ptr,
                            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            pcm.size,
                            cand_bytes,
                            lang_buf,
                            len(lang_buf),
                            ctypes.byref(prob_c),
                        )
                    )
                    if rc == 0:
                        return TinyASRResult(
                            text="",
                            language=self.languages[0],
                            language_probability=0.0,
                            words=[],
                            duration_s=duration_s,
                            elapsed_s=time.perf_counter() - t0,
                        )
                    if rc < 0:
                        extra = _last_error_text(self._lib)
                        suffix = f": {extra}" if extra else ""
                        raise TinyASRError(f"tinylid_detect failed with code {rc}{suffix}")
                    resolved_lang = lang_buf.value.decode("utf-8")
                    lang_prob = float(prob_c.value)
                else:
                    resolved_lang = self.languages[0]
                    lang_prob = 0.0
            else:
                resolved_lang = self.resolve_language(requested)

            err_buf = ctypes.create_string_buffer(_ERR_BUF_SIZE)
            file_handle = self._lib.tinyasr_file_new(
                models_ptr,
                resolved_lang.encode("utf-8"),
                beam,
                err_buf,
                len(err_buf),
            )
            if not file_handle:
                reason = (
                    err_buf.value.decode("utf-8", errors="replace")
                    or _last_error_text(self._lib)
                    or "unknown error"
                )
                raise TinyASRError(f"tinyasr_file_new failed: {reason}")

            words: list[dict[str, Any]] = []
            try:
                if prompt:
                    self._lib.tinyasr_file_set_context(
                        file_handle,
                        None,
                        prompt.encode("utf-8"),
                        None,
                        ctypes.c_float(0.0),
                    )
                offset = 0
                while offset < pcm.size:
                    end = min(offset + _DEFAULT_PUSH_SAMPLES, pcm.size)
                    chunk = np.ascontiguousarray(pcm[offset:end], dtype=np.float32)
                    self._lib.tinyasr_file_push(
                        file_handle,
                        chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        chunk.size,
                    )
                    self._drain_words(file_handle, words)
                    offset = end
                self._lib.tinyasr_file_finish(file_handle)
                self._drain_words(file_handle, words)
            finally:
                self._lib.tinyasr_file_free(file_handle)

        return TinyASRResult(
            text=join_words(words),
            language=resolved_lang,
            language_probability=lang_prob,
            words=words,
            duration_s=duration_s,
            elapsed_s=time.perf_counter() - t0,
        )

    def transcribe_pcm(
        self,
        pcm: bytes,
        rate: int = TARGET_SAMPLE_RATE,
        width: int = 2,
        channels: int = 1,
        language: str | None = None,
        **kwargs: Any,
    ) -> TinyASRResult:
        samples = pcm_to_float32_16k(pcm, rate=rate, width=width, channels=channels)
        return self.transcribe(samples, language=language, **kwargs)

    def _drain_words(self, file_handle: int, out_words: list[dict[str, Any]]) -> None:
        while True:
            raw = self._lib.tinyasr_file_next(file_handle)
            if not raw:
                err = _last_error_text(self._lib)
                if err:
                    raise TinyASRError(f"tinyasr_file_next failed: {err}")
                break
            piece = json.loads(raw.decode("utf-8"))
            if isinstance(piece, list):
                out_words.extend(piece)
