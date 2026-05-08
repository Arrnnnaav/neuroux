"""
Lazy singleton model registry.
Holds one ModelBackend instance for the lifetime of the process.
"""
from __future__ import annotations
import hashlib
from enum import Enum
import threading

import numpy as np

from app.pipeline.model.base import CORTICAL_VERTICES, ModelBackend
from app.core.logging import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_registry: "_Registry | None" = None


class ModelState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    STUB = "stub"
    FAILED = "failed"


class _StartupStubBackend(ModelBackend):
    """Tiny deterministic backend used while the real model loads."""

    def load(self, weights_path: str) -> None:
        return None

    def predict_video(self, file_path: str) -> np.ndarray:
        return self._predict(file_path, "video")

    def predict_audio(self, file_path: str) -> np.ndarray:
        return self._predict(file_path, "audio")

    def predict_text(self, file_path: str) -> np.ndarray:
        return self._predict(file_path, "text")

    @property
    def is_stub(self) -> bool:
        return True

    @staticmethod
    def _predict(file_path: str, media_type: str) -> np.ndarray:
        h = hashlib.sha256()
        h.update(media_type.encode("utf-8"))
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        except OSError:
            h.update(file_path.encode("utf-8", errors="replace"))

        seed = int.from_bytes(h.digest()[:8], "big") & ((1 << 63) - 1)
        rng = np.random.default_rng(seed)
        x = np.linspace(0.0, 8.0 * np.pi, CORTICAL_VERTICES, dtype=np.float32)
        field = (
            np.sin(x * float(rng.uniform(0.7, 1.4)) + float(rng.uniform(0, np.pi)))
            + 0.5 * np.sin(x * float(rng.uniform(1.5, 3.0)) + float(rng.uniform(0, np.pi)))
            + rng.standard_normal(CORTICAL_VERTICES).astype(np.float32) * 0.35
        )
        field = (field - field.mean()) / (field.std() + 1e-9)
        return field.astype(np.float32)


class _Registry:
    def __init__(self) -> None:
        self._model: ModelBackend | None = None
        self._name: str = "none"
        self._state = ModelState.UNLOADED
        self._error: str | None = None
        self._load_thread: threading.Thread | None = None
        self._state_lock = threading.Lock()

    def load(self, backend: str, weights_path: str) -> None:
        from app.pipeline.model.tribe_v2 import TribeV2Backend

        backend_map = {
            "tribe_v2": TribeV2Backend,
        }
        with self._state_lock:
            self._name = backend
            self._state = ModelState.LOADING
            self._error = None

        cls = backend_map.get(backend)
        if cls is None:
            message = f"Unknown model backend: {backend!r}. Available: {list(backend_map)}"
            with self._state_lock:
                self._state = ModelState.FAILED
                self._error = message
            raise ValueError(message)

        logger.info("Loading model backend=%s weights=%s", backend, weights_path)

        try:
            instance = cls()
            instance.load(weights_path)
        except Exception as exc:
            with self._state_lock:
                self._model = None
                self._state = ModelState.FAILED
                self._error = str(exc)
            raise

        with self._state_lock:
            self._model = instance
            self._state = ModelState.STUB if instance.is_stub else ModelState.LOADED
            self._error = None

        logger.info("Model ready backend=%s state=%s", backend, self._state.value)

    def start_loading(self, backend: str, weights_path: str) -> bool:
        with self._state_lock:
            if self._state == ModelState.LOADING:
                return False
            if self._state == ModelState.LOADED and self._name == backend:
                return False

            self._model = self._make_startup_fallback(backend)
            self._name = backend
            self._state = ModelState.LOADING
            self._error = None

            self._load_thread = threading.Thread(
                target=self._load_in_background,
                args=(backend, weights_path),
                name="model-loader",
                daemon=True,
            )
            self._load_thread.start()
            return True

    def _load_in_background(self, backend: str, weights_path: str) -> None:
        try:
            self.load(backend, weights_path)
        except Exception:
            logger.error("Background model load failed", exc_info=True)

    def _make_startup_fallback(self, backend: str) -> ModelBackend:
        """Deterministic stub served while the real backend loads in the background.

        Replaced under `_state_lock` once `load()` finishes (see line 111).
        """
        return _StartupStubBackend()

    def get(self) -> ModelBackend:
        with self._state_lock:
            model = self._model
            state = self._state
            error = self._error

        if model is not None:
            return model
        if state == ModelState.LOADING:
            raise RuntimeError("Model is still loading. Try again shortly.")
        if state == ModelState.FAILED:
            raise RuntimeError(f"Model failed to load: {error or 'unknown error'}")
        raise RuntimeError("Model is not loaded.")

    def is_loaded(self) -> bool:
        with self._state_lock:
            return self._model is not None

    def is_ready(self) -> bool:
        with self._state_lock:
            return self._state == ModelState.LOADED

    def is_stub(self) -> bool:
        with self._state_lock:
            return bool(self._model and self._model.is_stub)

    def runtime_status(self) -> dict[str, object]:
        with self._state_lock:
            model = self._model
            state = self._state.value

        status: dict[str, object] = {
            "state": state,
            "runtime_mode": state,
            "runtime_device": None,
            "safe_mode": None,
            "gpu_available": None,
            "gpu_name": None,
            "gpu_vram_gb": None,
        }

        if model is None:
            return status

        status["runtime_device"] = getattr(model, "runtime_device", None)
        status["safe_mode"] = getattr(model, "safe_mode", None)
        status["gpu_available"] = getattr(model, "gpu_available", None)
        status["gpu_name"] = getattr(model, "gpu_name", None)
        status["gpu_vram_gb"] = getattr(model, "gpu_vram_gb", None)

        if state == ModelState.LOADED.value:
            status["runtime_mode"] = "cpu_safe" if status["safe_mode"] else "gpu"
        elif state == ModelState.STUB.value:
            status["runtime_mode"] = "stub"
        elif state == ModelState.LOADING.value:
            status["runtime_mode"] = "loading"
        elif state == ModelState.FAILED.value:
            status["runtime_mode"] = "failed"
        else:
            status["runtime_mode"] = state

        return status

    def backend_name(self) -> str:
        with self._state_lock:
            return self._name

    def state(self) -> str:
        with self._state_lock:
            return self._state.value

    def error(self) -> str | None:
        with self._state_lock:
            return self._error

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        thread = self._load_thread
        if thread is not None:
            thread.join(timeout)
        return self.state() in {
            ModelState.LOADED.value,
            ModelState.STUB.value,
            ModelState.FAILED.value,
        }

    def reset(self) -> None:
        with self._state_lock:
            self._model = None
            self._name = "none"
            self._state = ModelState.UNLOADED
            self._error = None
            self._load_thread = None


def get_registry() -> _Registry:
    global _registry
    if _registry is None:
        with _lock:
            if _registry is None:
                _registry = _Registry()
    return _registry
