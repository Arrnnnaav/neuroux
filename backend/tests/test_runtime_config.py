from pathlib import Path

import pytest

from app.core.config import BACKEND_ROOT, PROJECT_ROOT, Settings
from app.pipeline.model.registry import _Registry


def test_settings_support_backend_env_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    root_env = tmp_path / "root.env"
    backend_env = tmp_path / "backend.env"

    root_env.write_text(
        "\n".join(
            [
                "HUGGINGFACE_TOKEN=root-token",
                "DB_URL=sqlite+aiosqlite:///./root.db",
            ]
        ),
        encoding="utf-8",
    )
    backend_env.write_text(
        "\n".join(
            [
                "HUGGINGFACE_TOKEN=backend-token",
                "MODEL_WEIGHTS_PATH=../model_weights/tribe_v2",
            ]
        ),
        encoding="utf-8",
    )

    cfg = Settings(_env_file=(str(root_env), str(backend_env)))

    assert cfg.HUGGINGFACE_TOKEN == "backend-token"
    assert cfg.MODEL_WEIGHTS_PATH == str((BACKEND_ROOT / "../model_weights/tribe_v2").resolve())
    assert cfg.DB_URL == f"sqlite+aiosqlite:///{(BACKEND_ROOT / 'root.db').resolve().as_posix()}"
    assert cfg.FFMPEG_BIN_PATH == str((PROJECT_ROOT / "tools/ffmpeg-7.1.1-full_build-shared/bin").resolve())


def test_registry_background_load_reaches_stub(tmp_path):
    registry = _Registry()

    assert registry.start_loading("tribe_v2", str(tmp_path))
    assert registry.get().is_stub
    assert registry.is_loaded()
    assert registry.wait_until_ready(60.0)
    assert registry.state() == "stub"
    assert registry.is_loaded()
    assert registry.get().is_stub


def test_registry_reports_failed_unknown_backend(tmp_path):
    registry = _Registry()

    with pytest.raises(ValueError):
        registry.load("missing_backend", str(tmp_path))

    assert registry.state() == "failed"
    assert "Unknown model backend" in (registry.error() or "")
