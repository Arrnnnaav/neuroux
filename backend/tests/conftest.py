import pytest

from app.core.config import settings
from app.pipeline.model.registry import get_registry


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path):
    registry = get_registry()

    old_weights = settings.MODEL_WEIGHTS_PATH
    old_cache = settings.TRIBE_CACHE_FOLDER
    old_ffmpeg = settings.FFMPEG_BIN_PATH
    old_require_real = settings.REQUIRE_REAL_MODEL

    settings.MODEL_WEIGHTS_PATH = str(tmp_path / "missing-model")
    settings.TRIBE_CACHE_FOLDER = str(tmp_path / "cache")
    settings.FFMPEG_BIN_PATH = str(tmp_path / "missing-ffmpeg")
    settings.REQUIRE_REAL_MODEL = False
    registry.reset()

    yield

    registry.reset()
    settings.MODEL_WEIGHTS_PATH = old_weights
    settings.TRIBE_CACHE_FOLDER = old_cache
    settings.FFMPEG_BIN_PATH = old_ffmpeg
    settings.REQUIRE_REAL_MODEL = old_require_real
