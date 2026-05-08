from pathlib import Path
from typing import List, Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
_ENV_FILES = (PROJECT_ROOT / ".env", BACKEND_ROOT / ".env")


def _resolve_path(value: str, *, base: Path) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (base / path).resolve()
    return str(path)


def _resolve_sqlite_url(url: str, *, base: Path) -> str:
    prefix = "sqlite+aiosqlite:///"
    if not url.startswith(prefix):
        return url

    db_path = Path(url[len(prefix):]).expanduser()
    if db_path == Path(":memory:") or db_path.is_absolute():
        return url

    resolved = (base / db_path).resolve()
    return f"{prefix}{resolved.as_posix()}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=tuple(str(path) for path in _ENV_FILES),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    APP_NAME: str = "NeuroUX API"
    APP_VERSION: str = "0.1.0"
    LOG_LEVEL: str = "INFO"

    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Model
    MODEL_WEIGHTS_PATH: str = "../model_weights/tribe_v2"
    MODEL_BACKEND: str = "tribe_v2"

    # HuggingFace token — required for gated models (LLaMA 3.2-3B used by TRIBE v2)
    # Set in .env:  HUGGINGFACE_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
    HUGGINGFACE_TOKEN: Optional[str] = None

    # TRIBE v2 cache folder for upstream feature extractors
    # (V-JEPA2, Wav2Vec-BERT, LLaMA 3.2-3B are downloaded here on first run)
    TRIBE_CACHE_FOLDER: str = "../model_weights/tribe_v2_cache"
    FFMPEG_BIN_PATH: Optional[str] = "tools/ffmpeg-7.1.1-full_build-shared/bin"
    MODEL_LOAD_TIMEOUT_S: int = 1800
    REQUIRE_REAL_MODEL: bool = True

    # Upload limits
    MAX_UPLOAD_MB: int = 500

    # Database
    DB_URL: str = "sqlite+aiosqlite:///./neuroUx.db"

    # Video timeline sampling (for /timeline endpoint — model uses its own internal rate)
    VIDEO_FPS_SAMPLE: int = 1
    VIDEO_MAX_FRAMES: int = 300

    @model_validator(mode="after")
    def resolve_runtime_paths(self) -> "Settings":
        self.MODEL_WEIGHTS_PATH = _resolve_path(self.MODEL_WEIGHTS_PATH, base=BACKEND_ROOT)
        self.TRIBE_CACHE_FOLDER = _resolve_path(self.TRIBE_CACHE_FOLDER, base=BACKEND_ROOT)
        self.DB_URL = _resolve_sqlite_url(self.DB_URL, base=BACKEND_ROOT)

        if self.FFMPEG_BIN_PATH:
            self.FFMPEG_BIN_PATH = _resolve_path(self.FFMPEG_BIN_PATH, base=PROJECT_ROOT)

        return self


settings = Settings()
