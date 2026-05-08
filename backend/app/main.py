from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.api.v1.router import api_router

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────────
    setup_logging()
    logger.info("Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)

    # ── DB init ───────────────────────────────────────────────────────────────
    from app.db.session import init_db
    await init_db()

    from app.pipeline.model.registry import get_registry
    registry = get_registry()
    started = registry.start_loading(settings.MODEL_BACKEND, settings.MODEL_WEIGHTS_PATH)
    if started:
        logger.info("Model loading started in background backend=%s", settings.MODEL_BACKEND)
    else:
        logger.info("Model loading skipped backend=%s state=%s", registry.backend_name(), registry.state())

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("Shutting down %s", settings.APP_NAME)


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    return app


app = create_app()
