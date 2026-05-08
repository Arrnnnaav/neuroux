from fastapi import APIRouter
from app.api.v1 import (
    health,
    models_info,
    analyze,
    analyze_stream,
    analyze_batch,
    compare,
    history,
    feedback,
)

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(health.router)
api_router.include_router(models_info.router)
api_router.include_router(analyze.router)
api_router.include_router(analyze_stream.router)
api_router.include_router(analyze_batch.router)
api_router.include_router(compare.router)
api_router.include_router(history.router)
api_router.include_router(feedback.router)
