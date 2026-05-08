from fastapi import APIRouter
from pydantic import BaseModel
from app.pipeline.model.registry import ModelState, get_registry

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_backend: str
    model_state: str
    runtime_mode: str
    runtime_device: str | None = None
    gpu_available: bool | None = None
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    safe_mode: bool | None = None
    model_error: str | None = None
    is_stub: bool
    version: str


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health():
    registry = get_registry()
    state = registry.state()
    runtime = registry.runtime_status()
    return HealthResponse(
        status="ok",
        model_loaded=state == ModelState.LOADED.value,
        model_backend=registry.backend_name(),
        model_state=state,
        runtime_mode=str(runtime["runtime_mode"]),
        runtime_device=runtime["runtime_device"],
        gpu_available=runtime["gpu_available"],
        gpu_name=runtime["gpu_name"],
        gpu_vram_gb=runtime["gpu_vram_gb"],
        safe_mode=runtime["safe_mode"],
        model_error=registry.error(),
        is_stub=registry.is_stub(),
        version="0.1.0",
    )
