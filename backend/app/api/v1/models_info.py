from fastapi import APIRouter
from pydantic import BaseModel
from typing import List
from app.pipeline.model.registry import ModelState, get_registry

router = APIRouter()


class ModelInfo(BaseModel):
    name: str
    version: str
    modalities: List[str]
    loaded: bool
    state: str


@router.get("/models", response_model=List[ModelInfo], tags=["system"])
async def list_models():
    registry = get_registry()
    state = registry.state()
    return [
        ModelInfo(
            name=registry.backend_name(),
            version="2.0",
            modalities=["video", "audio", "text"],
            loaded=state == ModelState.LOADED.value,
            state=state,
        )
    ]
