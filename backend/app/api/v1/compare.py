"""
POST /api/v1/compare

Upload two media files and get a side-by-side AnalysisResult + delta metrics.
"""
from __future__ import annotations
import asyncio

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.services.analysis import run_analysis
from app.schemas.response import AnalysisResult, CompareResult, UXMetrics

router = APIRouter(tags=["analysis"])

_MAX_BYTES = settings.MAX_UPLOAD_MB * 1024 * 1024


async def _analyse_with_session(media_type: str, data: bytes, filename: str | None) -> AnalysisResult:
    """Each branch owns its own AsyncSession — sessions are not safe to share
    across concurrent tasks. Allows asyncio.gather over both branches."""
    async with AsyncSessionLocal() as session:
        return await run_analysis(media_type, data, session, input_filename=filename)


@router.post("/compare", response_model=CompareResult)
async def compare(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
    media_type: str = Form(...),
):
    if media_type not in ("video", "audio", "text"):
        raise HTTPException(status_code=422, detail="media_type must be 'video', 'audio', or 'text'")

    data_a = await file_a.read()
    data_b = await file_b.read()

    for data, name in [(data_a, "file_a"), (data_b, "file_b")]:
        if len(data) > _MAX_BYTES:
            raise HTTPException(status_code=413, detail=f"{name} exceeds size limit")

    result_a, result_b = await asyncio.gather(
        _analyse_with_session(media_type, data_a, file_a.filename),
        _analyse_with_session(media_type, data_b, file_b.filename),
    )

    delta = _compute_delta(result_a.metrics, result_b.metrics)
    return CompareResult(result_a=result_a, result_b=result_b, delta=delta)


def _compute_delta(a: UXMetrics, b: UXMetrics) -> UXMetrics:
    """Returns b - a for each metric."""
    return UXMetrics(
        attention_score=round(b.attention_score - a.attention_score, 1),
        engagement_score=round(b.engagement_score - a.engagement_score, 1),
        cognitive_load=round(b.cognitive_load - a.cognitive_load, 1),
        emotional_valence=round(b.emotional_valence - a.emotional_valence, 4),
        memorability_score=round(b.memorability_score - a.memorability_score, 1),
        addiction_score=round(b.addiction_score - a.addiction_score, 1),
        overall_neuro_score=round(b.overall_neuro_score - a.overall_neuro_score, 1),
    )
