"""
POST /api/v1/analyze      — primary analysis endpoint
GET  /api/v1/analyze/{id} — fetch a single result
"""
from __future__ import annotations
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.session import get_session
from app.services.analysis import run_analysis
from app.services.history import get_analysis
from app.schemas.response import AnalysisResult, TimelinePoint

router = APIRouter(tags=["analysis"])

_MAX_BYTES = settings.MAX_UPLOAD_MB * 1024 * 1024


@router.post("/analyze", response_model=AnalysisResult)
async def analyze(
    file: UploadFile = File(...),
    media_type: str = Form(..., description="'video' | 'audio' | 'text'"),
    session: AsyncSession = Depends(get_session),
):
    if media_type not in ("video", "audio", "text"):
        raise HTTPException(status_code=422, detail="media_type must be 'video', 'audio', or 'text'")

    data = await file.read()
    if len(data) > _MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max allowed: {settings.MAX_UPLOAD_MB} MB",
        )

    try:
        result = await run_analysis(media_type, data, session, input_filename=file.filename)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        import traceback, logging
        logging.getLogger(__name__).error("Pipeline error:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}")

    return result


@router.get("/analyze/{analysis_id}", response_model=AnalysisResult)
async def get_analysis_by_id(
    analysis_id: str,
    session: AsyncSession = Depends(get_session),
):
    result = await get_analysis(analysis_id, session)
    if result is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return result


@router.get("/analyze/{analysis_id}/timeline", response_model=List[TimelinePoint])
async def get_analysis_timeline(
    analysis_id: str,
    session: AsyncSession = Depends(get_session),
):
    result = await get_analysis(analysis_id, session)
    if result is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return result.timeline or []
