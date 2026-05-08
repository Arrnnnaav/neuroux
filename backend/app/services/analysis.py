"""
Analysis service.

Orchestrates pipeline execution and DB persistence.
"""
from __future__ import annotations
import json
import asyncio
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.pipeline.orchestrator import get_pipeline
from app.db.models import Analysis
from app.schemas.response import AnalysisResult


async def run_analysis(
    media_type: str,
    data: bytes,
    session: AsyncSession,
    progress_queue: Optional[asyncio.Queue] = None,
    analysis_id: Optional[str] = None,
    input_filename: Optional[str] = None,
) -> AnalysisResult:
    pipeline = get_pipeline()
    result = await pipeline.run(
        media_type,
        data,
        analysis_id=analysis_id,
        progress_queue=progress_queue,
        input_filename=input_filename,
    )
    await _persist(result, session)
    if progress_queue:
        await progress_queue.put({"stage": "done", "id": result.id})
    return result


async def _persist(result: AnalysisResult, session: AsyncSession) -> None:
    record = Analysis(
        id=result.id,
        media_type=result.media_type.value,
        brain_regions=json.dumps([r.model_dump() for r in result.brain_regions]),
        metrics=json.dumps(result.metrics.model_dump()),
        suggestions="[]",
        timeline=json.dumps([t.model_dump() for t in result.timeline]) if result.timeline else None,
        processing_time_ms=result.processing_time_ms,
        created_at=result.created_at,
    )
    session.add(record)
    await session.commit()
