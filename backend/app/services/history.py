from __future__ import annotations
import json
from datetime import datetime
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Analysis
from app.schemas.response import AnalysisResult, BrainRegion, UXMetrics, TimelinePoint, MediaType


def _row_to_result(row: Analysis) -> AnalysisResult:
    return AnalysisResult(
        id=row.id,
        media_type=MediaType(row.media_type),
        brain_regions=[BrainRegion(**r) for r in json.loads(row.brain_regions)],
        metrics=UXMetrics(**json.loads(row.metrics)),
        timeline=[TimelinePoint(**t) for t in json.loads(row.timeline)] if row.timeline else None,
        processing_time_ms=row.processing_time_ms,
        created_at=row.created_at,
    )


async def get_analysis(analysis_id: str, session: AsyncSession) -> Optional[AnalysisResult]:
    result = await session.get(Analysis, analysis_id)
    return _row_to_result(result) if result else None


async def list_analyses(session: AsyncSession, limit: int = 20, offset: int = 0) -> List[AnalysisResult]:
    stmt = select(Analysis).order_by(Analysis.created_at.desc()).offset(offset).limit(limit)
    rows = (await session.execute(stmt)).scalars().all()
    return [_row_to_result(r) for r in rows]
