from __future__ import annotations
from typing import List

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.services.history import list_analyses
from app.schemas.response import AnalysisResult

router = APIRouter(tags=["history"])


@router.get("/history", response_model=List[AnalysisResult])
async def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    return await list_analyses(session, limit=limit, offset=offset)
