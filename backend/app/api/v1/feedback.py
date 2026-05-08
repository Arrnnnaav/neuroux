from __future__ import annotations
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.db.models import Feedback
from app.schemas.request import FeedbackRequest
from app.schemas.response import FeedbackResponse

router = APIRouter(tags=["feedback"])


@router.post("/feedback/{analysis_id}", response_model=FeedbackResponse)
async def submit_feedback(
    analysis_id: str,
    body: FeedbackRequest,
    session: AsyncSession = Depends(get_session),
):
    record = Feedback(
        id=str(uuid.uuid4()),
        analysis_id=analysis_id,
        rating=body.rating,
        note=body.note,
        created_at=datetime.now(timezone.utc),
    )
    session.add(record)
    await session.commit()

    return FeedbackResponse(
        id=record.id,
        analysis_id=analysis_id,
        rating=body.rating,
    )
