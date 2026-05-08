"""
POST /api/v1/analyze/batch

Accept multiple files in one request, analyse each independently (async),
return a BatchJob with the resulting analysis_ids.
"""
from __future__ import annotations
import asyncio
import uuid
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.services.analysis import run_analysis
from app.schemas.response import BatchError, BatchJob

router = APIRouter(tags=["analysis"])

_MAX_BYTES = settings.MAX_UPLOAD_MB * 1024 * 1024
_MAX_BATCH = 10


@router.post("/analyze/batch", response_model=BatchJob)
async def analyze_batch(
    files: List[UploadFile] = File(...),
    media_type: str = Form(..., description="Same media_type for all files"),
):
    if media_type not in ("video", "audio", "text"):
        raise HTTPException(status_code=422, detail="media_type must be 'video', 'audio', or 'text'")

    if len(files) > _MAX_BATCH:
        raise HTTPException(status_code=422, detail=f"Max {_MAX_BATCH} files per batch request")

    job_id = str(uuid.uuid4())
    analysis_ids: List[str] = []
    errors: List[BatchError] = []

    # Read all bytes up-front sequentially (UploadFile objects are not
    # safe to read concurrently), then process each with its own session.
    payloads: List[tuple[str, bytes]] = []
    for f in files:
        data = await f.read()
        filename = f.filename or "unnamed"
        if len(data) > _MAX_BYTES:
            errors.append(
                BatchError(
                    filename=filename,
                    detail=f"File too large. Max allowed: {settings.MAX_UPLOAD_MB} MB",
                )
            )
            continue
        payloads.append((filename, data))

    async def _process_one(filename: str, data: bytes) -> tuple[str, str | None, str | None]:
        async with AsyncSessionLocal() as session:
            result = await run_analysis(media_type, data, session, input_filename=filename)
            return filename, result.id, None

    tasks = [_process_one(filename, data) for filename, data in payloads]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for payload, result in zip(payloads, results):
        filename, _ = payload
        if isinstance(result, Exception):
            errors.append(BatchError(filename=filename, detail=str(result)))
        else:
            _, analysis_id, detail = result
            if analysis_id:
                analysis_ids.append(analysis_id)
            if detail:
                errors.append(BatchError(filename=filename, detail=detail))

    if errors and analysis_ids:
        status = "partial"
    elif errors:
        status = "failed"
    else:
        status = "done"

    return BatchJob(
        job_id=job_id,
        status=status,
        analysis_ids=analysis_ids,
        errors=errors,
    )
