"""
GET /api/v1/analyze/{id}/stream

Server-Sent Events stream that reports pipeline progress stages in real time.
The frontend subscribes to this endpoint immediately after submitting a file
so it can display a live progress indicator.

Flow:
  1. Client POSTs to /analyze (fire-and-forget or with short timeout)
  2. Client subscribes to /analyze/{id}/stream
  3. As the pipeline runs, it pushes stage names onto a shared asyncio.Queue
  4. This endpoint forwards queue events as SSE data lines
  5. On 'done', stream closes

Stages emitted: preprocessing → embedding → mapping → scoring → done
"""
from __future__ import annotations
import asyncio
import json
from typing import AsyncGenerator

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from sse_starlette.sse import EventSourceResponse

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.services.analysis import run_analysis

router = APIRouter(tags=["analysis"])

# In-memory registry of active progress queues keyed by analysis_id.
# For multi-process deployments, replace with Redis pub/sub.
_progress_queues: dict[str, asyncio.Queue] = {}

_MAX_BYTES = settings.MAX_UPLOAD_MB * 1024 * 1024
_SSE_CLEANUP_GRACE_S = 30


@router.post("/analyze/stream", summary="Upload + stream progress via SSE")
async def analyze_with_stream(
    file: UploadFile = File(...),
    media_type: str = Form(...),
):
    """
    Starts analysis and returns an analysis_id.
    The client should then subscribe to GET /analyze/{id}/stream for progress.
    """
    import uuid
    if media_type not in ("video", "audio", "text"):
        raise HTTPException(status_code=422, detail="media_type must be 'video', 'audio', or 'text'")

    data = await file.read()
    if len(data) > _MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_MB} MB limit")

    analysis_id = str(uuid.uuid4())
    queue: asyncio.Queue = asyncio.Queue()
    _progress_queues[analysis_id] = queue

    # Run pipeline in background so client can start subscribing immediately.
    # A new session is created inside the task — the request session closes when this handler returns.
    asyncio.create_task(_run_background(analysis_id, media_type, data, queue, file.filename))

    return {"analysis_id": analysis_id, "stream_url": f"/api/v1/analyze/{analysis_id}/events"}


@router.get("/analyze/{analysis_id}/events", summary="SSE progress stream")
async def stream_progress(analysis_id: str):
    """Subscribe to pipeline progress events for a given analysis_id."""

    async def event_generator() -> AsyncGenerator:
        queue = _progress_queues.get(analysis_id)
        if queue is None:
            yield {"data": json.dumps({"error": "No active analysis with this ID"})}
            return

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=1800)
            except asyncio.TimeoutError:
                yield {"data": json.dumps({"stage": "timeout"})}
                break

            yield {"data": json.dumps(event)}

            if event.get("stage") in ("done", "error"):
                _progress_queues.pop(analysis_id, None)
                break

    return EventSourceResponse(event_generator())


async def _run_background(
    analysis_id: str,
    media_type: str,
    data: bytes,
    queue: asyncio.Queue,
    input_filename: str | None = None,
):
    try:
        async with AsyncSessionLocal() as session:
            from app.services.analysis import run_analysis as _run
            await _run(
                media_type,
                data,
                session,
                progress_queue=queue,
                analysis_id=analysis_id,
                input_filename=input_filename,
            )
    except Exception as exc:
        await queue.put({"stage": "error", "detail": str(exc)})
    finally:
        # Ensure cleanup runs even if no SSE client ever subscribes.
        # Brief grace lets a slightly-late client drain terminal events first.
        async def _delayed_cleanup() -> None:
            await asyncio.sleep(_SSE_CLEANUP_GRACE_S)
            _progress_queues.pop(analysis_id, None)
        asyncio.create_task(_delayed_cleanup())
