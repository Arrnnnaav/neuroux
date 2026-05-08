import pytest
from httpx import AsyncClient, ASGITransport

from app.core.config import settings
from app.api.v1 import analyze_batch as batch_api
from app.pipeline.model.registry import get_registry
from app.main import app


@pytest.mark.asyncio
async def test_health():
    registry = get_registry()
    registry.load(settings.MODEL_BACKEND, settings.MODEL_WEIGHTS_PATH)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            r = await ac.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_state"] in {"loading", "stub", "loaded"}


@pytest.mark.asyncio
async def test_analyze_text():
    registry = get_registry()
    registry.load(settings.MODEL_BACKEND, settings.MODEL_WEIGHTS_PATH)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            r = await ac.post(
                "/api/v1/analyze",
                data={"media_type": "text"},
                files={"file": ("s.txt", b"hello brain", "text/plain")},
            )
            assert r.status_code == 200
            body = r.json()
            assert len(body["brain_regions"]) == 12
            assert "metrics" in body

            timeline = await ac.get(f"/api/v1/analyze/{body['id']}/timeline")
            assert timeline.status_code == 200
            assert isinstance(timeline.json(), list)


@pytest.mark.asyncio
async def test_batch_reports_file_errors(monkeypatch):
    monkeypatch.setattr(batch_api, "_MAX_BYTES", 1)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post(
            "/api/v1/analyze/batch",
            data={"media_type": "text"},
            files=[("files", ("too-large.txt", b"too large", "text/plain"))],
        )

    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "failed"
    assert body["analysis_ids"] == []
    assert body["errors"][0]["filename"] == "too-large.txt"
