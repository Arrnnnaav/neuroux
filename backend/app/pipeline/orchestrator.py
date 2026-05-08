"""
Brain Pipeline Orchestrator.

Runs a full NeuroUX analysis for a single media input:

  1. Write uploaded bytes to a temp file (TRIBE v2 requires file paths)
  2. Call TRIBE v2 → (20,484,) mean cortical activation map
  3. Map cortical map → 12 brain-region activations via Destrieux ROI averaging
  4. Score activations → UX metrics
  5. Build and return AnalysisResult

For video inputs, also produces a per-segment timeline by calling TRIBE v2
predict() on individual segments and mapping each segment's activation.

Progress is emitted via an asyncio.Queue so the SSE endpoint can stream
live stage updates to the frontend.
"""
from __future__ import annotations
import asyncio
import os
import shutil
import subprocess
from pathlib import Path
import tempfile
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from app.core.config import settings
from app.core.logging import get_logger
from app.pipeline.model.registry import get_registry
from app.pipeline.cognitive.regions import BRAIN_REGIONS
from app.pipeline.cognitive.mapper import map_cortical_to_activations
from app.pipeline.cognitive.scorer import compute_ux_scores
from app.schemas.response import (
    AnalysisResult, BrainRegion, UXMetrics, MediaType, TimelinePoint,
)

logger = get_logger(__name__)

# Map media_type → temp file suffix expected by TRIBE v2
_SUFFIX_MAP = {
    "video": ".mp4",
    "audio": ".wav",
    "text": ".txt",
}

_ALLOWED_SUFFIXES = {
    "video": {".mp4", ".mov", ".mkv", ".avi", ".webm"},
    "audio": {".wav", ".mp3", ".flac", ".ogg", ".m4a"},
    "text": {".txt", ".md", ".csv", ".json"},
}


def _resolve_ffmpeg() -> Optional[str]:
    """Locate the ffmpeg executable: bundled tools dir > PATH."""
    cfg = getattr(settings, "FFMPEG_BIN_PATH", None)
    if cfg:
        candidate = Path(cfg)
        if candidate.is_dir():
            for name in ("ffmpeg.exe", "ffmpeg"):
                if (candidate / name).exists():
                    return str(candidate / name)
        elif candidate.is_file():
            return str(candidate)
    return shutil.which("ffmpeg")


class AnalysisPipeline:
    def __init__(self) -> None:
        self._inference_lock = asyncio.Lock()

    async def run(
        self,
        media_type: str,
        data: bytes,
        analysis_id: Optional[str] = None,
        progress_queue: Optional[asyncio.Queue] = None,
        input_filename: Optional[str] = None,
    ) -> AnalysisResult:
        analysis_id = analysis_id or str(uuid.uuid4())
        t0 = time.monotonic()

        async def emit(stage: str) -> None:
            if progress_queue:
                await progress_queue.put({"stage": stage, "id": analysis_id})

        await emit("preprocessing")
        suffix = self._suffix_for(media_type, input_filename)

        if media_type == "text":
            data = self._normalize_text_bytes(data)
        elif media_type == "video":
            data = self._normalize_video_bytes(data, input_filename)
            suffix = ".mp4"

        # Write bytes to temp file — TRIBE v2 API requires file paths
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        try:
            if get_registry().state() == "loading":
                await emit("loading_model")

            await emit("embedding")
            logger.info("[%s] Running TRIBE v2 for media_type=%s", analysis_id, media_type)

            async with self._inference_lock:
                cortical_map, timeline_raw = await asyncio.to_thread(
                    self._run_tribe, media_type, tmp_path, analysis_id
                )

            await emit("mapping")
            activations = map_cortical_to_activations(cortical_map)

            await emit("scoring")
            scores = compute_ux_scores(activations)

        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        brain_regions = self._build_brain_regions(activations)
        ux_metrics = UXMetrics(
            attention_score=scores.attention_score,
            engagement_score=scores.engagement_score,
            cognitive_load=scores.cognitive_load,
            emotional_valence=scores.emotional_valence,
            memorability_score=scores.memorability_score,
            addiction_score=scores.addiction_score,
            overall_neuro_score=scores.overall_neuro_score,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        logger.info("[%s] Pipeline complete in %d ms", analysis_id, elapsed_ms)

        return AnalysisResult(
            id=analysis_id,
            media_type=MediaType(media_type),
            brain_regions=brain_regions,
            metrics=ux_metrics,
            timeline=self._build_timeline(timeline_raw) if timeline_raw else None,
            processing_time_ms=elapsed_ms,
            created_at=datetime.now(timezone.utc),
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _normalize_text_bytes(data: bytes) -> bytes:
        """Insert spaces after sentence-ending punctuation that is glued to
        the next word/quote.

        TRIBE's text path uses a context resolver that silently skips words
        whose context can't be matched. When the input has dialogue like
        `there.Johnsy` or `live."By` (period or quote followed directly by
        a capital letter without a space), the resolver leaves those words
        with empty context, and the LLaMA extractor then raises
        ``Empty text or context for target_words (...)`` and aborts the run.

        We pre-clean the bytes once so TRIBE never sees the malformed
        adjacency: split on punctuation→capital, period→quote, etc.
        """
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("utf-8", errors="replace")
        import re as _re
        text = _re.sub(r'([.!?])([A-Z])', r'\1 \2', text)
        text = _re.sub(r'([.!?])(["\'“”])', r'\1 \2', text)
        text = _re.sub(r'(["\'“”])([A-Z])', r'\1 \2', text)
        text = _re.sub(r'[ \t]+', ' ', text)
        return text.encode("utf-8")

    @staticmethod
    def _normalize_video_bytes(data: bytes, input_filename: Optional[str]) -> bytes:
        """Transcode video uploads to a clean H.264 MP4.

        TRIBE's video extractor calls ffmpeg internally to decode the input.
        Modern phone captures (iPhone HEVC 10-bit + Dolby Vision side data,
        QuickTime mov with multiple `mebx` metadata streams, rotation flags,
        Ambient Viewing Environment tags) cause ffmpeg to fail with
        ``At least one output file must be specified`` mid-pipeline. Pre-
        transcoding to plain H.264 yuv420p MP4 with stripped metadata makes
        every downstream tool happy.

        Falls back to the original bytes if ffmpeg is unavailable or the
        transcode fails — TRIBE will then attempt the raw file as before.
        """
        ffmpeg_exe = _resolve_ffmpeg()
        if not ffmpeg_exe:
            logger.warning("ffmpeg not found; passing video bytes through unmodified.")
            return data

        in_suffix = (Path(input_filename or "").suffix.lower() or ".mp4")
        src_fd, src_path = tempfile.mkstemp(suffix=in_suffix)
        os.close(src_fd)
        dst_fd, dst_path = tempfile.mkstemp(suffix=".mp4")
        os.close(dst_fd)
        try:
            with open(src_path, "wb") as f:
                f.write(data)
            cmd = [
                ffmpeg_exe, "-y", "-loglevel", "error",
                "-i", src_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k",
                "-map_metadata", "-1",
                "-movflags", "+faststart",
                dst_path,
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=600)
            if result.returncode != 0 or not Path(dst_path).exists() or Path(dst_path).stat().st_size == 0:
                stderr = result.stderr.decode("utf-8", errors="replace")[-500:]
                logger.warning("Video transcode failed (rc=%s): %s", result.returncode, stderr)
                return data
            with open(dst_path, "rb") as f:
                return f.read()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Video transcode raised (%s); using original bytes.", exc)
            return data
        finally:
            for p in (src_path, dst_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    @staticmethod
    def _suffix_for(media_type: str, input_filename: Optional[str]) -> str:
        suffix = Path(input_filename or "").suffix.lower()
        if suffix in _ALLOWED_SUFFIXES.get(media_type, set()):
            return suffix
        return _SUFFIX_MAP.get(media_type, ".tmp")

    def _run_tribe(
        self,
        media_type: str,
        file_path: str,
        analysis_id: str,
    ) -> tuple[np.ndarray, Optional[List[dict]]]:
        """
        Run in a thread (blocking I/O + model inference).
        Returns (mean_cortical_map, timeline_raw).
        """
        registry = get_registry()
        if registry.state() == "loading":
            ready = registry.wait_until_ready(settings.MODEL_LOAD_TIMEOUT_S)
            if not ready:
                raise RuntimeError(
                    f"TRIBE v2 is still loading after {settings.MODEL_LOAD_TIMEOUT_S}s. "
                    "Wait for /api/v1/health to report model_state='loaded' before uploading."
                )

        model = registry.get()
        if settings.REQUIRE_REAL_MODEL and model.is_stub:
            error = registry.error()
            detail = f" ({error})" if error else ""
            raise RuntimeError(
                "Real TRIBE v2 is unavailable; refusing to return stub predictions"
                f"{detail}. Check weights, tribev2 install, HuggingFace access, and startup logs."
            )
        timeline_raw: Optional[List[dict]] = None

        if media_type == "video":
            if hasattr(model, "predict_video_with_segments"):
                cortical_map, preds, segments = model.predict_video_with_segments(file_path)
                timeline_raw = self._build_video_timeline_from_predictions(preds, segments)
            else:
                cortical_map = model.predict_video(file_path)
                timeline_raw = self._stub_timeline() if model.is_stub else None

        elif media_type == "audio":
            cortical_map = model.predict_audio(file_path)

        elif media_type == "text":
            cortical_map = model.predict_text(file_path)

        else:
            raise ValueError(f"Unsupported media_type: {media_type!r}")

        return cortical_map, timeline_raw

    def _build_video_timeline_from_predictions(
        self,
        preds: np.ndarray,
        segments,
    ) -> Optional[List[dict]]:
        try:
            timeline = []
            for i, (seg_preds, segment) in enumerate(zip(preds, segments)):
                seg_map = seg_preds.astype(np.float32)
                acts = map_cortical_to_activations(seg_map)
                sc = compute_ux_scores(acts)
                timestamp = getattr(segment, "start", i * 30.0)
                timeline.append({
                    "timestamp_s": float(timestamp),
                    "attention": sc.attention_score,
                    "engagement": sc.engagement_score,
                    "emotional_valence": sc.emotional_valence,
                })
            return timeline
        except Exception as exc:
            logger.warning("Timeline generation failed (%s). Returning no timeline.", exc)
            return None

    def _build_video_timeline(
        self,
        model,
        file_path: str,
    ) -> Optional[List[dict]]:
        """
        Produce per-segment timeline by using TRIBE v2's per-segment predictions.
        Returns list of dicts with timestamp_s, attention, engagement, emotional_valence.
        """
        try:
            from tribev2 import TribeModel
            if not isinstance(model._model, TribeModel):
                return self._stub_timeline()

            events = model._model.get_events_dataframe(video_path=file_path)
            preds, segments = model._model.predict(events, verbose=False)
            # preds: (n_segments, 20484)

            timeline = []
            for i, (seg_preds, segment) in enumerate(zip(preds, segments)):
                seg_map = seg_preds.astype(np.float32)
                acts = map_cortical_to_activations(seg_map)
                sc = compute_ux_scores(acts)

                # segment.start is in seconds
                timestamp = getattr(segment, "start", i * 30.0)
                timeline.append({
                    "timestamp_s": float(timestamp),
                    "attention": sc.attention_score,
                    "engagement": sc.engagement_score,
                    "emotional_valence": sc.emotional_valence,
                })
            return timeline

        except Exception as exc:
            logger.warning("Timeline generation failed (%s). Returning stub.", exc)
            return self._stub_timeline()

    @staticmethod
    def _stub_timeline() -> List[dict]:
        """Minimal timeline for stub/fallback mode."""
        return [
            {"timestamp_s": float(i * 10), "attention": 50.0, "engagement": 50.0, "emotional_valence": 0.0}
            for i in range(3)
        ]

    def _build_brain_regions(self, activations: Dict[str, float]) -> List[BrainRegion]:
        return [
            BrainRegion(
                id=r.id,
                label=r.label,
                activation=activations.get(r.id, 0.5),
                dominant_modality=r.dominant_modality,
                description=r.description,
            )
            for r in BRAIN_REGIONS
        ]

    def _build_timeline(self, raw: List[dict]) -> List[TimelinePoint]:
        return [
            TimelinePoint(
                timestamp_s=p["timestamp_s"],
                attention=p["attention"],
                engagement=p["engagement"],
                emotional_valence=p["emotional_valence"],
            )
            for p in raw
        ]


# Module-level singleton
_pipeline: Optional[AnalysisPipeline] = None


def get_pipeline() -> AnalysisPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = AnalysisPipeline()
    return _pipeline
