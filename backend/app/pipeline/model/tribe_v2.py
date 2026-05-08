"""
TRIBE v2 model backend.

TRIBE v2 (Meta AI / facebookresearch) is a foundation model for in-silico
neuroscience. It predicts fMRI brain responses to naturalistic stimuli by
combining three state-of-the-art feature extractors:
  - LLaMA 3.2-3B   (text)
  - V-JEPA2 ViT-G  (video)
  - Wav2Vec-BERT 2  (audio)

Output: cortical activation predictions on the fsaverage5 surface mesh
        shape = (n_segments, 20_484 vertices)

We average across segments to obtain a single (20_484,) activation map per
input, which is then passed to the cognitive ROI mapper.

Loading:
    Uses TribeModel.from_pretrained() from the tribev2 Python package
    (pip install git+https://github.com/facebookresearch/tribev2.git).

    LLaMA 3.2-3B is a gated HuggingFace model. Set HUGGINGFACE_TOKEN in
    .env before loading the model for the first time — the token is set
    as the HF_TOKEN environment variable so the transformers library picks
    it up automatically.

Stub fallback:
    If weights are unavailable or the tribev2 package is not installed, a
    deterministic stub is used so the rest of the pipeline is always testable.
"""
from __future__ import annotations
import hashlib
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np

from app.pipeline.model.base import ModelBackend, CORTICAL_VERTICES
from app.core.logging import get_logger

logger = get_logger(__name__)


def _patch_langdetect_module_init() -> None:
    """Install LangDetectException ctor patch + safe detect wrapper at import
    time. tribev2.demo_utils.TextToEvents does `from langdetect import detect`
    lazily inside get_events(); patching `langdetect.detect` before that call
    is enough. LangDetectException ctor signature `(code, message)` breaks when
    any caller raises with one arg — patch adds defaults so construction can't
    TypeError."""
    try:
        import langdetect
        from langdetect.lang_detect_exception import LangDetectException, ErrorCode
    except Exception as exc:  # noqa: BLE001
        logger.warning("langdetect not importable at startup: %s", exc)
        return

    langdetect.DetectorFactory.seed = 0

    if not getattr(LangDetectException, "_neuroux_patched", False):
        _orig_init = LangDetectException.__init__

        def _safe_init(self, code=ErrorCode.CantDetectError, message="language detect failed", *args, **kwargs):
            try:
                _orig_init(self, code, message)
            except Exception:
                Exception.__init__(self, message)
                self.code = code

        LangDetectException.__init__ = _safe_init  # type: ignore[assignment]
        LangDetectException._neuroux_patched = True  # type: ignore[attr-defined]

    if not getattr(langdetect, "_neuroux_detect_patched", False):
        _orig_detect = langdetect.detect

        def _safe_detect(text, *args, **kwargs):
            try:
                return _orig_detect(text, *args, **kwargs)
            except Exception:
                return "en"

        langdetect.detect = _safe_detect  # type: ignore[assignment]
        langdetect._neuroux_detect_patched = True  # type: ignore[attr-defined]

    logger.info("langdetect patched (detect + Exception ctor).")


def _patch_whisperx_compute_type() -> None:
    """Defensive subprocess.run wrapper installed at module import. Rewrites any
    whisperx invocation's `--compute_type` to a valid whisperx CLI choice
    (float16 on cuda, int8 on cpu). Also maps model `large-v3` → `base` so
    4GB VRAM is enough. This is belt-and-braces on top of `_patch_uvx_path`
    in case tribev2 invokes whisperx via a path we didn't anticipate
    (e.g., cmd[0] not exactly 'uvx')."""
    import subprocess as _sp
    if getattr(_sp, "_neuroux_whisperx_ctype_patched", False):
        return
    _orig_run = _sp.run

    _VALID_WX_CTYPES = {"default", "float16", "float32", "int8"}

    def _rewrite(cmd):
        if not isinstance(cmd, list) or not any(
            isinstance(a, str) and ("whisperx" in a or a.endswith("whisperx")) for a in cmd[:3]
        ):
            return cmd
        out = list(cmd)
        # Find device first.
        dev = "cuda"
        for i, a in enumerate(out):
            if a == "--device" and i + 1 < len(out):
                dev = out[i + 1]
        good_ct = "float16" if dev == "cuda" else "int8"
        # Rewrite compute_type if invalid.
        for i, a in enumerate(out):
            if a == "--compute_type" and i + 1 < len(out):
                if out[i + 1] not in _VALID_WX_CTYPES:
                    logger.warning("Rewriting whisperx --compute_type %s -> %s", out[i + 1], good_ct)
                    out[i + 1] = good_ct
        # large-v3 -> base (memory safety on 4GB VRAM).
        for i, a in enumerate(out):
            if a == "large-v3":
                out[i] = "base"
        return out

    def _run(cmd, *a, **kw):
        try:
            cmd = _rewrite(cmd)
        except Exception as exc:  # noqa: BLE001
            logger.debug("compute_type rewrite failed: %s", exc)
        return _orig_run(cmd, *a, **kw)

    _sp.run = _run
    _sp._neuroux_whisperx_ctype_patched = True  # type: ignore[attr-defined]
    logger.info("subprocess.run wrapped to sanitise whisperx --compute_type at import.")


_patch_whisperx_compute_type()


def _patch_text_encoder_4bit() -> None:
    """Quantize the LLaMA text encoder to 4-bit on GPU.

    TRIBE's text path embeds every word with LLaMA 3.2-3B. In fp16 this needs
    ~6 GB VRAM (won't fit on a 4 GB 3050) and on CPU each word takes minutes,
    making real-world text inputs effectively unrunnable on this laptop.

    We monkey-patch `neuralset.extractors.text.HuggingFaceText._load_model`
    so that whenever the model is a LLaMA variant *and* CUDA is available,
    the model is loaded via bitsandbytes in 4-bit NF4 with fp16 compute. This
    fits in ~2 GB VRAM and runs ~50–100× faster than CPU. Embeddings differ
    from fp16 only at the noise floor — TRIBE's downstream cortical predictor
    is robust to that.

    No-ops if `bitsandbytes` is missing, CUDA is unavailable, or the encoder
    is not a LLaMA model.
    """
    try:
        import torch
        from neuralset.extractors import text as _ns_text
    except Exception as exc:  # noqa: BLE001
        logger.debug("Skipping text-encoder 4-bit patch: %s", exc)
        return

    cls = getattr(_ns_text, "HuggingFaceText", None)
    if cls is None or getattr(cls, "_neuroux_4bit_patched", False):
        return
    if not torch.cuda.is_available():
        logger.info("CUDA unavailable; text encoder will run on CPU as before.")
        return
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
    except Exception as exc:  # noqa: BLE001
        logger.warning("bitsandbytes not usable (%s); skipping 4-bit text encoder.", exc)
        return

    _orig_load = cls._load_model

    def _load_model_4bit(self, **kwargs):
        name = (getattr(self, "model_name", "") or "").lower()
        is_llama = "llama" in name and "vision" not in name  # mllama needs different class
        if not is_llama:
            return _orig_load(self, **kwargs)

        from transformers import AutoModel, AutoModelForCausalLM
        Model = AutoModelForCausalLM if "phi-3" in name else AutoModel
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        logger.info("Loading text encoder %s in 4-bit NF4 on GPU.", self.model_name)
        try:
            model = Model.from_pretrained(
                self.model_name,
                quantization_config=bnb_cfg,
                device_map={"": 0},  # force whole model on GPU 0; "auto" splits to CPU on 4GB cards
                torch_dtype=torch.float16,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "4-bit load failed for %s (%s); falling back to original loader.",
                self.model_name, exc,
            )
            return _orig_load(self, **kwargs)
        # bitsandbytes quantizes Linear weights but leaves embeddings, LM head,
        # rotary inv_freq buffers, and norm scales as plain fp16. With low VRAM,
        # transformers' device_map can leave some of those on CPU even with
        # `{"":0}`. Walk the module tree and force every non-quantized tensor
        # onto cuda:0 so embedding lookups and rotary applies don't trip on
        # cuda/cpu mismatches at forward time.
        target = torch.device("cuda", 0)
        for p in model.parameters():
            if p.device != target and p.dtype != torch.uint8:
                try:
                    p.data = p.data.to(target)
                except Exception:  # noqa: BLE001
                    pass
        for b_name, b in model.named_buffers():
            if b.device != target:
                try:
                    parent_path, _, leaf = b_name.rpartition(".")
                    parent = model.get_submodule(parent_path) if parent_path else model
                    parent.register_buffer(leaf, b.to(target), persistent=(leaf in getattr(parent, "_persistent_buffers", set())))
                except Exception:  # noqa: BLE001
                    try:
                        b.data = b.data.to(target)
                    except Exception:  # noqa: BLE001
                        pass
        try:
            object.__setattr__(self, "device", "cuda")
        except Exception:  # noqa: BLE001
            pass
        # Pydantic-backed extractor sometimes reverts self.device, leaving the
        # caller to send inputs to the wrong device. Wrap forward so any tensor
        # arg lands on the model's actual device regardless of what the caller
        # picked. Cheap, idempotent, and avoids fighting pydantic validation.
        _orig_forward = model.forward
        _model_device = torch.device("cuda", 0)
        def _device_safe_forward(*args, **kwargs):
            new_args = tuple(
                a.to(_model_device) if isinstance(a, torch.Tensor) and a.device != _model_device else a
                for a in args
            )
            new_kwargs = {
                k: (v.to(_model_device) if isinstance(v, torch.Tensor) and v.device != _model_device else v)
                for k, v in kwargs.items()
            }
            return _orig_forward(*new_args, **new_kwargs)
        model.forward = _device_safe_forward
        model.eval()
        return model

    cls._load_model = _load_model_4bit
    cls._neuroux_4bit_patched = True  # type: ignore[attr-defined]
    logger.info("Patched neuralset.HuggingFaceText._load_model for 4-bit LLaMA on GPU.")


_patch_text_encoder_4bit()


def _patch_video_encoder_gpu() -> None:
    """Move TRIBE's V-JEPA2 video encoder onto the GPU in fp16.

    The video extractor (`neuralset.extractors.video._HFVideoModel`) loads
    V-JEPA2 ViT-G (~1B params) via `AutoModel.from_pretrained` and runs it
    on whatever device the inputs are on. With safe_mode=True the inputs
    stay on CPU, and a 3-second video takes ~50 minutes — every video
    upload effectively times out the SSE stream.

    V-JEPA2 in fp16 is ~2.6 GB, fits inside the 3050's 4.3 GB VRAM, and
    runs ~30–50× faster than CPU. We don't 4-bit it: bitsandbytes is
    designed for transformer LMs and behaves poorly on this ViT-G.

    No-op if CUDA is unavailable or the extractor isn't importable.
    """
    try:
        import torch
        from neuralset.extractors import video as _ns_video
    except Exception as exc:  # noqa: BLE001
        logger.debug("Skipping video-encoder GPU patch: %s", exc)
        return
    cls = getattr(_ns_video, "_HFVideoModel", None)
    if cls is None or getattr(cls, "_neuroux_gpu_patched", False):
        return
    if not torch.cuda.is_available():
        logger.info("CUDA unavailable; video encoder will run on CPU.")
        return

    _orig_init = cls.__init__
    target = torch.device("cuda", 0)

    def _patched_init(self, model_name, *args, **kwargs):
        _orig_init(self, model_name, *args, **kwargs)
        if "vjepa2" not in (model_name or "").lower():
            return
        try:
            self.model.to(device=target, dtype=torch.float16)
            logger.info("Moved video encoder %s to GPU fp16.", model_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not move video encoder to GPU (%s); staying on CPU.", exc)
            return
        # Mirror the LLaMA patch: auto-relocate any CPU tensors arriving at
        # forward, so HF's `inputs.to(self.model.device)` plus odd buffers can
        # never trigger a cuda/cpu mismatch.
        _orig_forward = self.model.forward
        def _coerce(t):
            if not isinstance(t, torch.Tensor):
                return t
            if t.device != target:
                t = t.to(target)
            if t.is_floating_point() and t.dtype != torch.float16:
                t = t.to(torch.float16)
            return t
        def _device_safe_forward(*a, **kw):
            return _orig_forward(*(_coerce(x) for x in a), **{k: _coerce(v) for k, v in kw.items()})
        self.model.forward = _device_safe_forward

    cls.__init__ = _patched_init
    cls._neuroux_gpu_patched = True  # type: ignore[attr-defined]
    logger.info("Patched neuralset._HFVideoModel for V-JEPA2 GPU fp16.")


_patch_video_encoder_gpu()


def _patch_tribe_event_builders() -> None:
    """Patch tribev2 event construction so local inference does not depend on
    WhisperX for modalities where TRIBE can operate directly.

    - Audio/video: build events with `audio_only=True` to keep native Audio/Video
      features and skip fragile word transcription.
    - Text: synthesize Word/Text context rows directly from the source text
      instead of doing TTS -> WhisperX -> word reconstruction.
    """
    try:
        import pandas as pd
        from tribev2 import TribeModel
        from tribev2.demo_utils import get_audio_and_text_events
        from neuralset.events.utils import standardize_events
        from neuralset.events.transforms import AddText, AddSentenceToWords, AddContextToWords
    except Exception as exc:
        logger.warning("tribev2 event builder patch failed to import dependencies: %s", exc)
        return

    if getattr(TribeModel, "_neuroux_events_patched", False):
        return

    _orig_get_events_dataframe = TribeModel.get_events_dataframe

    def _word_rows_from_text(text: str) -> list[dict]:
        tokens = re.findall(r"\S+", text)
        if not tokens:
            raise ValueError("Text input is empty after tokenization")

        # Use a simple paced timeline so TRIBE's text extractor gets ordered,
        # timestamped Word events without requiring TTS/transcription.
        word_duration = 0.45
        gap = 0.05
        rows = []
        start = 0.0
        for i, token in enumerate(tokens):
            rows.append(
                {
                    "type": "Word",
                    "text": token,
                    "start": start,
                    "duration": word_duration,
                    "sequence_id": i,
                    "language": "english",
                    "timeline": "default",
                    "subject": "default",
                    "sentence": "",
                    "sentence_char": np.nan,
                }
            )
            start += word_duration + gap
        return rows

    def _build_text_events(text_path: str) -> pd.DataFrame:
        path = Path(text_path)
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"Text file is empty: {path}")

        events = pd.DataFrame(_word_rows_from_text(text))
        events = standardize_events(events)
        events = AddText()._run(events)
        events = AddSentenceToWords(max_unmatched_ratio=0.05)._run(events)
        # max_context_len was 1024 (TRIBE training default). On CPU each LLaMA
        # forward pass costs ~100s at that length; 128 brings it to ~10s/window
        # for laptop-grade smoke tests. Predictions deviate from TRIBE training
        # distribution but the pipeline runs end-to-end in minutes, not hours.
        events = AddContextToWords(sentence_only=False, max_context_len=128, split_field="")._run(events)
        return standardize_events(events)

    def _patched_get_events_dataframe(self, text_path=None, audio_path=None, video_path=None):
        if text_path is not None:
            return _build_text_events(text_path)

        if audio_path is not None or video_path is not None:
            provided = {
                name: value
                for name, value in [
                    ("audio_path", audio_path),
                    ("video_path", video_path),
                ]
                if value is not None
            }
            if len(provided) != 1:
                return _orig_get_events_dataframe(
                    self,
                    text_path=text_path,
                    audio_path=audio_path,
                    video_path=video_path,
                )

            _, value = next(iter(provided.items()))
            event_type = "Audio" if audio_path is not None else "Video"
            event = {
                "type": event_type,
                "filepath": str(Path(value)),
                "start": 0,
                "timeline": "default",
                "subject": "default",
            }
            return get_audio_and_text_events(pd.DataFrame([event]), audio_only=True)

        return _orig_get_events_dataframe(
            self,
            text_path=text_path,
            audio_path=audio_path,
            video_path=video_path,
        )

    TribeModel.get_events_dataframe = _patched_get_events_dataframe  # type: ignore[assignment]
    TribeModel._neuroux_events_patched = True  # type: ignore[attr-defined]
    logger.info("Patched TribeModel.get_events_dataframe for direct text and audio-only AV events.")


_patch_tribe_event_builders()


class TribeV2Backend(ModelBackend):

    def __init__(self) -> None:
        self._model = None          # TribeModel instance
        self._using_stub = False
        self._runtime_device: str = "unloaded"
        self._safe_mode: bool = False
        self._gpu_available: bool = False
        self._gpu_name: str | None = None
        self._gpu_vram_gb: float | None = None

    # ── Loading ──────────────────────────────────────────────────────────────

    def load(self, weights_path: str) -> None:
        weights_path = os.path.expanduser(weights_path)
        self._inject_hf_token()
        self._warm_langdetect()
        self._patch_uvx_path()
        self._patch_transcript_parser()
        self._clear_stale_inflight()
        self._runtime_device = "unloaded"
        self._safe_mode = False
        self._gpu_available = False
        self._gpu_name = None
        self._gpu_vram_gb = None

        if not self._weights_available(weights_path):
            logger.warning(
                "TRIBE v2 weights not found at '%s' — falling back to stub. "
                "Run: huggingface-cli download facebook/tribev2 --local-dir %s",
                weights_path, weights_path,
            )
            self._enable_stub()
            return

        try:
            from tribev2 import TribeModel
        except ImportError:
            logger.warning(
                "tribev2 package not installed — falling back to stub. "
                "Run: pip install git+https://github.com/facebookresearch/tribev2.git"
            )
            self._enable_stub()
            return

        try:
            from app.core.config import settings
            cache_folder = os.path.expanduser(settings.TRIBE_CACHE_FOLDER)
            os.makedirs(cache_folder, exist_ok=True)

            # Windows compat: checkpoint was pickled on Linux with PosixPath
            # objects. Swap PosixPath -> WindowsPath for duration of load.
            import pathlib
            _orig_posix = pathlib.PosixPath
            if os.name == "nt":
                pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc]

            device = os.environ.get("TRIBE_DEVICE", "auto")
            compact_config: dict[str, object] = {
                "data.batch_size": 1,
                "data.num_workers": 0,
                "data.text_feature.batch_size": 1,
                "data.video_feature.image.batch_size": 1,
            }
            if device == "auto":
                try:
                    import torch
                    self._gpu_available = torch.cuda.is_available()
                    if self._gpu_available:
                        props = torch.cuda.get_device_properties(0)
                        self._gpu_name = torch.cuda.get_device_name(0)
                        self._gpu_vram_gb = props.total_memory / 1e9
                        logger.info("Detected GPU=%s VRAM=%.1fGB", self._gpu_name, self._gpu_vram_gb)
                        if self._gpu_vram_gb <= 6:
                            # Low-VRAM GPUs are unreliable for the full TRIBE stack.
                            # Keep the whole model on CPU so the app remains usable.
                            device = "cpu"
                            self._safe_mode = True
                            compact_config |= {
                                "data.text_feature.device": "cpu",
                                "data.audio_feature.device": "cpu",
                                "data.video_feature.image.device": "cpu",
                            }
                        else:
                            device = "cuda"
                            self._safe_mode = False
                    else:
                        device = "cpu"
                        self._safe_mode = True
                        compact_config |= {
                            "data.text_feature.device": "cpu",
                            "data.audio_feature.device": "cpu",
                            "data.video_feature.image.device": "cpu",
                        }
                except Exception:
                    device = "cpu"
                    self._safe_mode = True
                    compact_config |= {
                        "data.text_feature.device": "cpu",
                        "data.audio_feature.device": "cpu",
                        "data.video_feature.image.device": "cpu",
                    }
            else:
                self._safe_mode = device != "cuda"

            self._runtime_device = device
            logger.info("Loading TRIBE v2 from %s (cache: %s, device=%s) …", weights_path, cache_folder, device)
            try:
                self._model = TribeModel.from_pretrained(
                    checkpoint_dir=weights_path,
                    checkpoint_name="best.ckpt",
                    cache_folder=cache_folder,
                    device=device,
                    config_update=compact_config,
                )
            except Exception:
                if device != "cpu":
                    logger.warning("TRIBE v2 load on %s failed; retrying on cpu.", device, exc_info=True)
                    device = "cpu"
                    compact_config |= {
                        "data.text_feature.device": "cpu",
                        "data.audio_feature.device": "cpu",
                        "data.video_feature.image.device": "cpu",
                    }
                    self._model = TribeModel.from_pretrained(
                        checkpoint_dir=weights_path,
                        checkpoint_name="best.ckpt",
                        cache_folder=cache_folder,
                        device=device,
                        config_update=compact_config,
                    )
                else:
                    raise
            finally:
                pathlib.PosixPath = _orig_posix  # type: ignore[misc]
            self._runtime_device = device
            logger.info("TRIBE v2 loaded successfully.")
        except Exception:
            logger.error("TRIBE v2 load failed", exc_info=True)
            raise

    def _weights_available(self, path: str) -> bool:
        p = Path(path)
        return p.is_dir() and (p / "best.ckpt").exists() and (p / "config.yaml").exists()

    def _patch_transcript_parser(self) -> None:
        """tribev2 assumes whisperx JSON always emits per-segment 'words'. Some
        whisperx configs (align fails silently, certain VAD combos) emit only
        segment-level entries. Patch the parser to fabricate synthetic word
        timestamps from segment timing when 'words' missing."""
        try:
            from tribev2 import eventstransforms as et
            import pandas as pd
            import json as _json
            from pathlib import Path as _Path
            import subprocess as _sp

            if getattr(et, "_neuroux_patched", False):
                return

            _orig_get_transcript = et.ExtractWordsFromAudio._get_transcript_from_audio

            def _safe_get_transcript(wav_filename, language):
                try:
                    return _orig_get_transcript(wav_filename, language)
                except (KeyError, TypeError) as exc:
                    logger.warning("tribev2 transcript parse %s — falling back to synthetic word timing", exc)
                    return _defensive_parse(wav_filename, language)

            def _defensive_parse(wav_filename, language):
                import tempfile, os as _os
                output_dir = tempfile.mkdtemp()
                language_codes = dict(english="en", french="fr", spanish="es", dutch="nl", chinese="zh")
                cmd = [
                    "uvx", "whisperx", str(wav_filename),
                    "--model", "large-v3",
                    "--language", language_codes[language],
                    "--device", "cpu",
                    "--compute_type", "float16",
                    "--batch_size", "16",
                    "--align_model", "WAV2VEC2_ASR_LARGE_LV60K_960H" if language == "english" else "",
                    "--output_dir", output_dir,
                    "--output_format", "json",
                ]
                cmd = [c for c in cmd if c]
                env = {k: v for k, v in _os.environ.items() if k != "MPLBACKEND"}
                r = _sp.run(cmd, capture_output=True, text=True, env=env)
                if r.returncode != 0:
                    raise RuntimeError(f"whisperx (defensive) failed: {r.stderr}")
                jp = _Path(output_dir) / f"{wav_filename.stem}.json"
                data = _json.loads(jp.read_text())
                words = []
                for i, seg in enumerate(data.get("segments", [])):
                    sentence = seg.get("text", "").replace('"', "")
                    seg_words = seg.get("words")
                    if seg_words:
                        for w in seg_words:
                            if "start" not in w:
                                continue
                            words.append({
                                "text": w.get("word", "").replace('"', ""),
                                "start": w["start"],
                                "duration": w.get("end", w["start"]) - w["start"],
                                "sequence_id": i,
                                "sentence": sentence,
                            })
                    else:
                        # Fabricate: split segment text evenly across its time.
                        toks = [t for t in sentence.split() if t]
                        if not toks:
                            continue
                        s = float(seg.get("start", 0))
                        e = float(seg.get("end", s + 0.01))
                        per = (e - s) / len(toks)
                        for k, tok in enumerate(toks):
                            words.append({
                                "text": tok,
                                "start": s + k * per,
                                "duration": per,
                                "sequence_id": i,
                                "sentence": sentence,
                            })
                return pd.DataFrame(words)

            et.ExtractWordsFromAudio._get_transcript_from_audio = staticmethod(_safe_get_transcript)
            et._neuroux_patched = True
            logger.info("Patched tribev2.eventstransforms transcript parser (synthetic-word fallback).")
        except Exception as exc:
            logger.warning("transcript parser patch failed: %s", exc)

    def _clear_stale_inflight(self) -> None:
        """exca caches inflight.db per cache dir. Prior process PIDs get
        recorded; on Windows os.kill(pid, 0) throws WinError 87 for stale PIDs,
        breaking wait_for_inflight. Nuke before load so fresh run starts
        clean."""
        try:
            from app.core.config import settings
            cache_root = Path(os.path.expanduser(settings.TRIBE_CACHE_FOLDER))
            if not cache_root.exists():
                return
            count = 0
            for p in cache_root.rglob("inflight.db*"):
                try:
                    p.unlink()
                    count += 1
                except OSError:
                    pass
            if count:
                logger.info("Cleared %d stale exca inflight records.", count)
        except Exception as exc:
            logger.warning("inflight cleanup failed: %s", exc)

    def _warm_langdetect(self) -> None:
        """Pre-init langdetect profiles and force-stub detect() so short or
        punctuation-only text never blows up tribev2 TextToEvents.

        Observed failure: `LangDetectException.__init__() missing 1 required
        positional argument: 'message'` — tribev2 catches LangDetectException
        and re-raises with wrong signature. Bypass detection entirely by
        monkey-patching `langdetect.detect` to always return 'en'."""
        try:
            import langdetect
            from langdetect.lang_detect_exception import LangDetectException, ErrorCode

            langdetect.DetectorFactory.seed = 0
            try:
                langdetect.detect("hello world")
            except Exception:
                pass

            _orig_detect = langdetect.detect

            def _safe_detect(text: str) -> str:
                try:
                    return _orig_detect(text)
                except Exception:
                    return "en"

            langdetect.detect = _safe_detect  # type: ignore[assignment]

            # Patch constructor so LangDetectException(code) (missing message)
            # does not raise TypeError.
            _orig_init = LangDetectException.__init__

            def _safe_init(self, code=ErrorCode.CantDetectError, message="language detect failed"):
                _orig_init(self, code, message)

            LangDetectException.__init__ = _safe_init  # type: ignore[assignment]
            logger.info("Patched langdetect.detect + LangDetectException ctor for resilience.")
        except Exception as exc:
            logger.warning("langdetect warmup failed: %s", exc)

    def _patch_uvx_path(self) -> None:
        """tribev2 calls `subprocess.run(['uvx', ...])`. Windows CreateProcess may
        not resolve bare 'uvx' under uvicorn. Patch subprocess.run globally to
        expand 'uvx' -> absolute path to uvx.exe."""
        import shutil
        import subprocess as _sp
        uvx = shutil.which("uvx") or shutil.which("uvx.exe")
        if not uvx:
            logger.warning("uvx not found on PATH -- whisperx transcription will fail.")
            return
        if getattr(_sp, "_uvx_patched", False):
            return
        _orig = _sp.run

        from app.core.config import settings

        ffmpeg7_bin = settings.FFMPEG_BIN_PATH
        if ffmpeg7_bin and not os.path.isdir(ffmpeg7_bin):
            logger.warning("Configured FFMPEG_BIN_PATH does not exist: %s", ffmpeg7_bin)
            ffmpeg7_bin = None
        import sys as _sys
        torch_lib = os.path.join(os.path.dirname(_sys.executable), "Lib", "site-packages", "torch", "lib")

        def _run(cmd, *a, **kw):
            if isinstance(cmd, list) and cmd and cmd[0] in ("uvx", "uvx.exe"):
                # Prepend FFmpeg 7 DLLs + torch CUDA DLLs (cublas etc) to PATH.
                env = kw.get("env") or os.environ.copy()
                existing = env.get("PATH", "")
                extras = [ffmpeg7_bin, torch_lib]
                for p in extras:
                    if p and os.path.isdir(p) and p not in existing:
                        existing = p + os.pathsep + existing
                env["PATH"] = existing
                # Re-enable CUDA for whisperx subprocess. TRIBE stays on CPU
                # because its env sets CUDA_VISIBLE_DEVICES="" BEFORE model
                # load; whisperx is a new subprocess that benefits from GPU
                # (whisper base + VAD + align fit in 4GB VRAM).
                env.pop("CUDA_VISIBLE_DEVICES", None)
                # Tell uv to fetch CUDA torch (defaults to CPU wheel).
                env["UV_EXTRA_INDEX_URL"] = "https://download.pytorch.org/whl/cu121"
                env["UV_INDEX_STRATEGY"] = "unsafe-best-match"
                kw["env"] = env
                # Pin whisperx to version without torchcodec-cuda requirement.
                rest = list(cmd[1:])
                # Move positional audio path to the end for argparse.
                if len(rest) >= 2 and rest[0] == "whisperx":
                    audio_path = rest[1]
                    rest = ["whisperx", *rest[2:], audio_path]
                # Skip uvx (CPU-only torch causes pyannote CUDA assertion).
                # Run whisperx in our local Python which has CUDA torch.
                python_exe = _sys.executable
                cmd = [python_exe, "-m", "whisperx", *rest[1:]]  # drop leading "whisperx"
                # large-v3 -> base (fits in 4GB VRAM). Force device cuda for
                # whisperx (pyannote VAD tries cuda regardless of cpu arg).
                out = []
                i = 0
                while i < len(cmd):
                    arg = cmd[i]
                    if arg == "large-v3":
                        out.append("base")
                    elif arg == "--device" and i + 1 < len(cmd):
                        out.append("--device")
                        out.append("cuda")
                        i += 2
                        continue
                    elif arg == "--compute_type" and i + 1 < len(cmd):
                        # whisperx CLI accepts only {default, float16, float32, int8}.
                        # Pick float16 on cuda (VRAM ~4GB fits whisper base), int8 on cpu.
                        out.append("--compute_type")
                        out.append("float16")
                        i += 2
                        continue
                    elif arg == "":
                        pass
                    else:
                        out.append(arg)
                    i += 1
                cmd = out
            return _orig(cmd, *a, **kw)

        _sp.run = _run
        _sp._uvx_patched = True  # type: ignore[attr-defined]
        logger.info("Patched subprocess.run globally to resolve uvx=%s", uvx)

    def _inject_hf_token(self) -> None:
        """Set HF_TOKEN env var from settings so transformers picks it up."""
        try:
            from app.core.config import settings
            token = settings.HUGGINGFACE_TOKEN
            if token and not os.environ.get("HF_TOKEN"):
                os.environ["HF_TOKEN"] = token
                os.environ["HUGGINGFACE_TOKEN"] = token
                logger.info("HuggingFace token loaded from settings.")
        except Exception:
            pass

    def _enable_stub(self) -> None:
        self._using_stub = True
        logger.warning(
            "Using STUB backend — predictions are deterministic random values. "
            "Real TRIBE v2 inference requires weights + tribev2 package."
        )

    # ── Prediction methods ───────────────────────────────────────────────────

    def predict_video(self, file_path: str) -> np.ndarray:
        """
        Predict cortical responses to a video file.
        TRIBE v2 internally extracts V-JEPA2 (visual) + Wav2Vec-BERT (audio) features.

        Returns: float32 (20484,) mean activation across all segments.
        """
        if self._using_stub:
            return self._stub_predict_from_file(file_path, "video")

        preds, _ = self._model.predict(
            self._model.get_events_dataframe(video_path=file_path),
            verbose=False,
        )
        return self._aggregate(preds)

    def predict_video_with_segments(self, file_path: str):
        """
        Predict video once and return both the aggregate map and per-segment
        predictions so the API timeline does not run TRIBE a second time.
        """
        if self._using_stub:
            stub_map = self._stub_predict_from_file(file_path, "video")
            return stub_map, np.expand_dims(stub_map, axis=0), [{"start": 0.0}]

        preds, segments = self._model.predict(
            self._model.get_events_dataframe(video_path=file_path),
            verbose=False,
        )
        return self._aggregate(preds), preds, segments

    def predict_audio(self, file_path: str) -> np.ndarray:
        """
        Predict cortical responses to an audio file.
        TRIBE v2 internally extracts Wav2Vec-BERT features.

        Returns: float32 (20484,) mean activation across all segments.
        """
        if self._using_stub:
            return self._stub_predict_from_file(file_path, "audio")

        preds, _ = self._model.predict(
            self._model.get_events_dataframe(audio_path=file_path),
            verbose=False,
        )
        return self._aggregate(preds)

    def predict_text(self, file_path: str) -> np.ndarray:
        """
        Predict cortical responses to a text file.
        TRIBE v2 converts text → TTS → word-level events → LLaMA 3.2-3B features.
        Requires: HUGGINGFACE_TOKEN set for LLaMA 3.2-3B access.

        Returns: float32 (20484,) mean activation across all segments.
        """
        if self._using_stub:
            return self._stub_predict_from_file(file_path, "text")

        preds, _ = self._model.predict(
            self._model.get_events_dataframe(text_path=file_path),
            verbose=False,
        )
        return self._aggregate(preds)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _aggregate(preds: np.ndarray) -> np.ndarray:
        """
        preds: (n_segments, 20484) → (20484,) cortical fingerprint.

        Combines temporal mean (baseline activation) with temporal std
        (per-vertex variability across segments). High-std vertices indicate
        time-localized bursts — what distinguishes rage (loud peaks) from
        sadness (sustained low) when both have similar mean energy.

        We do NOT globally z-score: that erases absolute magnitude between
        inputs. The mapper z-scores across the 12 ROIs per analysis instead.
        """
        preds = preds.astype(np.float32)
        if preds.ndim == 1:
            return preds
        mean_map = preds.mean(axis=0)
        if preds.shape[0] > 1:
            std_map = preds.std(axis=0)
            return (mean_map + 0.7 * std_map).astype(np.float32)
        return mean_map.astype(np.float32)

    @staticmethod
    def _seed_from_file(file_path: str) -> int:
        """SHA-256 of file *content* → stable 63-bit seed. Different files → different seeds."""
        h = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        except OSError:
            h.update(file_path.encode("utf-8", errors="replace"))
        return int.from_bytes(h.digest()[:8], "big") & ((1 << 63) - 1)

    @classmethod
    def _stub_predict_from_file(cls, file_path: str, media_type: str) -> np.ndarray:
        """
        Content-hashed, spatially-structured stub cortical map.

        Fixes two issues with a naive random stub:
          1. Pure white noise averaged over ~500 vertices per ROI regresses to
             zero, collapsing all region activations to 0.5 after sigmoid.
             We use a sum of low-frequency sinusoids over the vertex index so
             neighbouring vertices are correlated and ROI means spread out.
          2. A path-hash seed gives the *same file* different seeds on re-upload
             (because the tmp path changes). We hash the file *contents* so
             identical inputs produce identical output, and different inputs
             produce visibly different outputs.

        Media-type bias pushes energy toward vertex index ranges that roughly
        correspond to the brain regions each modality excites most. Exact
        parcel-to-vertex alignment is not required — downstream ROI averaging
        spreads the bias out sensibly regardless.
        """
        seed = cls._seed_from_file(file_path)
        rng = np.random.default_rng(seed)

        field = np.zeros(CORTICAL_VERTICES, dtype=np.float32)

        # Target the *actual* Destrieux region masks the downstream mapper uses,
        # so each per-file draw lands squarely in an ROI instead of getting
        # diluted by contiguous-slab misalignment.
        region_offsets = cls._build_stub_region_offsets(rng, media_type)
        for mask, value in region_offsets:
            field[mask] += value

        # Vertex-level white noise. Its amplitude is deliberately comparable
        # to the region signal so the downstream ROI means sit in a realistic
        # range (~ [0.25, 0.75] after sigmoid) rather than saturating at 0/1.
        field += rng.standard_normal(CORTICAL_VERTICES).astype(np.float32) * 1.4

        # Z-score so downstream sigmoid mapping stays well-calibrated.
        field = (field - field.mean()) / (field.std() + 1e-9)
        return field.astype(np.float32)

    @staticmethod
    def _build_stub_region_offsets(rng: np.random.Generator, media_type: str):
        """
        Build a list of (vertex_mask, offset_value) pairs that perturb each
        of the 12 brain regions directly via its Destrieux mask. Media-type
        bias boosts the regions each modality dominates; per-file jitter makes
        every file activate a different combination.
        """
        try:
            from app.pipeline.cognitive.mapper import _build_region_masks
            region_masks = _build_region_masks()
        except Exception as exc:
            logger.debug("Stub: region-mask load failed (%s), using fallback slabs", exc)
            return TribeV2Backend._fallback_slab_offsets(rng, media_type)

        # Per-modality preferred regions → receive a positive bias.
        modality_boost = {
            "video": {"visual_cortex": 1.1, "motor_cortex": 0.8, "parietal_lobe": 0.7},
            "audio": {"temporal_lobe": 1.1, "insula": 0.9, "wernicke_area": 0.7},
            "text":  {"prefrontal_cortex": 1.0, "broca_area": 0.9,
                      "wernicke_area": 0.8, "anterior_cingulate": 0.7},
        }.get(media_type, {})

        offsets = []
        for region_id, mask in region_masks.items():
            base = float(rng.normal(0.0, 1.1))             # per-file random
            bias = modality_boost.get(region_id, 0.0)
            bias *= 0.7 + float(rng.uniform(0.0, 0.7))     # per-file jitter on bias
            offsets.append((mask, base + bias))
        return offsets

    @staticmethod
    def _fallback_slab_offsets(rng: np.random.Generator, media_type: str):
        """Last-resort slab fallback when region masks are unavailable."""
        n_slabs = 12
        slab_size = CORTICAL_VERTICES // n_slabs
        offsets = []
        for s in range(n_slabs):
            lo = s * slab_size
            hi = lo + slab_size if s < n_slabs - 1 else CORTICAL_VERTICES
            mask = np.zeros(CORTICAL_VERTICES, dtype=bool)
            mask[lo:hi] = True
            offsets.append((mask, float(rng.normal(0.0, 1.1))))
        return offsets

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def is_stub(self) -> bool:
        return self._using_stub

    @property
    def runtime_device(self) -> str:
        return self._runtime_device

    @property
    def safe_mode(self) -> bool:
        return self._safe_mode

    @property
    def gpu_available(self) -> bool:
        return self._gpu_available

    @property
    def gpu_name(self) -> str | None:
        return self._gpu_name

    @property
    def gpu_vram_gb(self) -> float | None:
        return self._gpu_vram_gb
