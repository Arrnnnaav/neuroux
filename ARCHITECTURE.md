# NeuroUX — Architecture

In-depth notes on the pipeline, models, and scoring formulas. For a quick overview see [README.md](README.md).

## Pipeline

```
Input → tempfile → TRIBE v2 → (n_seg, 20484) → aggregate → (20484,)
      → Destrieux ROI mean → 12 activations [0,1] → UX scorer → 7 metrics
      → FastAPI → Next.js (3D brain + radar + timeline)
```

- TRIBE v2 output is a fsaverage5 cortical surface (20,484 vertices = 10,242 left + 10,242 right hemisphere).
- Destrieux 2009 atlas (via nilearn) is used for ROI averaging.
- Swapping the model means changing `registry.py` only; the cognitive layer and frontend stay unchanged.

## Setup

```bash
# Backend
cd backend && pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/tribev2.git
cp .env.example .env       # backend/.env preferred, repo-root .env also works
uvicorn app.main:app --port 8000

# Frontend
cd frontend && npm install && npm run dev
```

The backend ships with a deterministic stub fallback (SHA-256-of-file → seeded RNG with realistic per-modality region biases) so the rest of the pipeline is always testable without the TRIBE weights.

Weights: `huggingface-cli download facebook/tribev2 --local-dir model_weights/tribe_v2` (needs an HF token + LLaMA 3.2 license acceptance).

## Environment

`backend/.env` is preferred; a repo-root `.env` is also supported.

```
MODEL_BACKEND=tribe_v2
MODEL_WEIGHTS_PATH=../model_weights/tribe_v2
HUGGINGFACE_TOKEN=hf_...               # LLaMA 3.2-3B is gated
TRIBE_CACHE_FOLDER=../model_weights/tribe_v2_cache
FFMPEG_BIN_PATH=tools/ffmpeg-7.1.1-full_build-shared/bin
DB_URL=sqlite+aiosqlite:///./neuroUx.db
CORS_ORIGINS=["http://localhost:3000"]
MAX_UPLOAD_MB=500
```

Frontend `.env.local`: `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000`.

## API (prefix `/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status + model loaded |
| POST | `/analyze` | multipart: file + media_type |
| GET | `/analyze/{id}` | fetch result |
| POST | `/analyze/stream` | returns SSE stream_url |
| GET | `/analyze/{id}/events` | SSE progress |
| POST | `/analyze/batch` | max 10 |
| GET | `/analyze/{id}/timeline` | video only |
| POST | `/compare` | A/B |
| GET | `/history` | paginated |
| POST | `/feedback/{id}` | rating up/down |
| GET | `/models` | backend info |

SSE stages: `preprocessing → embedding → mapping → scoring → done` (or `error` / `timeout`).

## TRIBE v2 backend

- `load()`: checks `best.ckpt` + `config.yaml`; stub fallback if missing.
- `_inject_hf_token()` sets `HF_TOKEN` in the environment before model load.
- `predict_*(file_path)` → `model.predict(model.get_events_dataframe(...))` → `_aggregate`.
- `_aggregate`: per-vertex `mean + 0.7 * std` across segments (preserves emotional bursts; no global z-score).
- Stub: SHA-256 file hash seeds RNG with per-modality bias (video → visual cortex, audio → temporal/insula, text → prefrontal/broca) using real Destrieux masks.

### GPU acceleration patches

`tribe_v2.py` ships monkey-patches that move the heavy text and video encoders to GPU on a low-VRAM machine:

- **Text** — `_patch_text_encoder_4bit` wraps `neuralset.HuggingFaceText._load_model` to load LLaMA 3.2-3B in 4-bit NF4 (~2 GB VRAM) with `bitsandbytes`. Includes a forward wrapper that auto-relocates input tensors so pydantic field overrides cannot leave inputs on CPU.
- **Video** — `_patch_video_encoder_gpu` wraps `_HFVideoModel.__init__` to move V-JEPA2 ViT-G to fp16 on `cuda:0` (~2.6 GB VRAM). Same forward-wrapper pattern, with dtype coercion to fp16 for floating-point inputs.

Both patches no-op if CUDA is unavailable, fall back gracefully on load failure, and log their status at startup.

## Orchestrator

`AnalysisPipeline.run(media_type, data, analysis_id, progress_queue)` writes a tempfile with the right suffix (`.mp4` / `.wav` / `.txt`), runs `_run_tribe` via `asyncio.to_thread`, then maps → scores → emits stage events.

For text inputs, `_normalize_text_bytes` pre-cleans concatenated punctuation (`there.Johnsy` → `there. Johnsy`) so TRIBE's word-context resolver doesn't drop tokens.

Video only: `_build_video_timeline_from_predictions` produces a per-segment timeline of `{timestamp_s, attention, engagement, emotional_valence}` from TRIBE's per-segment outputs (no second forward pass).

## 12 brain regions

Subcortical regions (amygdala, hippocampus, nucleus accumbens) use nearest cortical proxies because fsaverage5 is cortex-only.

| ID | Parcels (key) | Modality |
|---|---|---|
| visual_cortex | G_and_S_occipital_inf, Pole_occipital, S_calcarine | video |
| prefrontal_cortex | G_front_inf-*, G_front_middle, G_front_sup, G_orbital | video+text |
| amygdala | G_oc-temp_med-Parahip, G_temporal_inf | audio+video |
| anterior_cingulate | G_cingul-Post-*, G_and_S_cingul-Mid-* | text |
| motor_cortex | G_precentral, S_precentral-* | video |
| hippocampus | G_oc-temp_med-Parahip, G_oc-temp_med-Lingual | text+audio |
| nucleus_accumbens | G_orbital, G_and_S_transv_frontopol | audio+video |
| insula | G_insular_short, G_Ins_lg_and_S_cent_ins, S_circular_insula_* | audio |
| temporal_lobe | G_temporal_inf, G_temporal_middle, Pole_temporal | audio+text |
| parietal_lobe | G_pariet_inf-*, G_parietal_sup, S_intrapariet_* | video |
| broca_area | G_front_inf-Opercular, G_front_inf-Triangul | text |
| wernicke_area | G_temporal_sup, G_pariet_inf-Angular | text+audio |

## Mapper

`map_cortical_to_activations(cortical_map) -> Dict[str, float]`:

1. `nilearn.datasets.fetch_atlas_surf_destrieux` (nilearn-cached).
2. Concat L+R labels → (20,484,).
3. Per-parcel boolean masks → bilateral region masks (partial match OK).
4. `roi_mean = cortical_map[mask].mean()` for each of the 12 regions.
5. **Cross-ROI z-score** the 12 ROI means (mean 0, std 1 across regions), then `sigmoid(z * 1.2)` → activation in roughly [0.15, 0.85].

Z-scoring across the 12 ROIs (not across 20,484 vertices) is what guarantees that two different inputs produce visibly different region rankings. Pure vertex-z-scoring collapses scores to identical near-0.5 values for any speech input.

`_load_destrieux_masks()` and `_build_region_masks()` are `@lru_cache(maxsize=1)`. Fallback if nilearn is absent: split vertices evenly across 12 regions.

## Scorer formulas

`_weighted(pairs)` is normalised internally. After weighting, each [0,1] metric is stretched away from the 0.5 baseline by `_gain(value, 2.0)` so 2-point region differences become 4-point score differences.

```
attention      = gain( w(prefrontal·0.45, ACC·0.30, parietal·0.25) ) × 100
engagement     = gain( w(motor·0.55, n_accumbens·0.35, amygdala·0.10) ) × 100
cognitive_load = gain( w((1-prefrontal)·0.50, ACC·0.30, (1-wernicke)·0.20) ) × 100
emotional_valence = clamp(-1,1, (raw-0.20)×4)
  raw = n_accumbens·0.50 - amygdala·0.30 + insula·0.20
memorability   = gain( w(hippocampus·0.60, temporal·0.40) ) × 100
addiction      = gain( w(n_accumbens·0.55, motor·0.30, amygdala·0.15) ) × 100
overall        = w(attn/100·0.25, eng/100·0.25, (100-load)/100·0.15,
                   (valence+1)/2·0.10, mem/100·0.15, addict/100·0.10) × 100
```

Engagement and addiction lean heavily on motor cortex because it's the cleanest arousal proxy (separates rage from sadness — the amygdala fires for both).

## DB (SQLAlchemy async)

- `analyses`: id (UUID PK), media_type, brain_regions/metrics/timeline (JSON Text), processing_time_ms, created_at (UTC).
- `feedback`: id, analysis_id (indexed), rating (up/down), note, created_at.
- Timeline is nullable (video only).

## Frontend

**Next.js 16.2.3 + React 19.** Stack: `@react-three/fiber` 9.6, `@react-three/drei` 10.7, `@react-three/postprocessing` 3.0, `three` 0.183, `recharts` 3.8, `zustand` 5.0, `react-dropzone` 15, `tailwindcss` 4.

### Routes

| Route | |
|---|---|
| `/` | Upload (DualDropZone) |
| `/analyze` | Single analysis (query params) |
| `/analyze/[compareId]` | A/B compare |
| `/history` | Paginated HistoryCard list |

### Key components

- `BrainViewer.tsx` — R3F canvas, loads `public/brain/cortex.glb`, colors by region activation.
- `MetricsRadarChart.tsx` — Recharts, 6 axes (cog_load inverted, valence normalised).
- `DualDropZone.tsx` — react-dropzone → `analyzeStream()` → SSE via `sse-client.ts`.
- `EmotionalJourneyChart.tsx` — Recharts LineChart from timeline (video only).
- Zustand stores: `analysis-store`, `history-store`.
- Hooks: `useSingleAnalysis`, `useDualAnalysis`.

### API client (`lib/api-client.ts`)

Generic `fetchJson<T>` → `ApiResult<T>` = `{ok:true, data} | {ok:false, error}`.

```ts
analyzeStream(file, mediaType)          // POST /analyze/stream
getAnalysis(id) / getHistory(limit,offset) / getHealth() / getModels()
submitFeedback(id, 'up'|'down', note?)  // POST /feedback/{id}
```

## Build order (from scratch)

1. Backend: `base.py` → `regions.py` → `mapper.py` → `scorer.py` → `tribe_v2.py` → `registry.py` → `orchestrator.py` → API routes
2. Frontend: `types/api.ts` → `lib/api-client.ts` → stores → hooks → components (brain → metrics → upload → compare → timeline)
3. Drop weights in `model_weights/tribe_v2/` (the stub works without them)
4. `public/brain/cortex.glb` is a pre-built fsaverage5 mesh
