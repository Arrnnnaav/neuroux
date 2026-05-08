export type MediaType = 'video' | 'audio' | 'text';

export interface BrainRegion {
  id: string;
  label: string;
  activation: number;
  dominant_modality: string;
  description: string;
}

export interface UXMetrics {
  attention_score: number;
  engagement_score: number;
  cognitive_load: number;
  emotional_valence: number;
  memorability_score: number;
  addiction_score: number;
  overall_neuro_score: number;
}

export interface TimelinePoint {
  timestamp_s: number;
  attention: number;
  engagement: number;
  emotional_valence: number;
}

export interface AnalysisResult {
  id: string;
  media_type: MediaType;
  brain_regions: BrainRegion[];
  metrics: UXMetrics;
  timeline: TimelinePoint[] | null;
  processing_time_ms: number;
  created_at: string;
}

export interface CompareResult {
  result_a: AnalysisResult;
  result_b: AnalysisResult;
  delta: UXMetrics;
}

export interface DualAnalysisResult {
  a: AnalysisResult;
  b: AnalysisResult;
  delta: UXMetrics;
}

export interface BatchJob {
  job_id: string;
  status: 'queued' | 'processing' | 'done' | 'partial' | 'failed';
  analysis_ids: string[];
  errors: BatchError[];
}

export interface BatchError {
  filename: string;
  detail: string;
}

export interface FeedbackResponse {
  id: string;
  analysis_id: string;
  rating: string;
  message: string;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_backend: string;
  model_state: string;
  runtime_mode: string;
  runtime_device?: string | null;
  gpu_available?: boolean | null;
  gpu_name?: string | null;
  gpu_vram_gb?: number | null;
  safe_mode?: boolean | null;
  model_error?: string | null;
  is_stub?: boolean;
  version: string;
}

export interface ModelInfo {
  name: string;
  version: string;
  modalities: string[];
  loaded: boolean;
  state: string;
}

export type SSEStage =
  | 'preprocessing'
  | 'loading_model'
  | 'embedding'
  | 'mapping'
  | 'scoring'
  | 'done'
  | 'error'
  | 'timeout';

export interface SSEProgressEvent {
  stage: SSEStage;
  id?: string;
  detail?: string;
}

export interface ApiError {
  status: number;
  detail: string;
}

export type ApiResult<T> = { ok: true; data: T } | { ok: false; error: ApiError };

export interface AnalyzeStreamInit {
  analysis_id: string;
  stream_url: string;
}
