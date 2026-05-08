import type {
  AnalyzeStreamInit,
  AnalysisResult,
  ApiResult,
  CompareResult,
  FeedbackResponse,
  HealthResponse,
  ModelInfo,
  TimelinePoint,
} from '@/types/api';
import { API_BASE_URL } from './constants';

async function fetchJson<T>(path: string, init?: RequestInit): Promise<ApiResult<T>> {
  try {
    const res = await fetch(`${API_BASE_URL}${path}`, {
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
      ...init,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const j = await res.json();
        detail = j.detail ?? detail;
      } catch {}
      return { ok: false, error: { status: res.status, detail } };
    }
    const data = (await res.json()) as T;
    return { ok: true, data };
  } catch (e) {
    return {
      ok: false,
      error: { status: 0, detail: e instanceof Error ? e.message : 'network error' },
    };
  }
}

export async function analyzeStream(
  file: File,
  mediaType: string,
): Promise<ApiResult<AnalyzeStreamInit>> {
  const form = new FormData();
  form.append('file', file);
  form.append('media_type', mediaType);
  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/analyze/stream`, {
      method: 'POST',
      body: form,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const j = await res.json();
        detail = j.detail ?? detail;
      } catch {}
      return { ok: false, error: { status: res.status, detail } };
    }
    return { ok: true, data: (await res.json()) as AnalyzeStreamInit };
  } catch (e) {
    return {
      ok: false,
      error: { status: 0, detail: e instanceof Error ? e.message : 'network error' },
    };
  }
}

export async function analyzeSingle(
  file: File,
  mediaType: string,
): Promise<ApiResult<AnalysisResult>> {
  const form = new FormData();
  form.append('file', file);
  form.append('media_type', mediaType);
  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/analyze`, {
      method: 'POST',
      body: form,
    });
    if (!res.ok) {
      return { ok: false, error: { status: res.status, detail: res.statusText } };
    }
    const data = (await res.json()) as AnalysisResult;
    return { ok: true, data };
  } catch (e) {
    return {
      ok: false,
      error: { status: 0, detail: e instanceof Error ? e.message : 'network' },
    };
  }
}

export function getAnalysis(id: string): Promise<ApiResult<AnalysisResult>> {
  return fetchJson<AnalysisResult>(`/api/v1/analyze/${id}`);
}

export function getHistory(limit = 20, offset = 0): Promise<ApiResult<AnalysisResult[]>> {
  return fetchJson<AnalysisResult[]>(`/api/v1/history?limit=${limit}&offset=${offset}`);
}

export function submitFeedback(
  analysisId: string,
  rating: 'up' | 'down',
  note?: string,
): Promise<ApiResult<FeedbackResponse>> {
  return fetchJson<FeedbackResponse>(`/api/v1/feedback/${analysisId}`, {
    method: 'POST',
    body: JSON.stringify({ rating, note }),
  });
}

export function getHealth(): Promise<ApiResult<HealthResponse>> {
  return fetchJson<HealthResponse>('/api/v1/health');
}

export function getModels(): Promise<ApiResult<ModelInfo[]>> {
  return fetchJson<ModelInfo[]>('/api/v1/models');
}

export function getTimeline(id: string): Promise<ApiResult<TimelinePoint[]>> {
  return fetchJson<TimelinePoint[]>(`/api/v1/analyze/${id}/timeline`);
}

export async function compareTwo(
  fileA: File,
  fileB: File,
  mediaType: string,
): Promise<ApiResult<CompareResult>> {
  const form = new FormData();
  form.append('file_a', fileA);
  form.append('file_b', fileB);
  form.append('media_type', mediaType);
  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/compare`, { method: 'POST', body: form });
    if (!res.ok) return { ok: false, error: { status: res.status, detail: res.statusText } };
    return { ok: true, data: (await res.json()) as CompareResult };
  } catch (e) {
    return {
      ok: false,
      error: { status: 0, detail: e instanceof Error ? e.message : 'network' },
    };
  }
}
