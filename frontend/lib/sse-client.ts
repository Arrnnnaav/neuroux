import type { SSEProgressEvent } from '@/types/api';
import { API_BASE_URL } from './constants';

export interface SSEHandlers {
  onEvent?: (e: SSEProgressEvent) => void;
  onDone?: (e: SSEProgressEvent) => void;
  onError?: (err: string) => void;
}

export function streamProgress(analysisId: string, handlers: SSEHandlers): () => void {
  const url = `${API_BASE_URL}/api/v1/analyze/${analysisId}/events`;
  const es = new EventSource(url);

  const handle = (ev: MessageEvent) => {
    try {
      const data = JSON.parse(ev.data) as SSEProgressEvent;
      handlers.onEvent?.(data);
      if (data.stage === 'done') {
        handlers.onDone?.(data);
        es.close();
      }
      if (data.stage === 'error' || data.stage === 'timeout') {
        handlers.onError?.(data.detail ?? data.stage);
        es.close();
      }
    } catch {
      // ignore malformed
    }
  };

  es.addEventListener('progress', handle as EventListener);
  es.onmessage = handle;

  es.onerror = () => {
    handlers.onError?.('stream error');
    es.close();
  };

  return () => es.close();
}
