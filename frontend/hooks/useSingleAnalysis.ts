'use client';
import { useCallback, useRef, useState } from 'react';
import type { AnalysisResult, SSEStage } from '@/types/api';
import { analyzeStream, getAnalysis } from '@/lib/api-client';
import { streamProgress } from '@/lib/sse-client';
import { detectMediaType } from '@/lib/constants';

export interface UseSingleAnalysis {
  stage: SSEStage | 'idle';
  result: AnalysisResult | null;
  error: string | null;
  analysisId: string | null;
  run: (file: File, mediaType?: string) => Promise<void>;
  reset: () => void;
}

export function useSingleAnalysis(): UseSingleAnalysis {
  const [stage, setStage] = useState<SSEStage | 'idle'>('idle');
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [analysisId, setAnalysisId] = useState<string | null>(null);
  const cancelRef = useRef<(() => void) | null>(null);

  const reset = useCallback(() => {
    cancelRef.current?.();
    cancelRef.current = null;
    setStage('idle');
    setResult(null);
    setError(null);
    setAnalysisId(null);
  }, []);

  const run = useCallback(async (file: File, mediaType?: string) => {
    reset();
    const mt = mediaType ?? detectMediaType(file);
    setStage('preprocessing');
    const init = await analyzeStream(file, mt);
    if (!init.ok) {
      setError(init.error.detail);
      setStage('error');
      return;
    }
    setAnalysisId(init.data.analysis_id);
    cancelRef.current = streamProgress(init.data.analysis_id, {
      onEvent: (ev) => setStage(ev.stage),
      onDone: async () => {
        const r = await getAnalysis(init.data.analysis_id);
        if (r.ok) {
          setResult(r.data);
          setStage('done');
        } else {
          setError(r.error.detail);
          setStage('error');
        }
      },
      onError: (e) => {
        setError(e);
        setStage('error');
      },
    });
  }, [reset]);

  return { stage, result, error, analysisId, run, reset };
}
