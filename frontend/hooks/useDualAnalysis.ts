'use client';
import { useCallback, useEffect, useState } from 'react';
import type { AnalysisResult, SSEStage, UXMetrics } from '@/types/api';
import { useSingleAnalysis } from './useSingleAnalysis';

export interface UseDualAnalysis {
  a: ReturnType<typeof useSingleAnalysis>;
  b: ReturnType<typeof useSingleAnalysis>;
  delta: UXMetrics | null;
  run: (fileA: File, fileB: File, mtA?: string, mtB?: string) => Promise<void>;
  reset: () => void;
}

function computeDelta(a: AnalysisResult, b: AnalysisResult): UXMetrics {
  const ma = a.metrics;
  const mb = b.metrics;
  return {
    attention_score: mb.attention_score - ma.attention_score,
    engagement_score: mb.engagement_score - ma.engagement_score,
    cognitive_load: mb.cognitive_load - ma.cognitive_load,
    emotional_valence: mb.emotional_valence - ma.emotional_valence,
    memorability_score: mb.memorability_score - ma.memorability_score,
    addiction_score: mb.addiction_score - ma.addiction_score,
    overall_neuro_score: mb.overall_neuro_score - ma.overall_neuro_score,
  };
}

export function useDualAnalysis(): UseDualAnalysis {
  const a = useSingleAnalysis();
  const b = useSingleAnalysis();
  const [delta, setDelta] = useState<UXMetrics | null>(null);

  const run = useCallback(async (fileA: File, fileB: File, mtA?: string, mtB?: string) => {
    setDelta(null);
    await Promise.all([a.run(fileA, mtA), b.run(fileB, mtB)]);
  }, [a, b]);

  const reset = useCallback(() => {
    a.reset();
    b.reset();
    setDelta(null);
  }, [a, b]);

  useEffect(() => {
    if (a.result && b.result) {
      setDelta(computeDelta(a.result, b.result));
    }
  }, [a.result, b.result]);

  return { a, b, delta, run, reset };
}

export type { SSEStage };
