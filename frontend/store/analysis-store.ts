import { create } from 'zustand';
import type { AnalysisResult, SSEStage } from '@/types/api';

interface AnalysisState {
  current: AnalysisResult | null;
  stage: SSEStage | 'idle';
  error: string | null;
  setCurrent: (r: AnalysisResult | null) => void;
  setStage: (s: SSEStage | 'idle') => void;
  setError: (e: string | null) => void;
  reset: () => void;
}

export const useAnalysisStore = create<AnalysisState>((set) => ({
  current: null,
  stage: 'idle',
  error: null,
  setCurrent: (r) => set({ current: r }),
  setStage: (s) => set({ stage: s }),
  setError: (e) => set({ error: e }),
  reset: () => set({ current: null, stage: 'idle', error: null }),
}));
