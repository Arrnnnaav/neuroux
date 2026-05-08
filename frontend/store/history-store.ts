import { create } from 'zustand';
import type { AnalysisResult } from '@/types/api';
import { getHistory } from '@/lib/api-client';

interface HistoryState {
  items: AnalysisResult[];
  loading: boolean;
  error: string | null;
  load: (limit?: number, offset?: number) => Promise<void>;
}

export const useHistoryStore = create<HistoryState>((set) => ({
  items: [],
  loading: false,
  error: null,
  load: async (limit = 20, offset = 0) => {
    set({ loading: true, error: null });
    const res = await getHistory(limit, offset);
    if (res.ok) set({ items: res.data, loading: false });
    else set({ error: res.error.detail, loading: false });
  },
}));
