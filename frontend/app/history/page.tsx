'use client';
import { useEffect } from 'react';
import HistoryCard from '@/components/history/HistoryCard';
import { useHistoryStore } from '@/store/history-store';

export default function HistoryPage() {
  const { items, loading, error, load } = useHistoryStore();

  useEffect(() => {
    load();
  }, [load]);

  return (
    <div className="mx-auto max-w-4xl space-y-4">
      <header>
        <h1 className="text-2xl font-bold text-white">History</h1>
        <p className="text-sm text-slate-400">Past analyses</p>
      </header>
      {loading && <div className="text-slate-400">Loading…</div>}
      {error && <div className="text-rose-400">Error: {error}</div>}
      {!loading && !items.length && (
        <div className="text-slate-500">No analyses yet. Upload on the home page.</div>
      )}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {items.map((i) => (
          <HistoryCard key={i.id} item={i} />
        ))}
      </div>
    </div>
  );
}
