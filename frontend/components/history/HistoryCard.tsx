'use client';
import Link from 'next/link';
import type { AnalysisResult } from '@/types/api';

interface Props {
  item: AnalysisResult;
}

export default function HistoryCard({ item }: Props) {
  const score = Math.round(item.metrics.overall_neuro_score);
  const date = new Date(item.created_at).toLocaleString();
  return (
    <Link
      href={`/analyze/${item.id}`}
      className="block rounded-lg border border-slate-800 bg-slate-900/60 p-4 transition hover:border-indigo-500"
    >
      <div className="flex items-center justify-between">
        <div>
          <div className="text-xs uppercase text-slate-500">{item.media_type}</div>
          <div className="mt-1 text-sm text-slate-300">{date}</div>
        </div>
        <div className="text-right">
          <div className="text-xs text-slate-500">Score</div>
          <div className="text-2xl font-bold text-indigo-300">{score}</div>
        </div>
      </div>
    </Link>
  );
}
