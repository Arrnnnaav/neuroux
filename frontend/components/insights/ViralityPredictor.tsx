'use client';
import type { UXMetrics } from '@/types/api';

interface Props {
  metrics: UXMetrics;
}

function virality(m: UXMetrics): number {
  const v =
    m.addiction_score * 0.35 +
    m.engagement_score * 0.25 +
    m.memorability_score * 0.2 +
    ((m.emotional_valence + 1) / 2) * 100 * 0.1 +
    m.attention_score * 0.1;
  return Math.max(0, Math.min(100, v));
}

export default function ViralityPredictor({ metrics }: Props) {
  const v = virality(metrics);
  const tier = v >= 75 ? 'High' : v >= 50 ? 'Medium' : 'Low';
  const color = v >= 75 ? 'text-emerald-400' : v >= 50 ? 'text-amber-300' : 'text-rose-400';
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-5">
      <h3 className="text-sm font-semibold uppercase text-slate-300">Virality Prediction</h3>
      <div className="mt-3 flex items-end gap-3">
        <div className={`text-5xl font-bold ${color}`}>{Math.round(v)}</div>
        <div className="pb-2 text-slate-400">/ 100 · {tier} potential</div>
      </div>
      <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className="h-full bg-gradient-to-r from-indigo-500 to-pink-500"
          style={{ width: `${v}%` }}
        />
      </div>
    </div>
  );
}
