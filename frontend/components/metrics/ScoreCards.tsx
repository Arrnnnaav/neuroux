'use client';
import type { UXMetrics } from '@/types/api';

interface Props {
  metrics: UXMetrics;
}

const CARDS: Array<{ key: keyof UXMetrics; label: string; unit: string; invert?: boolean }> = [
  { key: 'attention_score', label: 'Attention', unit: '%' },
  { key: 'engagement_score', label: 'Engagement', unit: '%' },
  { key: 'cognitive_load', label: 'Cognitive Load', unit: '%', invert: true },
  { key: 'memorability_score', label: 'Memorability', unit: '%' },
  { key: 'addiction_score', label: 'Addictiveness', unit: '%' },
  { key: 'emotional_valence', label: 'Valence', unit: '' },
];

function toneColor(v: number, invert: boolean | undefined): string {
  const good = invert ? 100 - v : v;
  if (good >= 70) return 'text-emerald-400';
  if (good >= 45) return 'text-amber-300';
  return 'text-rose-400';
}

export default function ScoreCards({ metrics }: Props) {
  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-3">
      {CARDS.map(({ key, label, unit, invert }) => {
        const raw = metrics[key] as number;
        const display =
          key === 'emotional_valence' ? raw.toFixed(2) : `${Math.round(raw)}${unit}`;
        return (
          <div
            key={key}
            className="rounded-lg border border-slate-800 bg-slate-900/60 p-4"
          >
            <div className="text-xs uppercase tracking-wide text-slate-400">{label}</div>
            <div
              className={`mt-1 text-2xl font-bold ${toneColor(
                key === 'emotional_valence' ? ((raw + 1) / 2) * 100 : raw,
                invert,
              )}`}
            >
              {display}
            </div>
          </div>
        );
      })}
    </div>
  );
}
