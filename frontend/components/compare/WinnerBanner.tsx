'use client';
import type { UXMetrics } from '@/types/api';

interface Props {
  delta: UXMetrics;
}

export default function WinnerBanner({ delta }: Props) {
  const d = delta.overall_neuro_score;
  const tie = Math.abs(d) < 1.5;
  const winner = tie ? 'Tie' : d > 0 ? 'B' : 'A';
  const magnitude = Math.abs(d);
  const color = tie ? 'from-slate-700 to-slate-800' : d > 0 ? 'from-pink-700 to-rose-800' : 'from-indigo-700 to-cyan-800';

  return (
    <div
      className={`rounded-lg bg-gradient-to-r ${color} p-5 text-white shadow-lg`}
    >
      <div className="text-xs uppercase tracking-wider text-white/70">Winner</div>
      <div className="mt-1 flex items-baseline gap-3">
        <span className="text-4xl font-bold">{winner}</span>
        {!tie && (
          <span className="text-lg text-white/90">
            +{magnitude.toFixed(1)} overall neuro score
          </span>
        )}
      </div>
    </div>
  );
}
