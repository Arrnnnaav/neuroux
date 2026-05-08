'use client';
import type { SSEStage } from '@/types/api';
import { STAGE_LABELS } from '@/lib/constants';

interface Props {
  stage: SSEStage | 'idle';
  error?: string | null;
  label?: string;
}

const STAGES: SSEStage[] = ['preprocessing', 'loading_model', 'embedding', 'mapping', 'scoring', 'done'];

export default function DualProgressTracker({ stage, error, label }: Props) {
  const idx = STAGES.indexOf(stage as SSEStage);
  const pct = stage === 'done' ? 100 : ((idx + 1) / STAGES.length) * 100;

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
      {label && <div className="mb-2 text-xs uppercase text-slate-400">{label}</div>}
      <div className="flex items-center justify-between text-sm">
        <span className="text-slate-200">
          {error ? `Error: ${error}` : STAGE_LABELS[stage] ?? 'Idle'}
        </span>
        <span className="text-slate-400">{Math.round(Math.max(0, pct))}%</span>
      </div>
      <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full transition-all ${
            error ? 'bg-rose-500' : 'bg-gradient-to-r from-indigo-500 to-cyan-400'
          }`}
          style={{ width: `${Math.max(0, pct)}%` }}
        />
      </div>
      <div className="mt-2 flex justify-between text-xs text-slate-500">
        {STAGES.map((s, i) => (
          <span key={s} className={i <= idx ? 'text-indigo-400' : ''}>
            {s}
          </span>
        ))}
      </div>
    </div>
  );
}
