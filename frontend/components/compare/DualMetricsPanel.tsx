'use client';
import type { UXMetrics } from '@/types/api';
import DeltaBar from './DeltaBar';

interface Props {
  delta: UXMetrics;
}

export default function DualMetricsPanel({ delta }: Props) {
  return (
    <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-900/60 p-5">
      <h3 className="mb-2 text-sm font-semibold uppercase text-slate-300">Delta (B − A)</h3>
      <DeltaBar label="Attention" delta={delta.attention_score} />
      <DeltaBar label="Engagement" delta={delta.engagement_score} />
      <DeltaBar label="Cognitive Load" delta={delta.cognitive_load} invertGood />
      <DeltaBar label="Memorability" delta={delta.memorability_score} />
      <DeltaBar label="Addictiveness" delta={delta.addiction_score} />
      <DeltaBar label="Valence" delta={delta.emotional_valence * 50} unit="" />
      <DeltaBar label="Overall" delta={delta.overall_neuro_score} />
    </div>
  );
}
