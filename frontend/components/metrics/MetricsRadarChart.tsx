'use client';
import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
  Legend,
  Tooltip,
} from 'recharts';
import type { UXMetrics } from '@/types/api';

interface Props {
  metrics: UXMetrics;
  compareMetrics?: UXMetrics;
  labelA?: string;
  labelB?: string;
}

function toRows(m: UXMetrics) {
  return [
    { axis: 'Attention', v: m.attention_score },
    { axis: 'Engagement', v: m.engagement_score },
    { axis: 'Clarity', v: 100 - m.cognitive_load },
    { axis: 'Memorability', v: m.memorability_score },
    { axis: 'Addictiveness', v: m.addiction_score },
    { axis: 'Valence', v: ((m.emotional_valence + 1) / 2) * 100 },
  ];
}

export default function MetricsRadarChart({
  metrics,
  compareMetrics,
  labelA = 'A',
  labelB = 'B',
}: Props) {
  const rowsA = toRows(metrics);
  const rowsB = compareMetrics ? toRows(compareMetrics) : null;
  const merged = rowsA.map((r, i) => ({
    axis: r.axis,
    [labelA]: r.v,
    ...(rowsB ? { [labelB]: rowsB[i].v } : {}),
  }));

  return (
    <ResponsiveContainer width="100%" height={360}>
      <RadarChart data={merged}>
        <PolarGrid stroke="#334155" />
        <PolarAngleAxis dataKey="axis" stroke="#cbd5e1" />
        <PolarRadiusAxis angle={30} domain={[0, 100]} stroke="#475569" />
        <Radar name={labelA} dataKey={labelA} stroke="#4cc9f0" fill="#4cc9f0" fillOpacity={0.35} />
        {rowsB && (
          <Radar
            name={labelB}
            dataKey={labelB}
            stroke="#f72585"
            fill="#f72585"
            fillOpacity={0.3}
          />
        )}
        <Legend />
        <Tooltip />
      </RadarChart>
    </ResponsiveContainer>
  );
}
