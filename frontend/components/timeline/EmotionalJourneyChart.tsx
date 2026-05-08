'use client';
import {
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  CartesianGrid,
  Legend,
} from 'recharts';
import type { TimelinePoint } from '@/types/api';

interface Props {
  timeline: TimelinePoint[];
}

export default function EmotionalJourneyChart({ timeline }: Props) {
  if (!timeline?.length) return null;
  const data = timeline.map((t) => ({
    t: t.timestamp_s,
    Attention: t.attention,
    Engagement: t.engagement,
    Valence: ((t.emotional_valence + 1) / 2) * 100,
  }));

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-5">
      <h3 className="mb-3 text-sm font-semibold uppercase text-slate-300">
        Emotional Journey
      </h3>
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data}>
          <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
          <XAxis dataKey="t" stroke="#94a3b8" label={{ value: 's', position: 'insideBottomRight', fill: '#94a3b8' }} />
          <YAxis stroke="#94a3b8" domain={[0, 100]} />
          <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155' }} />
          <Legend />
          <Line type="monotone" dataKey="Attention" stroke="#4cc9f0" dot={false} strokeWidth={2} />
          <Line type="monotone" dataKey="Engagement" stroke="#f72585" dot={false} strokeWidth={2} />
          <Line type="monotone" dataKey="Valence" stroke="#ffd166" dot={false} strokeWidth={2} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
