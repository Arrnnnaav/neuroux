'use client';

interface Props {
  label: string;
  delta: number;
  unit?: string;
  invertGood?: boolean;
}

export default function DeltaBar({ label, delta, unit = '%', invertGood }: Props) {
  const good = invertGood ? delta < 0 : delta > 0;
  const neutral = Math.abs(delta) < 0.5;
  const color = neutral
    ? 'text-slate-400'
    : good
      ? 'text-emerald-400'
      : 'text-rose-400';
  const width = Math.min(100, Math.abs(delta));

  return (
    <div className="flex items-center gap-3">
      <div className="w-32 text-sm text-slate-300">{label}</div>
      <div className="relative h-3 flex-1 overflow-hidden rounded-full bg-slate-800">
        <div
          className={`absolute top-0 h-full ${good ? 'bg-emerald-500' : 'bg-rose-500'}`}
          style={{
            width: `${width}%`,
            left: delta < 0 ? `${50 - width / 2}%` : '50%',
          }}
        />
        <div className="absolute left-1/2 top-0 h-full w-px bg-slate-600" />
      </div>
      <div className={`w-16 text-right text-sm font-semibold ${color}`}>
        {delta > 0 ? '+' : ''}
        {delta.toFixed(1)}
        {unit}
      </div>
    </div>
  );
}
