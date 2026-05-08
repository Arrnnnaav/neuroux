'use client';

interface Props {
  score: number;
  size?: number;
  label?: string;
}

export default function OverallScoreRing({ score, size = 160, label = 'Overall' }: Props) {
  const clamped = Math.max(0, Math.min(100, score));
  const r = size / 2 - 10;
  const c = 2 * Math.PI * r;
  const dash = (clamped / 100) * c;
  const hue = 280 - clamped * 1.4;

  return (
    <div className="flex flex-col items-center">
      <svg width={size} height={size}>
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          stroke="#1e293b"
          strokeWidth={10}
          fill="none"
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          stroke={`hsl(${hue}, 85%, 60%)`}
          strokeWidth={10}
          fill="none"
          strokeDasharray={`${dash} ${c}`}
          strokeLinecap="round"
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
        />
        <text
          x="50%"
          y="48%"
          textAnchor="middle"
          fill="white"
          fontSize={size * 0.28}
          fontWeight="bold"
        >
          {Math.round(clamped)}
        </text>
        <text x="50%" y="68%" textAnchor="middle" fill="#94a3b8" fontSize={size * 0.1}>
          {label}
        </text>
      </svg>
    </div>
  );
}
