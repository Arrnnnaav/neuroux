'use client';
import { useState } from 'react';
import { submitFeedback } from '@/lib/api-client';

interface Props {
  analysisId: string;
}

export default function ActionBar({ analysisId }: Props) {
  const [sent, setSent] = useState<'up' | 'down' | null>(null);

  async function rate(r: 'up' | 'down') {
    setSent(r);
    await submitFeedback(analysisId, r);
  }

  return (
    <div className="flex flex-wrap items-center gap-3">
      <button
        onClick={() => rate('up')}
        disabled={sent !== null}
        className={`rounded-md border px-3 py-2 text-sm ${
          sent === 'up'
            ? 'border-emerald-500 bg-emerald-600 text-white'
            : 'border-slate-700 text-slate-200 hover:bg-slate-800'
        }`}
      >
        👍 Helpful
      </button>
      <button
        onClick={() => rate('down')}
        disabled={sent !== null}
        className={`rounded-md border px-3 py-2 text-sm ${
          sent === 'down'
            ? 'border-rose-500 bg-rose-600 text-white'
            : 'border-slate-700 text-slate-200 hover:bg-slate-800'
        }`}
      >
        👎 Off
      </button>
      {sent && <span className="text-xs text-slate-400">Feedback recorded</span>}
    </div>
  );
}
