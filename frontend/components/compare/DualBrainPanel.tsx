'use client';
import dynamic from 'next/dynamic';
import type { AnalysisResult } from '@/types/api';

const BrainViewer = dynamic(() => import('../brain/BrainViewer'), { ssr: false });

interface Props {
  a: AnalysisResult;
  b: AnalysisResult;
}

export default function DualBrainPanel({ a, b }: Props) {
  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
      <div>
        <div className="mb-2 text-sm font-semibold text-indigo-300">Variant A</div>
        <BrainViewer regions={a.brain_regions} height={360} />
      </div>
      <div>
        <div className="mb-2 text-sm font-semibold text-pink-300">Variant B</div>
        <BrainViewer regions={b.brain_regions} height={360} />
      </div>
    </div>
  );
}
