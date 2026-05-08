'use client';
import { Suspense, useEffect, useRef } from 'react';
import dynamic from 'next/dynamic';
import { useRouter, useSearchParams } from 'next/navigation';
import { useSingleAnalysis } from '@/hooks/useSingleAnalysis';
import { useDualAnalysis } from '@/hooks/useDualAnalysis';
import DualProgressTracker from '@/components/upload/DualProgressTracker';
import ScoreCards from '@/components/metrics/ScoreCards';
import OverallScoreRing from '@/components/metrics/OverallScoreRing';
import MetricsRadarChart from '@/components/metrics/MetricsRadarChart';
import EmotionalJourneyChart from '@/components/timeline/EmotionalJourneyChart';
import ViralityPredictor from '@/components/insights/ViralityPredictor';
import ActionBar from '@/components/actions/ActionBar';
import WinnerBanner from '@/components/compare/WinnerBanner';
import DualMetricsPanel from '@/components/compare/DualMetricsPanel';
import DualBrainPanel from '@/components/compare/DualBrainPanel';

const BrainViewer = dynamic(() => import('@/components/brain/BrainViewer'), { ssr: false });

interface PendingFiles {
  a: { file: File; media: string } | null;
  b: { file: File; media: string } | null;
}

function getPending(): PendingFiles | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as { __neuroUx_files?: PendingFiles };
  const p = w.__neuroUx_files ?? null;
  if (p) delete w.__neuroUx_files;
  return p;
}

function Inner() {
  const router = useRouter();
  const params = useSearchParams();
  const mode = params.get('mode') === 'compare' ? 'compare' : 'single';
  const single = useSingleAnalysis();
  const dual = useDualAnalysis();
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const pending = getPending();
    if (!pending?.a) {
      router.replace('/');
      return;
    }
    if (mode === 'compare' && pending.b) {
      dual.run(pending.a.file, pending.b.file, pending.a.media, pending.b.media);
    } else {
      single.run(pending.a.file, pending.a.media);
    }
  }, [mode, router, single, dual]);

  if (mode === 'compare') {
    const ready = dual.a.result && dual.b.result && dual.delta;
    return (
      <div className="space-y-6">
        <header>
          <h1 className="text-2xl font-bold text-white">A / B Analysis</h1>
        </header>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <DualProgressTracker stage={dual.a.stage} error={dual.a.error} label="Variant A" />
          <DualProgressTracker stage={dual.b.stage} error={dual.b.error} label="Variant B" />
        </div>
        {ready && dual.a.result && dual.b.result && dual.delta && (
          <>
            <WinnerBanner delta={dual.delta} />
            <DualBrainPanel a={dual.a.result} b={dual.b.result} />
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <MetricsRadarChart
                metrics={dual.a.result.metrics}
                compareMetrics={dual.b.result.metrics}
                labelA="A"
                labelB="B"
              />
              <DualMetricsPanel delta={dual.delta} />
            </div>
          </>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-white">Analysis</h1>
      </header>
      <DualProgressTracker stage={single.stage} error={single.error} />
      {single.result && (
        <>
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="lg:col-span-2">
              <BrainViewer regions={single.result.brain_regions} height={460} />
            </div>
            <div className="flex flex-col items-center justify-center rounded-lg border border-slate-800 bg-slate-900/60 p-4">
              <OverallScoreRing score={single.result.metrics.overall_neuro_score} />
            </div>
          </div>
          <ScoreCards metrics={single.result.metrics} />
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
              <MetricsRadarChart metrics={single.result.metrics} />
            </div>
            <ViralityPredictor metrics={single.result.metrics} />
          </div>
          {single.result.timeline && single.result.timeline.length > 0 && (
            <EmotionalJourneyChart timeline={single.result.timeline} />
          )}
          <ActionBar analysisId={single.result.id} />
        </>
      )}
    </div>
  );
}

export default function AnalyzePage() {
  return (
    <Suspense fallback={<div className="text-slate-400">Loading…</div>}>
      <Inner />
    </Suspense>
  );
}
