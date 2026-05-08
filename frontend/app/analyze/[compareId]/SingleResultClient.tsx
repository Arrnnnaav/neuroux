'use client';
import dynamic from 'next/dynamic';
import type { AnalysisResult } from '@/types/api';
import ScoreCards from '@/components/metrics/ScoreCards';
import OverallScoreRing from '@/components/metrics/OverallScoreRing';
import MetricsRadarChart from '@/components/metrics/MetricsRadarChart';
import EmotionalJourneyChart from '@/components/timeline/EmotionalJourneyChart';
import ViralityPredictor from '@/components/insights/ViralityPredictor';
import ActionBar from '@/components/actions/ActionBar';

const BrainViewer = dynamic(() => import('@/components/brain/BrainViewer'), { ssr: false });

interface Props {
  result: AnalysisResult;
}

export default function SingleResultClient({ result }: Props) {
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-white">Analysis {result.id.slice(0, 8)}</h1>
        <p className="text-sm text-slate-400">
          {result.media_type} · {new Date(result.created_at).toLocaleString()} ·{' '}
          {result.processing_time_ms} ms
        </p>
      </header>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <BrainViewer regions={result.brain_regions} height={460} />
        </div>
        <div className="flex items-center justify-center rounded-lg border border-slate-800 bg-slate-900/60 p-4">
          <OverallScoreRing score={result.metrics.overall_neuro_score} />
        </div>
      </div>
      <ScoreCards metrics={result.metrics} />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
          <MetricsRadarChart metrics={result.metrics} />
        </div>
        <ViralityPredictor metrics={result.metrics} />
      </div>
      {result.timeline && result.timeline.length > 0 && (
        <EmotionalJourneyChart timeline={result.timeline} />
      )}
      <ActionBar analysisId={result.id} />
    </div>
  );
}
