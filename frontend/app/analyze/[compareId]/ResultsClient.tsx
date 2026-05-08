'use client';
import dynamic from 'next/dynamic';
import type { CompareResult } from '@/types/api';
import WinnerBanner from '@/components/compare/WinnerBanner';
import DualMetricsPanel from '@/components/compare/DualMetricsPanel';
import MetricsRadarChart from '@/components/metrics/MetricsRadarChart';

const DualBrainPanel = dynamic(() => import('@/components/compare/DualBrainPanel'), {
  ssr: false,
});

interface Props {
  data: CompareResult;
}

export default function ResultsClient({ data }: Props) {
  return (
    <div className="space-y-6">
      <WinnerBanner delta={data.delta} />
      <DualBrainPanel a={data.result_a} b={data.result_b} />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <MetricsRadarChart
          metrics={data.result_a.metrics}
          compareMetrics={data.result_b.metrics}
          labelA="A"
          labelB="B"
        />
        <DualMetricsPanel delta={data.delta} />
      </div>
    </div>
  );
}
