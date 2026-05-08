import { getAnalysis } from '@/lib/api-client';
import SingleResultClient from './SingleResultClient';

interface PageProps {
  params: Promise<{ compareId: string }>;
}

export default async function CompareIdPage({ params }: PageProps) {
  const { compareId } = await params;
  const res = await getAnalysis(compareId);
  if (!res.ok) {
    return (
      <div className="text-rose-400">
        Failed to load analysis {compareId}: {res.error.detail}
      </div>
    );
  }
  return <SingleResultClient result={res.data} />;
}
