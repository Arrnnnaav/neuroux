'use client';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import DualDropZone from '@/components/upload/DualDropZone';

export default function HomePage() {
  const router = useRouter();
  const [mode, setMode] = useState<'single' | 'compare'>('single');
  const [fileA, setFileA] = useState<File | null>(null);
  const [mediaA, setMediaA] = useState<string | null>(null);
  const [fileB, setFileB] = useState<File | null>(null);
  const [mediaB, setMediaB] = useState<string | null>(null);

  function goAnalyze() {
    if (!fileA || !mediaA) return;
    const params = new URLSearchParams();
    params.set('mode', mode);
    (window as unknown as { __neuroUx_files?: unknown }).__neuroUx_files = {
      a: { file: fileA, media: mediaA },
      b: mode === 'compare' && fileB ? { file: fileB, media: mediaB } : null,
    };
    router.push(`/analyze?${params.toString()}`);
  }

  const ready = fileA && (mode === 'single' || fileB);

  return (
    <div className="mx-auto max-w-5xl">
      <header className="mb-8">
        <h1 className="text-4xl font-bold tracking-tight text-white">
          Understand how brains react to your UX
        </h1>
        <p className="mt-2 text-slate-400">
          Upload video, audio, or text. We run TRIBE v2 brain encoding, map cortical
          activations to 12 regions via Destrieux atlas, and score UX metrics.
        </p>
      </header>

      <div className="mb-4 flex gap-2">
        <button
          onClick={() => setMode('single')}
          className={`rounded-md px-4 py-2 text-sm font-medium ${
            mode === 'single'
              ? 'bg-indigo-600 text-white'
              : 'border border-slate-700 text-slate-300'
          }`}
        >
          Single
        </button>
        <button
          onClick={() => setMode('compare')}
          className={`rounded-md px-4 py-2 text-sm font-medium ${
            mode === 'compare'
              ? 'bg-indigo-600 text-white'
              : 'border border-slate-700 text-slate-300'
          }`}
        >
          A / B Compare
        </button>
      </div>

      <div
        className={`grid gap-4 ${mode === 'compare' ? 'md:grid-cols-2' : ''}`}
      >
        <DualDropZone
          label="Variant A"
          fileName={fileA?.name ?? null}
          onFile={(f, mt) => {
            setFileA(f);
            setMediaA(mt);
          }}
        />
        {mode === 'compare' && (
          <DualDropZone
            label="Variant B"
            fileName={fileB?.name ?? null}
            onFile={(f, mt) => {
              setFileB(f);
              setMediaB(mt);
            }}
          />
        )}
      </div>

      <button
        disabled={!ready}
        onClick={goAnalyze}
        className="mt-6 rounded-md bg-indigo-600 px-6 py-3 font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-40"
      >
        Analyze
      </button>
    </div>
  );
}
