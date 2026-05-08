'use client';
import { Suspense, useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Stars } from '@react-three/drei';
import type { BrainRegion } from '@/types/api';
import BrainRegionSphere from './BrainRegionSphere';
import BrainConnections from './BrainConnections';

interface Props {
  regions: BrainRegion[];
  height?: number;
}

function computePositions(regions: BrainRegion[]): Record<string, [number, number, number]> {
  const fixed: Record<string, [number, number, number]> = {
    visual_cortex: [0, -0.2, -1.4],
    prefrontal_cortex: [0, 0.5, 1.3],
    amygdala: [-0.5, -0.5, 0.2],
    anterior_cingulate: [0, 0.6, 0.3],
    motor_cortex: [0, 0.9, 0.1],
    hippocampus: [-0.6, -0.4, -0.3],
    nucleus_accumbens: [0.3, -0.3, 0.6],
    insula: [0.7, 0.1, 0.3],
    temporal_lobe: [-1.2, -0.3, 0],
    parietal_lobe: [0, 0.8, -0.5],
    broca_area: [1.0, 0.3, 0.8],
    wernicke_area: [-1.1, 0.2, -0.3],
  };
  const out: Record<string, [number, number, number]> = {};
  regions.forEach((r) => {
    out[r.id] = fixed[r.id] ?? [0, 0, 0];
  });
  return out;
}

export default function BrainViewer({ regions, height = 480 }: Props) {
  const positions = useMemo(() => computePositions(regions), [regions]);

  return (
    <div
      className="w-full rounded-lg bg-gradient-to-br from-slate-950 to-indigo-950"
      style={{ height }}
    >
      <Canvas camera={{ position: [0, 0, 4], fov: 45 }}>
        <ambientLight intensity={0.4} />
        <pointLight position={[5, 5, 5]} intensity={1.2} />
        <pointLight position={[-5, -5, -5]} intensity={0.6} color="#6366f1" />
        <Suspense fallback={null}>
          <Stars radius={50} depth={20} count={1500} factor={3} fade />
          <BrainConnections regions={regions} positions={positions} />
          {regions.map((r) => (
            <BrainRegionSphere key={r.id} region={r} position={positions[r.id]} />
          ))}
        </Suspense>
        <OrbitControls enablePan={false} enableZoom autoRotate autoRotateSpeed={0.5} />
      </Canvas>
    </div>
  );
}
