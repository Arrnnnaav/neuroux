'use client';
import { useState } from 'react';
import { Html } from '@react-three/drei';
import type { BrainRegion } from '@/types/api';
import { REGION_COLORS } from '@/lib/constants';

interface Props {
  region: BrainRegion;
  position: [number, number, number];
}

export default function BrainRegionSphere({ region, position }: Props) {
  const [hover, setHover] = useState(false);
  const color = REGION_COLORS[region.id] ?? '#ffffff';
  const size = 0.18 + region.activation * 0.22;
  return (
    <mesh
      position={position}
      onPointerOver={() => setHover(true)}
      onPointerOut={() => setHover(false)}
    >
      <sphereGeometry args={[size, 24, 24]} />
      <meshStandardMaterial
        color={color}
        emissive={color}
        emissiveIntensity={0.4 + region.activation * 1.2}
        transparent
        opacity={0.9}
      />
      {hover && (
        <Html center distanceFactor={8} style={{ pointerEvents: 'none' }}>
          <div className="rounded bg-black/80 px-2 py-1 text-xs text-white whitespace-nowrap">
            {region.label}: {(region.activation * 100).toFixed(0)}%
          </div>
        </Html>
      )}
    </mesh>
  );
}
