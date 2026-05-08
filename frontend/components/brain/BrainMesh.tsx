'use client';
import { useMemo } from 'react';
import * as THREE from 'three';
import type { BrainRegion } from '@/types/api';
import { REGION_COLORS } from '@/lib/constants';

interface Props {
  regions: BrainRegion[];
}

export default function BrainMesh({ regions }: Props) {
  const group = useMemo(() => {
    const g = new THREE.Group();
    const count = regions.length || 12;
    regions.forEach((r, i) => {
      const theta = (i / count) * Math.PI * 2;
      const phi = (i % 3) * 0.6 - 0.6;
      const radius = 1.2;
      const x = Math.cos(theta) * Math.cos(phi) * radius;
      const y = Math.sin(phi) * radius;
      const z = Math.sin(theta) * Math.cos(phi) * radius;
      const color = REGION_COLORS[r.id] ?? '#ffffff';
      const intensity = 0.3 + r.activation * 1.5;
      const geom = new THREE.SphereGeometry(0.28 + r.activation * 0.15, 24, 24);
      const mat = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: intensity,
        roughness: 0.3,
        metalness: 0.1,
        transparent: true,
        opacity: 0.85,
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.set(x, y, z);
      mesh.userData = { regionId: r.id, label: r.label };
      g.add(mesh);
    });
    return g;
  }, [regions]);

  return <primitive object={group} />;
}
