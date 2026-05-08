'use client';
import { useMemo } from 'react';
import * as THREE from 'three';
import type { BrainRegion } from '@/types/api';

interface Props {
  regions: BrainRegion[];
  positions: Record<string, [number, number, number]>;
}

const LINKS: Array<[string, string]> = [
  ['visual_cortex', 'prefrontal_cortex'],
  ['prefrontal_cortex', 'anterior_cingulate'],
  ['amygdala', 'hippocampus'],
  ['nucleus_accumbens', 'amygdala'],
  ['broca_area', 'wernicke_area'],
  ['motor_cortex', 'parietal_lobe'],
  ['insula', 'anterior_cingulate'],
  ['temporal_lobe', 'wernicke_area'],
];

export default function BrainConnections({ regions, positions }: Props) {
  const group = useMemo(() => {
    const g = new THREE.Group();
    const byId = Object.fromEntries(regions.map((r) => [r.id, r]));
    LINKS.forEach(([a, b]) => {
      const pa = positions[a];
      const pb = positions[b];
      if (!pa || !pb) return;
      const ra = byId[a];
      const rb = byId[b];
      if (!ra || !rb) return;
      const strength = (ra.activation + rb.activation) / 2;
      const geom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(...pa),
        new THREE.Vector3(...pb),
      ]);
      const mat = new THREE.LineBasicMaterial({
        color: new THREE.Color().setHSL(0.6 - strength * 0.4, 1, 0.5),
        transparent: true,
        opacity: 0.3 + strength * 0.5,
      });
      g.add(new THREE.Line(geom, mat));
    });
    return g;
  }, [regions, positions]);

  return <primitive object={group} />;
}
