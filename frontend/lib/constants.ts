export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://localhost:8001';

export const MAX_UPLOAD_MB = 500;

export const ACCEPTED_MIME: Record<string, string[]> = {
  'video/*': ['.mp4', '.mov', '.webm', '.mkv'],
  'audio/*': ['.wav', '.mp3', '.m4a', '.flac'],
  'text/*': ['.txt', '.md'],
};

export const STAGE_LABELS: Record<string, string> = {
  preprocessing: 'Preprocessing input',
  loading_model: 'Preparing brain encoder',
  embedding: 'Running TRIBE v2 brain encoder',
  mapping: 'Mapping cortex to regions',
  scoring: 'Computing UX metrics',
  done: 'Done',
  error: 'Error',
  timeout: 'Timeout',
};

export const REGION_COLORS: Record<string, string> = {
  visual_cortex: '#ff4d6d',
  prefrontal_cortex: '#4cc9f0',
  amygdala: '#f72585',
  anterior_cingulate: '#7209b7',
  motor_cortex: '#3a0ca3',
  hippocampus: '#f77f00',
  nucleus_accumbens: '#ffd166',
  insula: '#06d6a0',
  temporal_lobe: '#118ab2',
  parietal_lobe: '#8338ec',
  broca_area: '#ef476f',
  wernicke_area: '#06a77d',
};

export function detectMediaType(file: File): 'video' | 'audio' | 'text' {
  if (file.type.startsWith('video/')) return 'video';
  if (file.type.startsWith('audio/')) return 'audio';
  if (file.type.startsWith('text/')) return 'text';

  const dot = file.name.lastIndexOf('.');
  const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : '';
  if (ext) {
    if (ACCEPTED_MIME['video/*'].includes(ext)) return 'video';
    if (ACCEPTED_MIME['audio/*'].includes(ext)) return 'audio';
    if (ACCEPTED_MIME['text/*'].includes(ext)) return 'text';
  }
  return 'text';
}

export function fmtPct(v: number): string {
  return `${Math.round(v)}%`;
}
