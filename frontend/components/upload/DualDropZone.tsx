'use client';
import { useCallback, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import { ACCEPTED_MIME, MAX_UPLOAD_MB, detectMediaType } from '@/lib/constants';

interface Props {
  label: string;
  onFile: (file: File, mediaType: string) => void;
  disabled?: boolean;
  fileName?: string | null;
}

export default function DualDropZone({ label, onFile, disabled, fileName }: Props) {
  const [error, setError] = useState<string | null>(null);

  const onDrop = useCallback(
    (files: File[]) => {
      setError(null);
      const f = files[0];
      if (!f) return;
      if (f.size > MAX_UPLOAD_MB * 1024 * 1024) {
        setError(`File too large (max ${MAX_UPLOAD_MB}MB)`);
        return;
      }
      onFile(f, detectMediaType(f));
    },
    [onFile],
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: ACCEPTED_MIME,
    multiple: false,
    disabled,
  });

  return (
    <div
      {...getRootProps()}
      className={`flex h-48 cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-6 text-center transition ${
        isDragActive
          ? 'border-indigo-400 bg-indigo-900/30'
          : 'border-slate-700 bg-slate-900/40 hover:border-indigo-500'
      } ${disabled ? 'opacity-50' : ''}`}
    >
      <input {...getInputProps()} />
      <div className="text-sm font-semibold uppercase tracking-wide text-slate-400">
        {label}
      </div>
      {fileName ? (
        <div className="mt-2 text-emerald-400">{fileName}</div>
      ) : (
        <>
          <div className="mt-2 text-slate-200">
            {isDragActive ? 'Drop here' : 'Drop file or click to upload'}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Video · Audio · Text (max {MAX_UPLOAD_MB}MB)
          </div>
        </>
      )}
      {error && <div className="mt-2 text-xs text-rose-400">{error}</div>}
    </div>
  );
}
