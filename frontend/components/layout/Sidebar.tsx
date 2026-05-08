'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';

const NAV = [
  { href: '/', label: 'Upload' },
  { href: '/analyze', label: 'Analyze' },
  { href: '/history', label: 'History' },
];

export default function Sidebar() {
  const pathname = usePathname();
  return (
    <aside className="flex h-screen w-56 shrink-0 flex-col border-r border-slate-800 bg-slate-950 p-5">
      <div className="mb-8">
        <div className="text-lg font-bold text-indigo-400">NeuroUX</div>
        <div className="text-xs text-slate-500">Brain-encoded UX analytics</div>
      </div>
      <nav className="space-y-1">
        {NAV.map((n) => {
          const active = pathname === n.href || pathname.startsWith(n.href + '/');
          return (
            <Link
              key={n.href}
              href={n.href}
              className={`block rounded px-3 py-2 text-sm transition ${
                active
                  ? 'bg-indigo-600 text-white'
                  : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              {n.label}
            </Link>
          );
        })}
      </nav>
      <div className="mt-auto text-xs text-slate-600">TRIBE v2 · Destrieux atlas</div>
    </aside>
  );
}
