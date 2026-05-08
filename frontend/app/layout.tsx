import type { Metadata } from 'next';
import './globals.css';
import Sidebar from '@/components/layout/Sidebar';

export const metadata: Metadata = {
  title: 'NeuroUX — Brain-encoded UX analytics',
  description:
    'Neuroscience-inspired UX analysis powered by Meta AI TRIBE v2 brain encoding.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="flex min-h-screen">
          <Sidebar />
          <main className="flex-1 overflow-y-auto p-6 md:p-10">{children}</main>
        </div>
      </body>
    </html>
  );
}
