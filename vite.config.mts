import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Hosts published through VESPER_EXTRA_ORIGINS (for example a tailnet interface)
// are accepted as request hosts; plain IP hosts are always allowed by Vite.
const extraHosts: string[] = [];
for (const entry of (process.env.VESPER_EXTRA_ORIGINS || '').split(',')) {
  const candidate = entry.trim();
  if (!candidate) continue;
  try {
    extraHosts.push(new URL(candidate).hostname);
  } catch {
    extraHosts.push(candidate);
  }
}

export default defineConfig(({ command }) => ({
  // The packaged Electron app loads the built renderer with loadFile (file://),
  // where an absolute "/assets/..." path resolves to the filesystem root and the
  // app never loads. Emit relative asset paths for production builds; the dev
  // server (http://127.0.0.1:5173) keeps the "/" base.
  base: command === 'build' ? './' : '/',
  root: 'renderer',
  plugins: [react()],
  server: {
    host: process.env.VESPER_WEB_HOST || '127.0.0.1',
    strictPort: true,
    allowedHosts: extraHosts,
    proxy: { '/api': { target: 'http://127.0.0.1:8765', changeOrigin: true } },
  },
  build: { outDir: '../renderer-dist', emptyOutDir: true },
}));