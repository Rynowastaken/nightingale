import path from 'node:path';

import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

const host = process.env.TAURI_DEV_HOST;
const hasHost = typeof host === 'string' && host !== '';

// https://vite.dev/config/
export default defineConfig(async () => ({
  plugins: [react(), tailwindcss()],

  // Vite options tailored for Tauri development and only applied in `tauri dev` or `tauri build`
  //
  // 1. prevent Vite from obscuring rust errors
  clearScreen: false,
  // 2. tauri expects a fixed port, fail if that port is not available
  server: {
    port: 1420,
    strictPort: true,
    host: hasHost ? host : false,
    hmr: hasHost
      ? {
          protocol: 'ws',
          host,
          port: 1421,
        }
      : undefined,
    watch: {
      // 3. tell Vite to ignore watching `src-tauri`
      ignored: ['**/src-tauri/**'],
    },
  },
  build: {
    rollupOptions: {
      output: {
        // Rolldown (Vite 8) only accepts the function form of manualChunks.
        manualChunks(id: string) {
          const chunkByPackage: Record<string, string> = {
            react: 'vendor-react',
            'react-dom': 'vendor-react',
            'react-router': 'vendor-react',
            'radix-ui': 'vendor-radix',
            '@tanstack/react-query': 'vendor-query',
            three: 'vendor-three',
            '@react-three/fiber': 'vendor-three',
            '@dnd-kit/core': 'vendor-dnd',
            '@dnd-kit/sortable': 'vendor-dnd',
            '@dnd-kit/utilities': 'vendor-dnd',
          };
          for (const [pkg, chunk] of Object.entries(chunkByPackage)) {
            if (id.includes(`/node_modules/${pkg}/`)) {
              return chunk;
            }
          }
          return undefined;
        },
      },
    },
  },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
}));
