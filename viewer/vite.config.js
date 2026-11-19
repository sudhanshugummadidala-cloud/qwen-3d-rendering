import { defineConfig } from 'vite';

// Base is relative so the built bundle works on GitHub Pages sub-paths and
// when served by the local FastAPI server at http://localhost:3000 alike.
export default defineConfig({
  base: './',
  server: {
    port: 3000,
    proxy: {
      // During `npm run dev`, proxy API + scene assets to the engine server.
      '/api': 'http://127.0.0.1:8123',
      '/scenes': 'http://127.0.0.1:8123',
    },
  },
  build: {
    target: 'es2020',
    chunkSizeWarningLimit: 2048,
    rollupOptions: {
      output: { manualChunks: { three: ['three'], gsplat: ['@mkkellogg/gaussian-splats-3d'] } },
    },
  },
});
