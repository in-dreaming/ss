import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import type { IncomingMessage, ServerResponse } from 'node:http';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin, type ViteDevServer } from 'vite';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)));
const PORT = Number(process.env.P2_PORT ?? '5189');

const MIME: Readonly<Record<string, string>> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.gltf': 'model/gltf+json',
  '.glb': 'model/gltf-binary',
  '.bin': 'application/octet-stream',
  '.ktx2': 'image/ktx2',
  '.hdr': 'image/vnd.radiance',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.mp4': 'video/mp4',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
};

/** gitignored cooked assets + reports must be streamed from the project root. */
const STATIC_PREFIXES: readonly string[] = [
  '/assets/',
  '/scenes/',
  '/environments/',
  '/reports/',
  '/tools/p2/',
];

async function serveStaticFile(
  req: IncomingMessage,
  res: ServerResponse,
  next: () => void,
): Promise<void> {
  const pathname = new URL(req.url ?? '/', 'http://127.0.0.1').pathname;
  if (!STATIC_PREFIXES.some((prefix) => pathname.startsWith(prefix))) {
    next();
    return;
  }
  const relative = decodeURIComponent(pathname);
  const file = path.resolve(ROOT, `.${relative}`);
  // Path-traversal guard: never escape the project root (preview/server.mjs).
  if (file !== ROOT && !file.startsWith(`${ROOT}${path.sep}`)) {
    res.writeHead(403);
    res.end('forbidden');
    return;
  }
  try {
    const info = await stat(file);
    if (!info.isFile()) throw new Error('not a file');
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream',
      'Content-Length': info.size,
      'Cache-Control': 'no-store',
    });
    // Streaming keeps multi-GB .bin files out of Node's readFile limit.
    createReadStream(file).pipe(res);
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end(`404 ${relative}`);
  }
}

function staticAssetsPlugin(): Plugin {
  return {
    name: 'p2-static-assets',
    configureServer(server: ViteDevServer) {
      // Registered before Vite's internal middlewares, so cooked assets are
      // served verbatim instead of being transformed or SPA-fallbacked.
      server.middlewares.use(serveStaticFile);
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), staticAssetsPlugin()],
  server: {
    port: PORT,
    strictPort: true,
    host: '127.0.0.1',
  },
});
