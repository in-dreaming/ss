/**
 * Minimal headless harness for the P2 runtime. The React panel is the product
 * UI; this page exists so the RenderGraph + three WebGPU adapter can be
 * verified in isolation with tools/p2/verify-runtime.mjs.
 */
import { DEFAULT_RENDERER_CONFIG, FEATURE_MATRIX_P1 } from '../src/contracts/index.js';
import { createRuntime } from '../src/runtime/createRuntime.js';

const host = document.getElementById('viewport');
if (!host) throw new Error('missing #viewport');

const runtime = createRuntime({
  canvasHost: host,
  featureMatrix: FEATURE_MATRIX_P1,
  initialConfig: DEFAULT_RENDERER_CONFIG,
});
(window as unknown as Record<string, unknown>).__P2_RUNTIME = runtime;
void runtime.start();
