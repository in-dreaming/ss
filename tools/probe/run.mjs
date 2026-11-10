import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { REPORTS, ROOT, exists, writeJson } from '../cook/util.mjs';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8' };

async function serve() {
  const server = createServer(async (req, res) => {
    const name = (req.url ?? '/').split('?')[0] === '/' ? 'index.html' : (req.url ?? '').slice(1);
    const file = path.join(DIR, name);
    try {
      await stat(file);
      res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] ?? 'application/octet-stream' });
      res.end(await readFile(file));
    } catch {
      res.writeHead(404);
      res.end('not found');
    }
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return { server, port: server.address().port };
}

function emptyResult(errors, launchFlags) {
  return {
    schemaVersion: 4,
    capturedAtUTC: new Date().toISOString(),
    browser: 'Chrome (probe could not run)',
    userAgent: '',
    OS: 'Windows',
    webgpuAvailable: false,
    adapterInfo: null,
    features: [],
    limits: {},
    maxColorAttachments: 0,
    maxColorAttachmentBytesPerSample: 0,
    maxStorageTexturesPerShaderStage: 0,
    timestampQuery: false,
    timestampQueryValid: false,
    shaderF16: false,
    float32Filterable: false,
    mrt4PipelineCreated: false,
    mrt4ColorBytesPerSample: 0,
    mrt4ReadbackOk: false,
    computeStorageTextureOk: false,
    computeReadbackOk: false,
    mipStorageViewOk: false,
    preferredCanvasFormat: '',
    launchFlags,
    launchFlagsScope: 'probe_only',
    benchmarkLaunchFlags: [],
    benchmarkLaunchFlagsVerified: false,
    launchAttempts: [],
    errors,
  };
}

async function attempt(executablePath, flags, url) {
  const browser = await chromium.launch({ executablePath, headless: true, args: flags });
  try {
    const page = await browser.newPage();
    const pageErrors = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__PROBE_DONE__ === true, undefined, { timeout: 90000 });
    const result = await page.evaluate(() => window.__PROBE_RESULT__);
    if (pageErrors.length) result.errors.push(...pageErrors.map((message) => `page: ${message}`));
    return result;
  } finally {
    await browser.close();
  }
}

const { server, port } = await serve();
const url = `http://127.0.0.1:${port}/`;
let result;
const attempts = [];
const hardwareFlags = ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--no-sandbox'];
const softwareFlags = ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--no-sandbox'];
/** P1.5: benchmark flags deliberately exclude the SwiftShader fallback. */
const BENCHMARK_FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

function isHardwareAdapter(info) {
  if (!info || !info.vendor) return false;
  const text = `${info.vendor} ${info.architecture} ${info.device} ${info.description}`.toLowerCase();
  return !/(swiftshader|llvmpipe|software|basic render)/.test(text);
}

try {
  if (!(await exists(CHROME))) throw new Error(`Chrome not found at ${CHROME}`);
  try {
    result = await attempt(CHROME, hardwareFlags, url);
    result.launchFlags = hardwareFlags;
      attempts.push({ flags: hardwareFlags, webgpuAvailable: result.webgpuAvailable, error: null, purpose: 'capability_probe' });
  } catch (error) {
    attempts.push({ flags: hardwareFlags, webgpuAvailable: false, error: error.message, purpose: 'capability_probe' });
    console.log(`[probe] hardware launch failed: ${error.message}; retrying software adapter`);
    try {
      result = await attempt(CHROME, softwareFlags, url);
      result.launchFlags = softwareFlags;
      attempts.push({ flags: softwareFlags, webgpuAvailable: result.webgpuAvailable, error: null, purpose: 'capability_probe' });
    } catch (fallbackError) {
      attempts.push({ flags: softwareFlags, webgpuAvailable: false, error: fallbackError.message, purpose: 'capability_probe' });
      result = emptyResult([`hardware: ${error.message}`, `software: ${fallbackError.message}`], softwareFlags);
    }
  }
  if (!result.webgpuAvailable && attempts.length < 2) {
    console.log('[probe] no hardware adapter; retrying software adapter');
    try {
      const software = await attempt(CHROME, softwareFlags, url);
      software.launchFlags = softwareFlags;
      attempts.push({ flags: softwareFlags, webgpuAvailable: software.webgpuAvailable, error: null, purpose: 'capability_probe' });
      if (software.webgpuAvailable) result = software;
    } catch (error) {
      attempts.push({ flags: softwareFlags, webgpuAvailable: false, error: error.message, purpose: 'capability_probe' });
      result.errors.push(`software retry: ${error.message}`);
    }
  }
  // P1.5: verify that benchmark-only flags can reach the hardware adapter
  // without the SwiftShader fallback. P2 must use these, not the probe flags.
  if (result.webgpuAvailable) {
    try {
      const benchmark = await attempt(CHROME, BENCHMARK_FLAGS, url);
      const hardware = benchmark.webgpuAvailable && isHardwareAdapter(benchmark.adapterInfo);
      attempts.push({
        flags: BENCHMARK_FLAGS,
        webgpuAvailable: benchmark.webgpuAvailable,
        error: hardware ? null : (benchmark.errors[0] ?? 'no hardware adapter with benchmark flags'),
        purpose: 'benchmark_validation',
      });
      result.benchmarkLaunchFlagsVerified = hardware;
    } catch (error) {
      attempts.push({ flags: BENCHMARK_FLAGS, webgpuAvailable: false, error: error.message, purpose: 'benchmark_validation' });
      result.benchmarkLaunchFlagsVerified = false;
    }
  }
} catch (error) {
  result = emptyResult([error.message], hardwareFlags);
} finally {
  server.close();
}

result.launchFlagsScope = 'probe_only';
result.benchmarkLaunchFlags = BENCHMARK_FLAGS;
result.launchAttempts = attempts;
await writeJson(path.join(REPORTS, 'capability-probe.json'), result);
console.log('[probe]', JSON.stringify({
  browser: result.browser,
  adapter: result.adapterInfo,
  webgpuAvailable: result.webgpuAvailable,
  maxColorAttachments: result.maxColorAttachments,
  maxColorAttachmentBytesPerSample: result.maxColorAttachmentBytesPerSample,
  maxStorageTexturesPerShaderStage: result.maxStorageTexturesPerShaderStage,
  timestampQuery: result.timestampQuery,
  timestampQueryValid: result.timestampQueryValid,
  mrt4PipelineCreated: result.mrt4PipelineCreated,
  mrt4ColorBytesPerSample: result.mrt4ColorBytesPerSample,
  mrt4ReadbackOk: result.mrt4ReadbackOk,
  computeStorageTextureOk: result.computeStorageTextureOk,
  computeReadbackOk: result.computeReadbackOk,
  mipStorageViewOk: result.mipStorageViewOk,
  launchFlagsScope: result.launchFlagsScope,
  benchmarkLaunchFlags: result.benchmarkLaunchFlags,
  benchmarkLaunchFlagsVerified: result.benchmarkLaunchFlagsVerified,
  errors: result.errors,
}, null, 2));
console.log(`[probe] report: ${path.relative(ROOT, path.join(REPORTS, 'capability-probe.json'))}`);
