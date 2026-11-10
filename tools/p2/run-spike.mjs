import path from 'node:path';
import { chromium } from 'playwright-core';
import { REPORTS, ROOT, writeJson } from '../cook/util.mjs';

const URL = process.env.SPIKE_URL ?? 'http://127.0.0.1:5188/tools/p2/m0-spike.html';
const CHROME = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FLAGS = ['--enable-unsafe-webgpu', '--no-sandbox'];

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: FLAGS });
const consoleErrors = [];
let result;
try {
  const page = await browser.newPage({ viewport: { width: 1024, height: 768 } });
  page.on('pageerror', (error) => consoleErrors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(`console: ${message.text()}`);
  });
  await page.goto(URL, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__M0_RESULT !== undefined, undefined, { timeout: 120_000 });
  result = await page.evaluate(() => window.__M0_RESULT);
} finally {
  await browser.close();
}

const report = {
  checkedAtUTC: new Date().toISOString(),
  url: URL,
  decision: result?.ok === true && consoleErrors.length === 0 ? 'GO_THREE_WEBGPU' : 'NO_GO',
  result: result ?? null,
  consoleErrors,
};
await writeJson(path.join(REPORTS, 'm0-spike.json'), report);
console.log(JSON.stringify(report, null, 2));
if (report.decision !== 'GO_THREE_WEBGPU') process.exitCode = 1;
