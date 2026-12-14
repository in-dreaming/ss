import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const url = new URL(process.env.ALPINE_URL ?? 'http://127.0.0.1:5237/dist/index.html');
url.search = 'scene=alpine-pass&qa=1&still=1&frame=422';
const browser = await chromium.launch({channel:'chrome', args:['--enable-unsafe-webgpu','--ignore-gpu-blocklist']});
const errors = [], readings = [];
try {
  const page = await browser.newPage({viewport:{width:1280,height:820}});
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => {
    if (message.type() === 'error' || /GPUValidationError|Invalid ShaderModule|device lost/i.test(message.text())) errors.push(message.text());
  });
  await page.goto(url.href);
  await page.waitForSelector('html[data-alpine="ready"]',{timeout:120000});
  await page.locator('#ap-snow-demo').click();
  await page.waitForFunction(() => window.alpineWeatherDemo.diagnostics.groundSnow.time > .3);
  await page.locator('#ap-motion').click();

  async function seek(time, mm, falling, weather) {
    await page.locator('#ap-time').fill(String(time));
    await page.waitForFunction(([t,s,w]) => {
      const g = window.alpineWeatherDemo.diagnostics.groundSnow;
      return g.time === t && g.snow === s && g.weather === w;
    },[time,falling,weather]);
    const result = await page.evaluate(() => ({
      ground:window.alpineWeatherDemo.diagnostics.groundSnow,
      display:document.querySelector('#ap-snow-load').value,
    }));
    assert.ok(Math.abs(result.ground.loadMm - mm) < 1e-6);
    assert.equal(result.display, mm.toFixed(1)+' mm');
    readings.push(result.ground);
  }
  await seek(45,36,true,2);
  await page.locator('#ap-sea').fill('1');
  await page.locator('#ap-sea-height').fill('0.25');
  await seek(180,144,false,3);
  await seek(240,72,false,3);
  await seek(300,0,false,3);
  assert.ok(readings.at(-1).meltWaterMm > 0);
  await seek(304.9,0,false,3);
  await page.locator('#ap-motion').click();
  await page.waitForFunction(() => window.alpineWeatherDemo.diagnostics.groundSnow.time === 305 &&
    document.querySelector('#ap-motion').getAttribute('aria-pressed') === 'false');
  await seek(60,48,true,2);
  assert.equal(await page.locator('#ap-sea-height').inputValue(), '0.25');
  await page.locator('#ap-sea').fill('0');
  assert.equal(await page.locator('#ap-sea-height').isDisabled(), true);
  await page.locator('#ap-snow').uncheck();
  await page.locator('[data-weather="3"]').click();
  await seek(70,36,false,3);
  await page.setViewportSize({width:390,height:844});
  await page.waitForFunction(() => document.documentElement.scrollWidth === innerWidth);
  const demo = new URL(url);
  demo.search = 'scene=alpine-pass&snowCycle=1&cloudSea=1';
  await page.goto(demo.href);
  await page.waitForSelector('html[data-alpine="ready"]',{timeout:120000});
  await page.waitForFunction(() => parseFloat(document.querySelector('#ap-snow-load').value) > 0 &&
    document.querySelector('#ap-sea').value === '1' && document.querySelector('#ap-dance').getAttribute('aria-pressed') === 'true');
  assert.deepEqual(errors, []);
  const dir = new URL('../../reports/meadow-dance/snow-relief/',import.meta.url);
  await mkdir(fileURLToPath(dir),{recursive:true});
  await writeFile(new URL('controls.json',dir),JSON.stringify({url:url.href,readings,cloudSeaIndependent:true,
    stoppedAtEnd:true,replayedFromEarlier:true,manualRainBranch:true,mobileWidth:390,linkedDemo:demo.href,errors},null,2)+'\n');
  console.log('Verified snow/rain timeline, automatic stop, independent cloud controls and mobile layout.');
} finally {
  await browser.close();
}
