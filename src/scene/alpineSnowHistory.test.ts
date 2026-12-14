import { describe, expect, it } from 'vitest';
import { AlpineSnowHistory } from './alpineSnowHistory.js';

describe('alpine snowfall and rain history', () => {
  it('keeps the full deposit on switching to rain and drains meltwater after the snow runs out', () => {
    const h = new AlpineSnowHistory();
    h.reset(0, 0, true);
    h.setAt(30, 3, false);
    expect(h.at(15).loadMm).toBe(12);
    expect(h.at(30).loadMm).toBe(24);
    expect(h.at(30).meltWaterMm).toBe(0);
    expect(h.at(40).loadMm).toBe(12);
    expect(h.at(50).loadMm).toBe(0);
    expect(h.at(50).meltWaterMm).toBeGreaterThan(1);
    expect(h.at(80).meltWaterMm).toBeCloseTo(h.at(50).meltWaterMm * Math.exp(-2), 10);
    expect(h.at(2).loadMm).toBeCloseTo(1.6);
    expect(h.at(40).loadMm).toBe(12);
  });

  it('preserves snow on stopping precipitation, caps buildup, and branches only on an edit', () => {
    const h = new AlpineSnowHistory();
    h.setAt(3, 1, true);
    h.setAt(203, 0, false);
    h.setAt(210, 3, false);
    expect(h.at(2).loadMm).toBe(0);
    expect(h.at(48).loadMm).toBe(36);
    expect(h.at(208).loadMm).toBe(144);
    h.setAt(22, 1, true);
    expect(h.at(220).loadMm).toBe(132);
    h.setAt(22, 1, false, true);
    expect(h.at(120).loadMm).toBeCloseTo(15.2);
    h.reset(120, 3, false);
    expect(h.at(130).meltWaterMm).toBe(0);
  });

  it('integrates simultaneous snow and rain independently of render frequency or intermediate states', () => {
    const a = new AlpineSnowHistory(), b = new AlpineSnowHistory();
    for (const h of [a,b]) { h.reset(0,0,true); h.setAt(4,3,true); }
    // Full rain from stages 3 and 4 carries the same melt rate.
    for (let i = 1; i < 73; i++) b.setAt(4 + i / 2, i % 2 ? 4 : 3, true);
    expect(b.at(90).loadMm).toBe(0);
    expect(b.at(90).meltWaterMm).toBeCloseTo(a.at(90).meltWaterMm, 11);
    expect(a.at(8).loadMm).toBeCloseTo(1.6);
  });
});
