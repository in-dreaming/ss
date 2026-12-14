/** Equivalent snow depth on a level, exposed receiver, in accelerated scene time. */
const snowfallMmPerSecond = .8;
const rainMeltMmPerSecond = 1.2;
export const alpineSnowCapacityMm = 144;
const drainageSeconds = 15;
const retainedMeltFraction = .11;

const fullSnowTime = alpineSnowCapacityMm / snowfallMmPerSecond;
export const deepSnowCycle = {
  switchToRain: fullSnowTime, end: fullSnowTime + alpineSnowCapacityMm / rainMeltMmPerSecond + 5, speed: 4,
};

interface GroundState {
  loadMm: number;
  meltWaterMm: number;
}
interface Interval extends GroundState {
  time: number;
  weather: number;
  snow: boolean;
}

/** For constant precipitation, find when the snow runs out before integrating
 * the water film. A single scrub and many short display frames therefore agree. */
function sample(interval: Interval, time: number): Interval {
  const dt = Math.max(0, time - interval.time);
  const rain = Math.max(0, Math.min(1, interval.weather - 2));
  const fall = interval.snow ? snowfallMmPerSecond : 0;
  const melt = rainMeltMmPerSecond * rain;
  const net = fall - melt;
  const supplied = net < 0 ? Math.min(dt, interval.loadMm / -net) : dt;
  function film(water: number, rate: number, duration: number) {
    const drained = -Math.expm1(-duration / drainageSeconds);
    return water * (1 - drained) + rate * retainedMeltFraction * drainageSeconds * drained;
  }
  const beforeRunout = film(interval.meltWaterMm, melt, supplied);
  return {
    time, weather: interval.weather, snow: interval.snow,
    loadMm: Math.max(0, Math.min(alpineSnowCapacityMm, interval.loadMm + net * dt)),
    meltWaterMm: film(beforeRunout, Math.min(fall, melt), dt - supplied),
  };
}

/** Each edit starts a new interval. Past states remain available for the
 * weather time slider; merely rendering at an earlier time never erases history. */
export class AlpineSnowHistory {
  private intervals: Interval[] = [];

  constructor() { this.reset(0, 0, false); }

  reset(time: number, weather: number, snow: boolean) {
    this.intervals = [{time: 0, weather: 0, snow: false, loadMm: 0, meltWaterMm: 0}];
    this.setAt(time, weather, snow);
  }

  private indexAt(time: number) {
    let lo = 0, hi = this.intervals.length;
    while (lo + 1 < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (this.intervals[mid]!.time <= time) lo = mid;
      else hi = mid;
    }
    return lo;
  }

  at(time: number) {
    return sample(this.intervals[this.indexAt(time)]!, time);
  }

  setAt(time: number, weather: number, snow: boolean, replaceFuture = false) {
    if (!(time >= 0) || ![time, weather].every(Number.isFinite)) throw Error('无效的降水时间或强度');
    const i = this.indexAt(time), prior = this.intervals[i]!;
    if (weather === prior.weather && snow === prior.snow) {
      if (replaceFuture) this.intervals.length = i + 1;
      return;
    }
    const next = { ...sample(prior, time), weather, snow };
    this.intervals.length = time === prior.time ? i : i + 1;
    this.intervals.push(next);
  }
}
