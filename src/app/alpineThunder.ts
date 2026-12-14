import { alpineLightningPosition } from '../render/features/alpineWeatherShader.js';

// One distant thunder roll per visual discharge. The calibrated camera is at
// (0,1.55,0) in this scene's local metre scale.
export function createAlpineThunder() {
  let context: AudioContext | undefined;
  let sound: AudioBuffer | undefined;
  let gain: GainNode | undefined;
  const [x, y, z] = alpineLightningPosition;
  const delay = Math.hypot(x, y - 1.55, z) / 343;
  return {
    async enable(on: boolean) {
      if (!on) {
        if (context && gain) gain.gain.setTargetAtTime(0, context.currentTime, .025);
        return;
      }
      context ??= new AudioContext();
      await context.resume();
      if (!gain) {
        gain = context.createGain();
        const lowpass = context.createBiquadFilter();
        lowpass.type = 'lowpass';
        lowpass.frequency.value = 245;
        lowpass.Q.value = .55;
        gain.connect(lowpass).connect(context.destination);
        sound = context.createBuffer(1, Math.round(context.sampleRate * 3.4), context.sampleRate);
        const data = sound.getChannelData(0);
        let seed = 977, previous = 0;
        for (let i = 0; i < data.length; i++) {
          seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
          const t = i / context.sampleRate;
          previous = previous * .975 + .18 * (seed / 2147483648 - 1);
          const roll = (1 - Math.exp(-35*t)) * Math.exp(-1.65*t)
            + (t > .43 ? .52 * (1 - Math.exp(-12*(t-.43))) * Math.exp(-1.8*(t-.43)) : 0);
          data[i] = previous * roll;
        }
      }
      gain.gain.setTargetAtTime(.7, context.currentTime, .025);
    },
    strike(strength: number) {
      if (!context || !sound || !gain || context.state !== 'running') return;
      const player = context.createBufferSource(), volume = context.createGain();
      player.buffer = sound;
      volume.gain.value = strength;
      player.connect(volume).connect(gain);
      player.onended = () => { player.disconnect(); volume.disconnect(); };
      player.start(context.currentTime + delay);
    },
    dispose() { if (context) void context.close(); },
  };
}
