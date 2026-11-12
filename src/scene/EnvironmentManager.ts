import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import type { Texture } from 'three/webgpu';
import type {
  EnvironmentBinding,
  EnvironmentChannels,
  EnvironmentIndex,
  RendererConfig,
  ReplayFrame,
} from '../contracts/index.js';

export const STRICT_CHANNELS: EnvironmentChannels = {
  background: true,
  diffuseIrradiance: false,
  specularRadiance: false,
  giMissFallback: false,
};

export const PRESENTATION_CHANNELS: EnvironmentChannels = {
  background: true,
  diffuseIrradiance: true,
  specularRadiance: true,
  giMissFallback: true,
};

export interface ComposedEnvironment {
  readonly presetId: string;
  readonly rotationRadians: number;
  readonly intensity: number;
  readonly exposureEV: number;
  readonly channels: EnvironmentChannels;
}

/**
 * Single source of truth for environment preset loading, `(inputMode, sceneId)`
 * binding resolution (R-08), and replay/config channel composition (R-09).
 */
export class EnvironmentManager {
  private index: EnvironmentIndex | null = null;
  private activeBinding: EnvironmentBinding | null = null;
  private appliedKey = '';
  private currentPresetId = 'black';
  private channels: EnvironmentChannels = { ...STRICT_CHANNELS };
  private loadToken = 0;

  setIndex(index: EnvironmentIndex): void {
    this.index = index;
  }

  getIndex(): EnvironmentIndex | null {
    return this.index;
  }

  getPresetId(): string {
    return this.currentPresetId;
  }

  getChannels(): EnvironmentChannels {
    return { ...this.channels };
  }

  getActiveBinding(): EnvironmentBinding | null {
    return this.activeBinding;
  }

  channelsFallback(inputMode: RendererConfig['inputMode']): EnvironmentChannels {
    return inputMode === 'strict_screen'
      ? { ...STRICT_CHANNELS }
      : { ...PRESENTATION_CHANNELS };
  }

  channelsFor(inputMode: RendererConfig['inputMode']): EnvironmentChannels {
    return this.activeBinding
      ? { ...this.activeBinding.channels }
      : this.channelsFallback(inputMode);
  }

  syncConfigChannels(inputMode: RendererConfig['inputMode']): void {
    this.channels = this.channelsFor(inputMode);
  }

  resolveBinding(mode: RendererConfig['inputMode'], sceneId: string): EnvironmentBinding | null {
    if (!this.index) return null;
    const wanted = mode === 'strict_screen' ? 'strict_screen' : 'presentation';
    const candidates = this.index.bindings.filter(
      (entry) => entry.inputMode === wanted && (entry.sceneId === null || entry.sceneId === sceneId),
    );
    return candidates.find((entry) => entry.sceneId === sceneId) ?? candidates[0] ?? null;
  }

  async refreshForSceneAndMode(
    inputMode: RendererConfig['inputMode'],
    sceneId: string,
    applyTexture: (texture: Texture) => void,
    onLog: (msg: string) => void,
    force = false,
  ): Promise<boolean> {
    const key = `${inputMode}|${sceneId}`;
    if (!force && key === this.appliedKey) return false;
    this.appliedKey = key;
    const binding = this.resolveBinding(inputMode, sceneId);
    this.activeBinding = binding;
    this.channels = binding ? { ...binding.channels } : this.channelsFallback(inputMode);
    const presetId = binding?.presetId ?? this.index?.defaultPresetId ?? 'black';
    await this.applyPreset(presetId, inputMode, applyTexture, onLog);
    return true;
  }

  async applyPreset(
    presetId: string,
    inputMode: RendererConfig['inputMode'],
    applyTexture: (texture: Texture) => void,
    onLog: (msg: string) => void,
  ): Promise<boolean> {
    if (!this.index) return false;
    const asset = this.index.assets.find((entry) => entry.id === presetId);
    if (!asset || asset.status !== 'available' || !asset.uri) {
      onLog(`environment ${presetId} unavailable`);
      return false;
    }
    const rgbe = new RGBELoader();
    const token = ++this.loadToken;
    const texture = await rgbe.loadAsync(`/${asset.uri}`);
    if (token !== this.loadToken) return false;
    applyTexture(texture);
    this.currentPresetId = presetId;
    this.channels = this.channelsFor(inputMode);
    onLog(`environment applied: ${presetId} (${inputMode}, binding ${this.activeBinding?.id ?? 'none'})`);
    return true;
  }

  composeFrameEnvironment(
    config: RendererConfig,
    replayFrame: ReplayFrame,
  ): ComposedEnvironment {
    const binding = this.activeBinding;
    const channels: EnvironmentChannels = {
      ...(binding?.channels ?? this.channelsFallback(config.inputMode)),
    };
    this.channels = { ...channels };
    const exposureEV = config.post.exposureEV + (binding?.exposureEV ?? 0);
    return {
      presetId: this.currentPresetId ?? binding?.presetId ?? 'black',
      rotationRadians: binding?.rotationRadians ?? replayFrame.environment?.rotationRadians ?? 0,
      intensity: binding?.intensity ?? replayFrame.environment?.intensity ?? 1,
      exposureEV,
      channels,
    };
  }
}
