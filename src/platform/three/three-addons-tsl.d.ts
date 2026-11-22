declare module 'three/addons/tsl/display/SSGINode.js' {
  import type { Camera } from 'three/webgpu';
  import type { TslNode, TslTextureNode, TslUniform } from '../../platform/three/tsl.js';

  export interface SSGINodeHandle extends TslTextureNode {
    readonly sliceCount: TslUniform<number>;
    readonly stepCount: TslUniform<number>;
    readonly radius: TslUniform<number>;
    readonly aoIntensity: TslUniform<number>;
    readonly giIntensity: TslUniform<number>;
    readonly thickness: TslUniform<number>;
    readonly expFactor: TslUniform<number>;
    readonly backfaceLighting: TslUniform<number>;
    readonly useLinearThickness: TslUniform<boolean>;
    readonly useScreenSpaceSampling: TslUniform<boolean>;
    resolutionScale: number;
    useTemporalFiltering: boolean;
    getAONode(): TslTextureNode;
    getGINode(): TslTextureNode;
    dispose(): void;
  }

  export function ssgi(
    beautyNode: TslTextureNode,
    depthNode: TslTextureNode,
    normalNode: TslTextureNode | null,
    camera: Camera,
  ): SSGINodeHandle;
}

declare module 'three/addons/tsl/display/SSRNode.js' {
  import type { Camera } from 'three/webgpu';
  import type { TslNode, TslTextureNode, TslUniform } from '../../platform/three/tsl.js';

  export interface SSRNodeOptions {
    stochastic?: boolean;
    metalnessNode?: TslNode | null;
    roughnessNode?: TslNode | null;
    diffuseNode?: TslNode | null;
    reflectNonMetals?: boolean;
    binaryRefine?: boolean;
    camera?: Camera | null;
  }

  export interface SSRNodeHandle extends TslTextureNode {
    readonly rgb: TslNode;
    readonly a: TslNode;
    readonly quality: TslUniform<number>;
    readonly maxDistance: TslUniform<number>;
    readonly thickness: TslUniform<number>;
    readonly intensity: TslUniform<number>;
    readonly screenEdgeFade: TslUniform<number>;
    readonly maxLuminance: TslUniform<number>;
    resolutionScale: number;
    dispose(): void;
  }

  export function ssr(
    colorNode: TslTextureNode,
    depthNode: TslTextureNode,
    normalNode: TslTextureNode,
    options?: SSRNodeOptions,
  ): SSRNodeHandle;
}

declare module 'three/addons/tsl/display/TRAANode.js' {
  import type { Camera } from 'three/webgpu';
  import type { TslNode, TslTextureNode } from '../../platform/three/tsl.js';

  export interface TRAANodeHandle extends TslTextureNode {
    readonly rgb: TslNode;
    readonly a: TslNode;
    depthThreshold: number;
    edgeDepthDiff: number;
    maxVelocityLength: number;
    useSubpixelCorrection: boolean;
    setSize(width: number, height: number): void;
    getTextureNode(): TslTextureNode;
    dispose(): void;
  }

  export function traa(
    beautyNode: TslTextureNode,
    depthNode: TslTextureNode,
    velocityNode: TslTextureNode,
    camera: Camera,
  ): TRAANodeHandle;
}
