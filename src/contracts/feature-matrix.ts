import { z } from 'zod';
import { featureStatus, milestone, schemaVersion } from './common.js';

export const featureEntry = z.strictObject({
  id: z.string().regex(/^[a-z0-9_]+$/),
  milestone,
  status: featureStatus,
  reason: z.string().nullable(),
});

export const featureMatrix = z.strictObject({
  schemaVersion,
  threeRevision: z.string().regex(/^r\d+$/),
  backend: z.enum(['three-webgpu', 'native-webgpu']),
  features: z.array(featureEntry),
});

export type FeatureMatrix = z.infer<typeof featureMatrix>;
export type FeatureEntry = z.infer<typeof featureEntry>;

/**
 * P1 truth table. `planned` means the slot exists in the frozen contracts but
 * no implementation is shipped yet; `unsupported` means it is deliberately not
 * available on this backend. Never show these as working toggles in the UI.
 */
export const FEATURE_MATRIX_P1: FeatureMatrix = {
  schemaVersion: 4,
  threeRevision: 'r187',
  backend: 'three-webgpu',
  features: [
    { id: 'four_mrt_gbuffer', milestone: 'M0', status: 'planned', reason: 'capability probe in P1; graph validation in P2' },
    { id: 'compute_mip_pingpong', milestone: 'M0', status: 'planned', reason: 'P2 M0 go/no-go' },
    { id: 'gpu_timestamp_query', milestone: 'M0', status: 'planned', reason: 'device capability probed in P1' },
    { id: 'motion_contract', milestone: 'M0', status: 'planned', reason: 'schema frozen, no renderer yet' },
    { id: 'opaque_pbr', milestone: 'M1', status: 'planned', reason: null },
    { id: 'alpha_mask', milestone: 'M1', status: 'planned', reason: null },
    { id: 'direct_shadow_pcf', milestone: 'M1', status: 'planned', reason: null },
    { id: 'environment_hdri_baseline', milestone: 'M1', status: 'planned', reason: 'P1.6 fixed CC0 HDRI + procedural environment assets and provenance are ready; IBL runtime deferred to P2' },
    { id: 'environment_channel_separation', milestone: 'M2', status: 'planned', reason: 'background / diffuse / specular channels are frozen in the contract; runtime separation deferred to P2' },
    { id: 'ssilvb_ao_diffuse', milestone: 'M2', status: 'planned', reason: null },
    { id: 'screen_space_reflection', milestone: 'M2', status: 'planned', reason: null },
    { id: 'shared_representation', milestone: 'M2', status: 'planned', reason: null },
    { id: 'fog_analytic', milestone: 'M3', status: 'planned', reason: 'reference implementation and tests ready in P1' },
    { id: 'fog_froxel', milestone: 'M3', status: 'planned', reason: null },
    { id: 'fsss_a', milestone: 'M3', status: 'planned', reason: null },
    { id: 'transparent_particles', milestone: 'M3', status: 'planned', reason: null },
    { id: 'xegtao', milestone: 'M2', status: 'unsupported', reason: 'slot registered only; implementation deferred per P1 decision' },
    { id: 'pcss', milestone: 'M1', status: 'unsupported', reason: 'slot registered only; implementation deferred per P1 decision' },
    { id: 'radiance_cascades', milestone: 'M5', status: 'unsupported', reason: 'experimental backend excluded from first demo' },
    { id: 'skin_diffusion', milestone: 'M4', status: 'unsupported', reason: 'outside first demo scope' },
    { id: 'gpu_culling_lod', milestone: 'M5', status: 'unsupported', reason: 'CPU baseline first' },
  ],
};
