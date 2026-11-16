import type { RenderPassSpec } from '../graph/types.js';
import { DIRECT_LIGHTING_PASS_SPECS } from '../features/directLightingFeature.js';
import { FROXEL_FOG_PASS_SPECS } from '../features/froxelFogFeature.js';
import { FSSS_PASS_SPEC } from '../features/fsssFeature.js';
import { GBUFFER_PASS_SPECS } from '../features/gbufferFeature.js';
import { HIERARCHY_PASS_SPECS } from '../features/hierarchyFeature.js';
import { AREA_LIGHT_PREFILTER_PASS_SPEC } from '../features/areaLightPrefilterFeature.js';
import { LIGHT_CULL_PASS_SPEC } from '../features/lightClusterFeature.js';
import { PRESENT_PASS_SPECS } from '../features/presentFeature.js';
import { REFLECTION_COMPOSE_PASS_SPECS } from '../features/reflectionComposeFeature.js';
import { SHADOW_PASS_SPEC } from '../features/shadowFeature.js';
import { CLASS_UPDATE_PASS_SPEC } from './featurePipeline.js';
import { TRANSPORT_PASS_SPECS } from '../features/ssilvbTransportFeature.js';
import { TEMPORAL_PASS_SPECS } from '../features/temporalFeature.js';
import { TRANSPARENCY_PASS_SPEC } from '../features/transparencyFeature.js';

/**
 * Declarative pass table for the deferred + unified screen-space pipeline
 * (doc 5.1 P00–P18), assembled directly from cohesive feature modules.
 *
 * Architectural guarantees after refactoring:
 *  - Every signal read in WGSL is honestly declared in `reads` (strictly required),
 *    `optionalReads` (backed by a semantic fallback texture when producer is skipped),
 *    or `historyReads` (explicit cross-frame t-1 dependency).
 *  - Declarative `PassCondition`s are genuinely wired on `P01_Shadow`, `P04b_HiZ`,
 *    `P07a_Transport`, `P07c_ReflectionSource`, `P08_Specular`, `P11a_Froxel`,
 *    `P11_Medium` and `P13_FSSS`: disabling a feature prunes its GPU pass(es) and
 *    binds semantic fallback RenderTargets via `ResourcePool`.
 *  - `P13_FSSS` is decoupled from `P12_FogCompose` (zero 20-tap blur cost when off).
 *  - `P16_HistoryCopy` owns GPU history persistence (`TemporalHistory` + `GIHistory`),
 *    leaving `P18_Metrics` as a pure metrics/pool-bookkeeping stage.
 */
export const DEFERRED_PASSES: readonly RenderPassSpec[] = [
  CLASS_UPDATE_PASS_SPEC,
  SHADOW_PASS_SPEC,
  ...GBUFFER_PASS_SPECS,
  ...HIERARCHY_PASS_SPECS,
  LIGHT_CULL_PASS_SPEC,
  AREA_LIGHT_PREFILTER_PASS_SPEC,
  ...DIRECT_LIGHTING_PASS_SPECS,
  ...TRANSPORT_PASS_SPECS,
  ...REFLECTION_COMPOSE_PASS_SPECS,
  ...FROXEL_FOG_PASS_SPECS,
  FSSS_PASS_SPEC,
  TRANSPARENCY_PASS_SPEC,
  ...TEMPORAL_PASS_SPECS,
  ...PRESENT_PASS_SPECS,
];
