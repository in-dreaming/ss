import { z } from 'zod';

/**
 * Frozen contract version. Any field/semantic change requires a bump + tests.
 * v2 (P1.5): readiness / profile status, transferSet hash, replay ordering
 *   invariants, feature-support cross-check, probe flag provenance.
 * v3 (P1.5b): colour-only MRT byte accounting, GPU pixel-readback evidence,
 *   replay notes, heavy-scene fixed replays, blocker resolution classes.
 * v4 (P1.6): environment assets/bindings, three-way environment channel
 *   separation, frame-driven environment replay state, strict_screen IBL isolation.
 *
 * P3 note: four new FrameSignals (ShadowDepth, VelocityBuffer, FroxelGrid,
 * TransparentAccum) were added to the RENDER GRAPH vocabulary only. They are
 * runtime semantic resources, never persisted into a config, manifest, replay
 * or environment document. No stored document shape changed, so the frozen
 * data contract stays at v4. Persisting any of these signals WOULD require v5.
 */
export const SCHEMA_VERSION = 4 as const;
export const schemaVersion = z.literal(SCHEMA_VERSION);

export const sha256 = z.string().regex(/^[a-f0-9]{64}$/i, 'expected lowercase/uppercase SHA-256 hex');
export const uri = z.string().min(1);
export const nonNegativeInt = z.number().int().min(0);
export const positiveInt = z.number().int().positive();
export const unitInterval = z.number().min(0).max(1);
export const positiveUnitInterval = z.number().gt(0).max(1);
export const size2 = z.tuple([positiveInt, positiveInt]);
export const vec2 = z.tuple([z.number(), z.number()]);
export const vec3 = z.tuple([z.number(), z.number(), z.number()]);

export const backend = z.enum(['three-webgpu', 'native-webgpu']);
export const inputMode = z.enum(['strict_screen', 'screen_projection', 'presentation', 'reference']);
export const comparisonMode = z.enum([
  'independent',
  'shared_infrastructure',
  'shared_representation',
  'expanded_inputs',
]);
export const historyGrid = z.enum(['jittered_raster', 'stable_output', 'froxel_world']);
export const sizeClass = z.enum(['render', 'half', 'quarter', 'froxel', 'display']);
export const domain = z.enum(['scene_linear', 'display', 'geometry', 'transport']);
export const milestone = z.enum(['M0', 'M1', 'M2', 'M3', 'M4', 'M5']);
export const featureStatus = z.enum(['supported', 'unsupported', 'unavailable', 'planned']);

/** All frame signal names from doc section 4.4. No global SceneColor is allowed. */
export const FRAME_SIGNALS = [
  'DirectDiffuseIrradiance',
  'DirectSpecularRadiance',
  'SourceRadiance',
  'DirectionalRadiance',
  'IndirectDiffuseIrradiance',
  'IndirectSpecularRadiance',
  'ReflectionSourceHDR',
  'ClearOpaqueHDR',
  'FogPrefix',
  'FoggedHDR',
  'FinalHDR',
  'AOFilteredDepth',
  'ConservativeHiZ',
  'GBufferDepth',
  // P3 graph vocabulary (see SCHEMA_VERSION note): real GPU resources that
  // close the M1/M3 blockers. All have exactly one producer in DEFERRED_PASSES.
  'ShadowDepth',
  'VelocityBuffer',
  'FroxelGrid',
  'TransparentAccum',
  // Refactored graph vocabulary: explicit pre-FSSS fogged HDR and dedicated
  // cross-frame history signals (replaces out-of-graph history RTs).
  'OpaqueFogHDR',
  'GIHistory',
  'TemporalHistory',
] as const;
export const frameSignal = z.enum(FRAME_SIGNALS);

/** Doc 15.2: minimal interfaces, kept as executable contracts. */
export const signalContract = z.strictObject({
  name: frameSignal,
  domain,
  sizeClass,
  historyGrid: historyGrid.optional(),
  sourceRevision: z.number().int().min(0),
});

export const historyState = z.strictObject({
  frameId: z.number().int().min(0),
  renderSize: size2,
  jitterUV: vec2,
  exposureScale: z.number().gt(0),
  cameraRevision: z.number().int().min(0),
  lightingRevision: z.number().int().min(0),
  mediumRevision: z.number().int().min(0),
  resetReason: z.string().nullable(),
});

export const transportBackendId = z.enum(['ssilvb', 'radiance_cascades']);

export type SchemaVersion = z.infer<typeof schemaVersion>;
export type Sha256 = z.infer<typeof sha256>;
export type Backend = z.infer<typeof backend>;
export type InputMode = z.infer<typeof inputMode>;
export type ComparisonMode = z.infer<typeof comparisonMode>;
export type FrameSignal = z.infer<typeof frameSignal>;
export type SignalContract = z.infer<typeof signalContract>;
export type HistoryState = z.infer<typeof historyState>;
export type FeatureStatus = z.infer<typeof featureStatus>;
export type Milestone = z.infer<typeof milestone>;
