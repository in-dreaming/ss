import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent, ReactElement } from 'react';
import type {
  CompiledGraph, CompiledPass, FrameTiming, GraphSignal, ResourceLifetime,
} from '../../render/graph/types.js';
import { truncate } from '../hud/constants.js';

/* ------------------------------------------------------------------ *
 * Hand-written DAG layout. No d3 / no new dependencies.
 *
 * Columns are dependency layers (longest path from a root), so every edge
 * flows strictly left -> right. Within a layer passes are stacked by their
 * compiled `order`. A resource produces exactly one edge per consumer;
 * a consumer with `usesHistory` gets dashed edges (cross-frame dependency),
 * and a producer that reads its own signal gets a dashed self-loop.
 * ------------------------------------------------------------------ */

const NODE_W = 172;
const NODE_H = 64;
const H_GAP = 104;
const V_GAP = 26;
const MARGIN_X = 30;
const MARGIN_Y = 30;
const DISABLED_GAP = 46;
const DISABLED_NODE_W = 172;
const DISABLED_NODE_H = 52;

const EDGE_COLORS: readonly string[] = [
  '#6aa8ff', '#5ed6ac', '#f3c46a', '#df95ee', '#ff927d', '#79d6ea', '#bfe178', '#f19cc2',
];

const MILESTONE_COLORS: Readonly<Record<string, string>> = {
  M0: '#7aa2ff',
  M1: '#5ad1a5',
  M2: '#f0b95c',
  M3: '#e58ad6',
  M4: '#f08a7a',
  M5: '#9fb2c8',
};

function colorFor(signal: string): string {
  let hash = 0;
  for (let i = 0; i < signal.length; i += 1) hash = (hash * 31 + signal.charCodeAt(i)) >>> 0;
  return EDGE_COLORS[hash % EDGE_COLORS.length]!;
}

interface LayoutNode {
  readonly pass: CompiledPass;
  readonly layer: number;
  readonly indexInLayer: number;
  readonly x: number;
  readonly y: number;
}

interface LayoutEdge {
  readonly key: string;
  readonly sourceId: string;
  readonly targetId: string;
  readonly signal: GraphSignal;
  readonly resource: ResourceLifetime;
  readonly history: boolean;
  readonly color: string;
  readonly path: string;
  readonly arrow: string;
}

interface SelfLoop {
  readonly nodeId: string;
  readonly signal: GraphSignal;
  readonly color: string;
  readonly path: string;
  readonly arrow: string;
}

interface DisabledNode {
  readonly id: string;
  readonly reason: string;
  readonly x: number;
  readonly y: number;
}

interface GraphLayout {
  readonly nodes: readonly LayoutNode[];
  readonly edges: readonly LayoutEdge[];
  readonly selfLoops: readonly SelfLoop[];
  readonly disabledNodes: readonly DisabledNode[];
  readonly layerCount: number;
  readonly maxLayerSize: number;
  readonly worldW: number;
  readonly worldH: number;
  readonly activeH: number;
}

interface Incoming {
  readonly signal: GraphSignal;
  readonly producer: string;
  readonly resource: ResourceLifetime;
  readonly crossFrame: boolean;
}

function buildLayout(graph: CompiledGraph): GraphLayout {
  const byId = new Map<string, CompiledPass>();
  for (const pass of graph.passes) byId.set(pass.id, pass);

  const incoming = new Map<string, Incoming[]>();
  for (const resource of graph.resources) {
    const historySet = new Set<string>(resource.historyConsumedBy ?? []);
    for (const consumer of resource.consumedBy) {
      if (!byId.has(consumer) || !byId.has(resource.producedBy)) continue;
      const item: Incoming = {
        signal: resource.signal,
        producer: resource.producedBy,
        resource,
        crossFrame: historySet.has(consumer),
      };
      const list = incoming.get(consumer);
      if (list) list.push(item);
      else incoming.set(consumer, [item]);
    }
  }

  /* Longest-path layering over same-frame edges. Cross-frame history edges
   * flow right -> left as dashed feedback arcs without shifting forward layers. */
  const sorted = [...graph.passes].sort((a, b) => a.order - b.order);
  const depth = new Map<string, number>();
  for (const pass of sorted) {
    let layer = 0;
    for (const inc of incoming.get(pass.id) ?? []) {
      if (inc.producer === pass.id || inc.crossFrame) continue;
      layer = Math.max(layer, (depth.get(inc.producer) ?? 0) + 1);
    }
    depth.set(pass.id, layer);
  }
  const layerCount = Math.max(1, ...Array.from(depth.values(), (value) => value + 1));
  const buckets: CompiledPass[][] = Array.from(
    { length: layerCount },
    (): CompiledPass[] => [],
  );
  for (const pass of sorted) buckets[depth.get(pass.id) ?? 0]!.push(pass);

  const maxLayerSize = Math.max(1, ...buckets.map((bucket) => bucket.length));
  const gridH = maxLayerSize * NODE_H + (maxLayerSize - 1) * V_GAP;
  const worldW = MARGIN_X * 2 + layerCount * NODE_W + (layerCount - 1) * H_GAP;
  const activeH = MARGIN_Y * 2 + gridH;

  const nodes: LayoutNode[] = [];
  buckets.forEach((bucket, layer) => {
    const bucketH = bucket.length * NODE_H + (bucket.length - 1) * V_GAP;
    const startY = MARGIN_Y + (gridH - bucketH) / 2;
    bucket.forEach((pass, indexInLayer) => {
      nodes.push({
        pass,
        layer,
        indexInLayer,
        x: MARGIN_X + layer * (NODE_W + H_GAP),
        y: startY + indexInLayer * (NODE_H + V_GAP),
      });
    });
  });
  const nodeById = new Map(nodes.map((node) => [node.pass.id, node] as const));

  const edges: LayoutEdge[] = [];
  const selfLoops: SelfLoop[] = [];
  for (const resource of graph.resources) {
    for (const consumer of resource.consumedBy) {
      const color = colorFor(resource.signal);
      if (consumer === resource.producedBy) {
        const node = nodeById.get(consumer);
        if (!node) continue;
        const sx = node.x + NODE_W - 8;
        const sy = node.y + 6;
        const ex = node.x + NODE_W * 0.55;
        const ey = node.y - 12;
        selfLoops.push({
          nodeId: consumer,
          signal: resource.signal,
          color,
          path: `M ${sx} ${sy} C ${sx + 34} ${sy - 26}, ${ex + 34} ${ey - 8}, ${ex} ${ey}`,
          arrow: `${ex},${ey} ${ex + 9},${ey - 5} ${ex + 6},${ey + 5}`,
        });
        continue;
      }
      const source = nodeById.get(resource.producedBy);
      const target = nodeById.get(consumer);
      if (!source || !target) continue;
      const isHistoryEdge = (resource.historyConsumedBy ?? []).includes(consumer)
        || (target.pass.usesHistory === true && source.x >= target.x);
      if (source.x >= target.x) {
        const sx = source.x + NODE_W * 0.5;
        const sy = source.y;
        const tx = target.x + NODE_W * 0.5;
        const ty = target.y - 8;
        const lift = Math.max(36, Math.min(90, (source.x - target.x) * 0.08));
        edges.push({
          key: `${resource.producedBy}->${consumer}:${resource.signal}`,
          sourceId: resource.producedBy,
          targetId: consumer,
          signal: resource.signal,
          resource,
          history: true,
          color,
          path: `M ${sx} ${sy} C ${sx} ${sy - lift}, ${tx} ${ty - lift}, ${tx} ${ty}`,
          arrow: `${tx},${target.y - 1} ${tx - 4},${ty} ${tx + 4},${ty}`,
        });
        continue;
      }
      const sx = source.x + NODE_W;
      const sy = source.y + NODE_H / 2;
      const tx = target.x - 9;
      const ty = target.y + NODE_H / 2;
      const dx = Math.max(28, (tx - sx) / 2);
      edges.push({
        key: `${resource.producedBy}->${consumer}:${resource.signal}`,
        sourceId: resource.producedBy,
        targetId: consumer,
        signal: resource.signal,
        resource,
        history: isHistoryEdge,
        color,
        path: `M ${sx} ${sy} C ${sx + dx} ${sy}, ${tx - dx} ${ty}, ${tx} ${ty}`,
        arrow: `${target.x - 1},${ty} ${tx},${ty - 4} ${tx},${ty + 4}`,
      });
    }
  }

  const disabledNodes: DisabledNode[] = [];
  const perRow = Math.max(
    1,
    Math.floor((worldW - MARGIN_X * 2 + 18) / (DISABLED_NODE_W + 18)),
  );
  graph.disabled.forEach((entry, index) => {
    disabledNodes.push({
      id: entry.id,
      reason: entry.reason,
      x: MARGIN_X + (index % perRow) * (DISABLED_NODE_W + 18),
      y: activeH + DISABLED_GAP + Math.floor(index / perRow) * (DISABLED_NODE_H + 12),
    });
  });
  const disabledRows = graph.disabled.length === 0
    ? 0
    : Math.ceil(graph.disabled.length / perRow);
  const worldH = activeH + (disabledRows > 0
    ? DISABLED_GAP + disabledRows * (DISABLED_NODE_H + 12) + 22
    : 0);

  return {
    nodes, edges, selfLoops, disabledNodes, layerCount,
    maxLayerSize, worldW, worldH, activeH,
  };
}

/* ------------------------------------------------------------------ *
 * Component
 * ------------------------------------------------------------------ */

export interface GraphCallbacks {
  readonly onSelectPass: (passId: string) => void;
  readonly onSelectResource: (signal: string, producer: string, consumer: string) => void;
  readonly onSelectDisabled: (id: string, reason: string) => void;
}

interface GraphViewProps {
  readonly graph: CompiledGraph;
  readonly timing: FrameTiming | null;
  readonly callbacks: GraphCallbacks;
}

export function GraphView(props: GraphViewProps): ReactElement {
  const { graph, timing, callbacks } = props;
  const layout = useMemo(() => buildLayout(graph), [graph]);

  const containerRef = useRef<HTMLDivElement>(null);
  const scaleRef = useRef(1);
  const panRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const autoFitRef = useRef(true);
  const initialisedRef = useRef(false);
  const dragRef = useRef<{
    startX: number; startY: number; panX: number; panY: number;
  } | null>(null);

  const [scale, setScale] = useState(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 960, h: 520 });
  const [dragging, setDragging] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);

  const applyView = useCallback(
    (nextScale: number, nextPan: { x: number; y: number }): void => {
      scaleRef.current = nextScale;
      panRef.current = nextPan;
      setScale(nextScale);
      setPan(nextPan);
    },
    [],
  );

  const fitTo = useCallback((w: number, h: number): void => {
    const next = Math.max(
      0.12,
      Math.min(1.25, (w - 24) / layout.worldW, (h - 24) / layout.worldH),
    );
    applyView(next, {
      x: (w - layout.worldW * next) / 2,
      y: (h - layout.worldH * next) / 2,
    });
  }, [applyView, layout.worldW, layout.worldH]);

  /* Container size changes -> recompute the view (and relayout fit). */
  useLayoutEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const measure = (): void => {
      const w = element.clientWidth;
      const h = element.clientHeight;
      if (w <= 0 || h <= 0) return;
      setSize({ w, h });
      if (!initialisedRef.current) {
        // A 21-pass chain auto-fits to ~25%, where node labels are unreadable.
        // Open at a readable zoom anchored on the first passes instead; the
        // "适应视口" button still gives the complete overview on demand.
        initialisedRef.current = true;
        autoFitRef.current = false;
        const readable = 0.8;
        applyView(readable, {
          x: 12,
          y: Math.max(12, (h - layout.worldH * readable) / 2),
        });
        return;
      }
      if (autoFitRef.current) fitTo(w, h);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [fitTo]);

  /* Native non-passive wheel listener so preventDefault() actually works. */
  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const onWheel = (event: WheelEvent): void => {
      event.preventDefault();
      autoFitRef.current = false;
      const rect = element.getBoundingClientRect();
      const cx = event.clientX - rect.left;
      const cy = event.clientY - rect.top;
      const factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
      const next = Math.min(3, Math.max(0.12, scaleRef.current * factor));
      const k = next / scaleRef.current;
      const current = panRef.current;
      applyView(next, {
        x: cx - (cx - current.x) * k,
        y: cy - (cy - current.y) * k,
      });
    };
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => element.removeEventListener('wheel', onWheel);
  }, [applyView]);

  const zoomBy = (factor: number): void => {
    autoFitRef.current = false;
    const next = Math.min(3, Math.max(0.12, scaleRef.current * factor));
    const k = next / scaleRef.current;
    const current = panRef.current;
    applyView(next, {
      x: size.w / 2 - (size.w / 2 - current.x) * k,
      y: size.h / 2 - (size.h / 2 - current.y) * k,
    });
  };

  const onFit = (): void => {
    autoFitRef.current = true;
    fitTo(size.w, size.h);
  };

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>): void => {
    if (event.button !== 0) return;
    const target = event.target;
    if (target instanceof Element
      && target.closest('.graph-node, .graph-edge, .graph-disabled') !== null) return;
    dragRef.current = {
      startX: event.clientX,
      startY: event.clientY,
      panX: panRef.current.x,
      panY: panRef.current.y,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
    setDragging(true);
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    if (drag === null) return;
    autoFitRef.current = false;
    applyView(scaleRef.current, {
      x: drag.panX + (event.clientX - drag.startX),
      y: drag.panY + (event.clientY - drag.startY),
    });
  };

  const onPointerEnd = (event: ReactPointerEvent<HTMLDivElement>): void => {
    dragRef.current = null;
    setDragging(false);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const timingGroupSet = useMemo(
    () => new Set(timing?.passes.map((entry) => entry.timingGroup) ?? []),
    [timing],
  );

  return (
    <div className="graph-view">
      <div className="graph-meta">
        <span>pipeline <b>{graph.pipelineId}</b></span>
        <span>schema v{graph.schemaVersion}</span>
        <span>configHash <b className="mono">{graph.configHash}</b></span>
        <span>inputMode <b>{graph.inputMode}</b></span>
        <span>passes <b>{graph.passes.length}</b></span>
        <span>timingGroups <b>{graph.timingGroups.length}</b> · {graph.timingGroups.join(', ')}</span>
        <span>disabled <b>{graph.disabled.length}</b></span>
        <span>最近一帧 timing passes <b>{timing?.passes.length ?? 0}</b>（{timingGroupSet.size} 组）</span>
      </div>

      <div className="graph-toolbar">
        <span className="graph-scale mono">缩放 {Math.round(scale * 100)}%</span>
        <button type="button" className="btn btn-tiny" onClick={() => zoomBy(1 / 1.2)}>−</button>
        <button type="button" className="btn btn-tiny" onClick={() => zoomBy(1.2)}>+</button>
        <button type="button" className="btn btn-tiny" onClick={onFit}>适应视口</button>
        <span className="graph-hint">滚轮缩放 · 拖动画布空白处平移 · 点节点/边看详情</span>
      </div>

      <div
        className={`graph-canvas ${dragging ? 'dragging' : ''}`}
        ref={containerRef}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerEnd}
        onPointerCancel={onPointerEnd}
      >
        <svg width={size.w} height={size.h} viewBox={`0 0 ${size.w} ${size.h}`}>
          <rect x={0} y={0} width={size.w} height={size.h} fill="transparent" />
          <g transform={`translate(${pan.x} ${pan.y}) scale(${scale})`}>
            {Array.from({ length: layout.layerCount }, (_, layer) => {
              const x = MARGIN_X + layer * (NODE_W + H_GAP) - 12;
              return (
                <line
                  key={`lane-${layer}`}
                  className="graph-lane"
                  x1={x} y1={MARGIN_Y - 14}
                  x2={x} y2={layout.activeH - 4}
                />
              );
            })}

            {layout.edges.map((edge) => (
              <g
                key={edge.key}
                className="graph-edge"
                onClick={() => {
                  setSelected(edge.key);
                  callbacks.onSelectResource(edge.signal, edge.sourceId, edge.targetId);
                }}
              >
                <title>{`${edge.signal}: ${edge.sourceId} → ${edge.targetId}${edge.history ? '（跨帧）' : ''}`}</title>
                <path className="graph-edge-hit" d={edge.path} pointerEvents="stroke" />
                <path
                  className={`graph-edge-line ${edge.history ? 'history' : ''}`}
                  d={edge.path}
                  stroke={edge.color}
                />
                <polygon points={edge.arrow} fill={edge.color} />
              </g>
            ))}

            {layout.selfLoops.map((loop, index) => (
              <g
                key={`self-${index}`}
                className="graph-edge"
                onClick={() => callbacks.onSelectResource(loop.signal, loop.nodeId, loop.nodeId)}
              >
                <title>{`${loop.signal}: 跨帧自依赖（${loop.nodeId}）`}</title>
                <path className="graph-edge-hit" d={loop.path} pointerEvents="stroke" />
                <path className="graph-edge-line history" d={loop.path} stroke={loop.color} />
                <polygon points={loop.arrow} fill={loop.color} />
              </g>
            ))}

            {layout.nodes.map((node) => (
              <g
                key={node.pass.id}
                data-graph-node={node.pass.id}
                className={`graph-node ${selected === node.pass.id ? 'selected' : ''}`}
                transform={`translate(${node.x} ${node.y})`}
                onClick={() => {
                  setSelected(node.pass.id);
                  callbacks.onSelectPass(node.pass.id);
                }}
              >
                <title>{`${node.pass.id} · order ${node.pass.order} · layer ${node.layer}`}</title>
                <rect className="graph-node-bg" width={NODE_W} height={NODE_H} rx={7} />
                <rect
                  className="graph-node-accent"
                  width={4}
                  height={NODE_H}
                  rx={2}
                  fill={MILESTONE_COLORS[node.pass.milestone] ?? '#8899aa'}
                />
                <text className="graph-node-id" x={11} y={18}>{truncate(node.pass.id, 24)}</text>
                <text className="graph-node-sub" x={11} y={36}>
                  {truncate(`${node.pass.stage} · ${node.pass.milestone} · ${node.pass.extent}`, 28)}
                </text>
                <text className="graph-node-sub2" x={11} y={53}>
                  {truncate(node.pass.timingGroup, 21)}{node.pass.usesHistory === true ? ' · ↻history' : ''}
                </text>
              </g>
            ))}

            {layout.disabledNodes.length > 0 && (
              <text className="graph-band-title" x={MARGIN_X} y={layout.activeH + DISABLED_GAP - 12}>
                已禁用 Pass（{layout.disabledNodes.length}）· 虚线灰化
              </text>
            )}
            {layout.disabledNodes.map((entry) => (
              <g
                key={entry.id}
                className="graph-disabled"
                transform={`translate(${entry.x} ${entry.y})`}
                onClick={() => callbacks.onSelectDisabled(entry.id, entry.reason)}
              >
                <title>{`${entry.id} disabled: ${entry.reason}`}</title>
                <rect className="graph-disabled-bg" width={DISABLED_NODE_W} height={DISABLED_NODE_H} rx={7} />
                <text className="graph-node-id" x={10} y={20}>{truncate(entry.id, 22)}</text>
                <text className="graph-node-sub2" x={10} y={39}>{truncate(entry.reason, 26)}</text>
              </g>
            ))}
          </g>
        </svg>
      </div>

      <div className="graph-legend">
        <span className="legend-title">节点色 = milestone</span>
        {Object.entries(MILESTONE_COLORS).map(([key, color]) => (
          <span key={key} className="legend-item">
            <i className="legend-swatch" style={{ background: color }} />{key}
          </span>
        ))}
        <span className="legend-title">边</span>
        <span className="legend-item"><i className="legend-line solid" />同帧依赖</span>
        <span className="legend-item"><i className="legend-line dashed" />跨帧历史（usesHistory）</span>
        <span className="legend-item"><i className="legend-line loop" />自反馈环</span>
      </div>

      <div className="sub-title">gateNotes（{graph.gateNotes.length}）</div>
      {graph.gateNotes.length === 0 ? (
        <p className="muted">无</p>
      ) : (
        <ul className="note-list">
          {graph.gateNotes.map((note, index) => <li key={`note-${index}`}>{note}</li>)}
        </ul>
      )}

      <details className="graph-audit">
        <summary>原始表格 / 审计视图（点击展开核对 JSON）</summary>
        <div className="audit-body">
          <div className="sub-title">Passes（{graph.passes.length}）</div>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>order</th><th>pass id</th><th>stage</th><th>milestone</th>
                  <th>timingGroup</th><th>reads</th><th>writes</th><th>extent</th>
                </tr>
              </thead>
              <tbody>
                {graph.passes.map((pass) => (
                  <tr key={pass.id} className="clickable-row" onClick={() => callbacks.onSelectPass(pass.id)}>
                    <td className="mono">{pass.order}</td>
                    <td className="code">{pass.id}</td>
                    <td>{pass.stage}</td>
                    <td>{pass.milestone}</td>
                    <td>{pass.timingGroup}</td>
                    <td>{pass.reads.join(', ') || '—'}</td>
                    <td>{pass.writes.join(', ') || '—'}</td>
                    <td>{pass.extent}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="sub-title">资源生命周期 ResourceLifetime（{graph.resources.length}）</div>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>signal</th><th>producedBy</th><th>consumedBy</th>
                  <th>firstUse</th><th>lastUse</th><th>aliasGroup</th><th>extent</th>
                </tr>
              </thead>
              <tbody>
                {graph.resources.map((resource) => (
                  <tr
                    key={resource.signal}
                    className="clickable-row"
                    onClick={() => callbacks.onSelectResource(
                      resource.signal,
                      resource.producedBy,
                      resource.consumedBy[0] ?? resource.producedBy,
                    )}
                  >
                    <td className="code">{resource.signal}</td>
                    <td>{resource.producedBy}</td>
                    <td>{resource.consumedBy.join(', ') || '—'}</td>
                    <td className="mono">{resource.firstUse}</td>
                    <td className="mono">{resource.lastUse}</td>
                    <td className="code">{resource.aliasGroup}</td>
                    <td>{resource.extent}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="hint">
            AOFilteredDepth 与 ConservativeHiZ 的 aliasGroup 必须不同（各自 SEPARATED:*），
            以保证两条深度链不共享资源 id；点击任一 signal 可在详情浮层中核对。
          </p>

          <div className="sub-title">禁用的 Pass（{graph.disabled.length}）</div>
          {graph.disabled.length === 0 ? (
            <p className="muted">无</p>
          ) : (
            <ul className="disabled-list">
              {graph.disabled.map((entry) => (
                <li key={entry.id}>
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => callbacks.onSelectDisabled(entry.id, entry.reason)}
                  >
                    <span className="code">{entry.id}</span>
                  </button>
                  {' — '}<span className="unsupported">{entry.reason}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </details>
    </div>
  );
}
