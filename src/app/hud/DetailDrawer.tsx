import type { ReactElement, ReactNode } from 'react';
import type { FeatureMatrix } from '../../contracts/index.js';
import type { CompiledGraph, FrameTiming } from '../../render/graph/types.js';
import { featureClass, featureLabel } from './constants.js';
import { Badge, Hint, KV } from './primitives.js';
import type { BlockerRow, Detail } from './types.js';

interface DetailDrawerProps {
  readonly detail: Detail;
  readonly graph: CompiledGraph | null;
  readonly timing: FrameTiming | null;
  readonly matrix: FeatureMatrix;
  readonly blockers: readonly BlockerRow[];
  readonly onClose: () => void;
}

function titleFor(detail: Detail): string {
  switch (detail.kind) {
    case 'pass': return `Pass · ${detail.passId}`;
    case 'resource': return `Resource · ${detail.signal}`;
    case 'disabled': return `Disabled · ${detail.id}`;
    case 'feature': return `Feature · ${detail.featureId}`;
    case 'blocker': return 'Blocker 详情';
    case 'log': return '日志详情';
    default: return '详情';
  }
}

function renderBody(props: DetailDrawerProps): ReactNode {
  const { detail, graph, timing, matrix, blockers } = props;
  switch (detail.kind) {
    case 'pass': {
      const pass = graph?.passes.find((entry) => entry.id === detail.passId);
      const passTiming = timing?.passes.find((entry) => entry.passId === detail.passId);
      if (!pass) {
        return <p className="muted">该 pass 不在当前编译图中（可能已被条件过滤 / 禁用）。</p>;
      }
      return (
        <>
          <KV k="id" v={pass.id} code />
          <KV k="label" v={pass.label} />
          <KV k="stage" v={pass.stage} />
          <KV k="milestone" v={pass.milestone} />
          <KV k="timingGroup" v={pass.timingGroup} />
          <KV k="order" v={String(pass.order)} />
          <KV k="extent" v={pass.extent} />
          <KV k="usage" v={pass.usage} />
          <KV k="qualityProfile" v={pass.qualityProfile} />
          <KV k="reads" v={pass.reads.join(', ') || '—'} code />
          <KV k="optionalReads" v={(pass.optionalReads ?? []).join(', ') || '—'} code />
          <KV k="historyReads" v={(pass.historyReads ?? []).join(', ') || '—'} code />
          <KV k="writes" v={pass.writes.join(', ') || '—'} code />
          <KV k="requiresFeatures" v={(pass.requiresFeatures ?? []).join(', ') || '—'} code />
          <KV k="usesHistory" v={pass.usesHistory === true ? '是（跨帧依赖）' : '否'} />
          <div className="sub-title">最近一帧 timing</div>
          {passTiming ? (
            <>
              <KV k="cpuSubmitMs" v={passTiming.cpuSubmitMs.toFixed(3)} />
              <KV k="gpuMs" v={passTiming.gpuMs === null ? 'N/A' : passTiming.gpuMs.toFixed(3)} />
            </>
          ) : (
            <p className="muted">无逐 pass timing</p>
          )}
          <Hint>three r187 不提供逐 pass GPU 归因；gpuMs 为 null 时显示 N/A，仅 cpuSubmitMs 为实测。</Hint>
        </>
      );
    }
    case 'resource': {
      const resource = graph?.resources.find((entry) => entry.signal === detail.signal);
      if (!resource) return <p className="muted">未找到该 signal 的 ResourceLifetime。</p>;
      const separated = resource.signal === 'AOFilteredDepth'
        || resource.signal === 'ConservativeHiZ';
      return (
        <>
          <KV k="signal" v={resource.signal} code />
          <KV k="producedBy" v={resource.producedBy} code />
          <KV k="consumedBy" v={resource.consumedBy.join(', ') || '—'} code />
          <KV k="触发边" v={`${detail.producer} → ${detail.consumer}`} code />
          <KV k="firstUse / lastUse" v={`${resource.firstUse} / ${resource.lastUse}`} />
          <KV k="aliasGroup" v={resource.aliasGroup} code />
          <KV k="extent" v={resource.extent} />
          {separated && (
            <div className="drawer-callout">
              SEPARATED:* —— AOFilteredDepth 与 ConservativeHiZ 各自拥有独立 aliasGroup，
              两条深度链不会共享资源 id。可在「图」页的资源生命周期审计表中逐项核对。
            </div>
          )}
        </>
      );
    }
    case 'disabled': {
      return (
        <>
          <KV k="id" v={detail.id} code />
          <KV k="reason" v={detail.reason} />
          <Hint>该 pass 在 RenderGraph.compile() 的条件过滤阶段被排除，运行时不会执行其 executor。</Hint>
        </>
      );
    }
    case 'feature': {
      const feature = matrix.features.find((entry) => entry.id === detail.featureId);
      if (!feature) return <p className="muted">未找到该 feature。</p>;
      return (
        <>
          <KV k="id" v={feature.id} code />
          <KV k="milestone" v={feature.milestone} />
          <KV
            k="status"
            v={<Badge tone={featureClass(feature.status)} text={featureLabel(feature.status)} />}
          />
          <div className="sub-title">reason</div>
          <div className="drawer-text">{feature.reason ?? '—'}</div>
          <Hint>此表为运行时状态快照，非可用开关。</Hint>
        </>
      );
    }
    case 'blocker': {
      const blocker = blockers[detail.index];
      if (!blocker) return <p className="muted">未找到该 blocker。</p>;
      return (
        <>
          <KV
            k="severity"
            v={<Badge tone={blocker.severity === 'error' ? 'unsupported' : 'planned'} text={blocker.severity || '—'} />}
          />
          <KV k="code" v={blocker.code || '—'} code />
          <div className="sub-title">message</div>
          <div className="drawer-text">{blocker.message || '—'}</div>
          {Object.keys(blocker.extra).length > 0 && (
            <>
              <div className="sub-title">附加字段</div>
              {Object.entries(blocker.extra).map(([key, value]) => (
                <KV key={key} k={key} v={value} code />
              ))}
            </>
          )}
        </>
      );
    }
    case 'log': {
      return (
        <>
          <KV k="行号" v={`${detail.index + 1}`} />
          <div className="sub-title">完整日志行</div>
          <pre className="log-full">{detail.line}</pre>
        </>
      );
    }
    default:
      return null;
  }
}

/** L3 detail layer: a right-hand drawer, so the main HUD panel never blows up. */
export function DetailDrawer(props: DetailDrawerProps): ReactElement {
  return (
    <aside className="detail-drawer">
      <header className="detail-header">
        <span className="detail-title">{titleFor(props.detail)}</span>
        <button
          type="button"
          className="icon-btn"
          aria-label="关闭详情"
          onClick={props.onClose}
        >
          ✕
        </button>
      </header>
      <div className="detail-body">{renderBody(props)}</div>
    </aside>
  );
}
