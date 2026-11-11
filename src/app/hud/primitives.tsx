import type { ReactNode, ReactElement } from 'react';

/* ------------------------------------------------------------------ *
 * Small presentational building blocks. Dark glass HUD, light high-contrast
 * text, monospace for numbers. All optional props include `| undefined`
 * explicitly so `exactOptionalPropertyTypes` stays happy.
 * ------------------------------------------------------------------ */

interface SectionProps {
  readonly title: string;
  readonly defaultOpen: boolean;
  readonly badge?: string | undefined;
  readonly children: ReactNode;
}

/** L2 collapsible group. Native <details> keeps state without React churn. */
export function Section({ title, defaultOpen, badge, children }: SectionProps): ReactElement {
  return (
    <details className="section" open={defaultOpen}>
      <summary className="section-summary">
        <span className="section-chevron" aria-hidden="true">▸</span>
        <span className="section-title">{title}</span>
        {badge !== undefined && badge !== '' && <span className="section-badge">{badge}</span>}
      </summary>
      <div className="section-body">{children}</div>
    </details>
  );
}

export function Badge({ tone, text }: { tone: string; text: string }): ReactElement {
  return <span className={`badge ${tone}`}>{text}</span>;
}

export function Stat({ label, value, tone }: {
  label: string; value: string; tone?: string | undefined;
}): ReactElement {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className={tone ? `stat-value mono ${tone}` : 'stat-value mono'}>{value}</span>
    </div>
  );
}

export function BigStat({ label, value, sub, tone }: {
  label: string; value: string; sub?: string | undefined; tone?: string | undefined;
}): ReactElement {
  return (
    <div className="big-stat">
      <span className="big-stat-label">{label}</span>
      <span className={tone ? `big-stat-value mono ${tone}` : 'big-stat-value mono'}>{value}</span>
      {sub !== undefined && <span className="big-stat-sub">{sub}</span>}
    </div>
  );
}

export function Slider({ label, value, min, max, step, onChange, format, disabled, title }: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (next: number) => void;
  format?: ((v: number) => string) | undefined;
  disabled?: boolean | undefined;
  title?: string | undefined;
}): ReactElement {
  const shown = format ? format(value) : String(value);
  return (
    <div className="control-row" title={title}>
      <label className="control-label">
        {label}<span className="control-value mono">{disabled ? `${shown} · unsupported` : shown}</span>
      </label>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.currentTarget.value))}
      />
    </div>
  );
}

export function Toggle({ label, checked, onChange, hint, disabled, title }: {
  label: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  hint?: string | undefined;
  disabled?: boolean | undefined;
  title?: string | undefined;
}): ReactElement {
  return (
    <label className="control-row toggle-row" title={title}>
      <span className="control-label">
        {label}
        {hint !== undefined && <span className="control-hint">{hint}</span>}
      </span>
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.currentTarget.checked)}
      />
    </label>
  );
}

export function BtnRow({ children }: { children: ReactNode }): ReactElement {
  return <div className="btn-row">{children}</div>;
}

export function MetaLine({ children }: { children: ReactNode }): ReactElement {
  return <div className="meta-line">{children}</div>;
}

export function Hint({ children }: { children: ReactNode }): ReactElement {
  return <p className="hint">{children}</p>;
}

export function ErrorBox({ children }: { children: ReactNode }): ReactElement {
  return <div className="error-box">{children}</div>;
}

export function KV({ k, v, code }: {
  k: string; v: ReactNode; code?: boolean | undefined;
}): ReactElement {
  return (
    <div className="kv-row">
      <span className="kv-key">{k}</span>
      <span className={code === true ? 'kv-value code' : 'kv-value'}>{v}</span>
    </div>
  );
}

export function ChannelRow({ name, on }: { name: string; on: boolean }): ReactElement {
  return (
    <li className="channel-row">
      <span className="code">{name}</span>
      <span className={on ? 'supported' : 'muted'}>{on ? '开 / on' : '关 / off'}</span>
    </li>
  );
}

export function LinkBtn({ children, onClick }: {
  children: ReactNode; onClick: () => void;
}): ReactElement {
  return (
    <button type="button" className="link-btn" onClick={onClick}>{children}</button>
  );
}
