import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { CSSProperties, ReactElement } from 'react';
import { createPortal } from 'react-dom';
import type { DropdownOption } from '../hud/types.js';

/**
 * Custom DOM listbox. NEVER a native <select>: an OS-level popup composited
 * over a WebGPU canvas makes the picture drift. The menu is a DOM element
 * portaled to <body> with position:fixed so it is never clipped by the HUD's
 * scrolling body, but it is visually anchored to (and constrained by) the HUD
 * panel: same width as the button, flipped upward when the viewport bottom is
 * near, and never allowed past the right edge.
 */
interface ComboboxProps {
  readonly id: string;
  readonly label: string;
  readonly value: string;
  readonly options: readonly DropdownOption[];
  readonly open: boolean;
  readonly searchable: boolean;
  readonly onToggle: (id: string) => void;
  readonly onClose: () => void;
  readonly onSelect: (value: string) => void;
}

interface Anchor {
  readonly left: number;
  readonly top: number;
  readonly bottom: number;
  readonly width: number;
  readonly below: number;
  readonly above: number;
}

export function Combobox(props: ComboboxProps): ReactElement {
  const { id, label, value, options, open, searchable, onToggle, onClose, onSelect } = props;
  const buttonRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const [anchor, setAnchor] = useState<Anchor | null>(null);
  const [query, setQuery] = useState('');

  useLayoutEffect(() => {
    if (!open) {
      setAnchor(null);
      setQuery('');
      return;
    }
    const el = buttonRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const maxLeft = window.innerWidth - rect.width - 8;
    setAnchor({
      left: Math.max(8, Math.min(rect.left, maxLeft)),
      top: rect.bottom,
      bottom: rect.top,
      width: rect.width,
      below: window.innerHeight - rect.bottom,
      above: rect.top,
    });
  }, [open]);

  /* A fixed menu must not stay glued to a scrolling button. Close it when any
   * scroll happens outside the menu itself, and on viewport resize. */
  useEffect(() => {
    if (!open) return;
    const onScroll = (event: Event): void => {
      const target = event.target;
      if (target instanceof Node && menuRef.current?.contains(target)) return;
      onClose();
    };
    window.addEventListener('scroll', onScroll, true);
    window.addEventListener('resize', onClose);
    return () => {
      window.removeEventListener('scroll', onScroll, true);
      window.removeEventListener('resize', onClose);
    };
  }, [open, onClose]);

  const current = options.find((option) => option.value === value);
  const needle = query.trim().toLowerCase();
  const filtered = needle === ''
    ? options
    : options.filter((option) => `${option.value} ${option.label}`.toLowerCase().includes(needle));

  const dropUp = anchor !== null && anchor.below < 190 && anchor.above > anchor.below;
  const menuStyle: CSSProperties = anchor === null
    ? { display: 'none' }
    : {
        left: anchor.left,
        width: anchor.width,
        maxHeight: Math.max(120, Math.min(240, (dropUp ? anchor.above : anchor.below) - 12)),
        ...(dropUp
          ? { bottom: window.innerHeight - anchor.bottom + 3 }
          : { top: anchor.top + 3 }),
      };

  const menu = open && anchor !== null
    ? createPortal(
        <div className="combobox-menu" ref={menuRef} role="listbox" style={menuStyle}>
          {searchable && (
            <input
              className="combobox-search"
              type="text"
              value={query}
              placeholder="过滤信号…"
              autoFocus
              aria-label={`过滤 ${label}`}
              onChange={(event) => setQuery(event.currentTarget.value)}
              onKeyDown={(event) => {
                if (event.key === 'Escape') onClose();
                if (event.key === 'Enter') {
                  const first = filtered[0];
                  if (first && !(first.disabled ?? false)) {
                    onSelect(first.value);
                    onClose();
                  }
                }
              }}
            />
          )}
          <div className="combobox-options">
            {filtered.length === 0 && <div className="combobox-empty">无匹配项</div>}
            {filtered.map((option) => (
              <button
                type="button"
                key={option.value}
                role="option"
                aria-selected={option.value === value}
                disabled={option.disabled ?? false}
                className={`combobox-option ${option.value === value ? 'selected' : ''}`}
                onClick={() => {
                  onSelect(option.value);
                  onClose();
                }}
              >
                {option.label}
              </button>
            ))}
          </div>
        </div>,
        document.body,
      )
    : null;

  return (
    <div className="combobox">
      <span className="field-label">{label}</span>
      <button
        ref={buttonRef}
        type="button"
        className={`combobox-button ${open ? 'open' : ''}`}
        data-combobox-id={id}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => (open ? onClose() : onToggle(id))}
      >
        <span className="combobox-button-label">{current?.label ?? (value || '—')}</span>
        <span className="caret">▾</span>
      </button>
      {menu}
    </div>
  );
}
