/**
 * Deterministic canonical JSON used for configHash / sceneHash / replayHash.
 * Keys are sorted recursively; -0 is normalised to 0; non-finite numbers are
 * rejected instead of being silently serialised as null.
 */
export function stableStringify(value: unknown): string {
  return stringify(value, '$');
}

function stringify(value: unknown, path: string): string {
  if (value === null) return 'null';
  if (typeof value === 'boolean' || typeof value === 'string') return JSON.stringify(value);
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new Error(`non-finite number at ${path}`);
    return JSON.stringify(Object.is(value, -0) ? 0 : value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((entry, i) => stringify(entry, `${path}[${i}]`)).join(',')}]`;
  }
  if (typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, v]) => v !== undefined)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
    return `{${entries
      .map(([k, v]) => `${JSON.stringify(k)}:${stringify(v, `${path}.${k}`)}`)
      .join(',')}}`;
  }
  throw new Error(`unsupported value at ${path}: ${typeof value}`);
}

/** Deep merge of plain objects. Arrays and scalars are replaced, not merged. */
export function deepMerge<T>(base: T, override: unknown): T {
  if (!isPlainObject(base) || !isPlainObject(override)) return base;
  const result: Record<string, unknown> = { ...base };
  for (const [key, value] of Object.entries(override)) {
    if (!(key in base)) {
      // Unknown keys are NOT merged away: keep them so strict parsing rejects them.
      result[key] = value;
      continue;
    }
    const current = (base as Record<string, unknown>)[key];
    result[key] = isPlainObject(current) && isPlainObject(value) ? deepMerge(current, value) : value;
  }
  return result as T;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value) as object | null;
  return proto === Object.prototype || proto === null;
}
