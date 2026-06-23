// Pure helpers shared by the build-time render and the client-side live fetch.
// No imports — safe to bundle into a browser <script>.

export type Market = 'us' | 'crypto';
export type ReturnEntry = { date: string; us: number | null; crypto: number | null };

export function sortHistory(entries: ReturnEntry[]): ReturnEntry[] {
  return entries
    .slice()
    .sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
}

// Most recent non-null value for a market (handles US weekends/holidays).
export function latest(history: ReturnEntry[], market: Market): { date: string; value: number } | null {
  for (let i = history.length - 1; i >= 0; i--) {
    const v = history[i][market];
    if (v !== null && v !== undefined) return { date: history[i].date, value: v };
  }
  return null;
}

// Last N non-null points, oldest → newest (for sparklines).
export function series(history: ReturnEntry[], market: Market, n = 14): { value: number }[] {
  return history
    .filter((e) => e[market] !== null && e[market] !== undefined)
    .map((e) => ({ value: e[market] as number }))
    .slice(-n);
}

// 0-baseline sparkline geometry in a 100x40 viewBox. null if < 2 points.
export function spark(points: { value: number }[]): { line: string; zero: string } | null {
  if (points.length < 2) return null;
  const vals = points.map((p) => p.value);
  const min = Math.min(...vals, 0);
  const max = Math.max(...vals, 0);
  const span = max - min || 1;
  const x = (i: number) => (i / (points.length - 1)) * 100;
  const y = (v: number) => 38 - ((v - min) / span) * 36;
  const line = points.map((p, i) => `${x(i).toFixed(2)},${y(p.value).toFixed(2)}`).join(' ');
  return { line, zero: y(0).toFixed(2) };
}

export const fmtPct = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(2)}%`;
export const valueClass = (v: number) => (v > 0 ? 'up' : v < 0 ? 'down' : 'flat');
export const arrow = (v: number) => (v > 0 ? '▲' : v < 0 ? '▼' : '—');
export const fmtDate = (s: string) =>
  new Date(s + 'T00:00:00').toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    weekday: 'short',
  });

export const MARKETS: { key: Market; label: string }[] = [
  { key: 'us', label: 'US Equities' },
  { key: 'crypto', label: 'Crypto' },
];

// Inner HTML of a card body — used both at build (set:html) and live (innerHTML),
// so server and client render identically. Content is our own trusted data.
export function cardBodyHTML(cur: { date: string; value: number } | null, points: { value: number }[]): string {
  if (!cur) return '<div class="pnl-empty">no data</div>';
  const s = spark(points);
  const svg = s
    ? `<svg class="pnl-spark" viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true">` +
      `<line x1="0" y1="${s.zero}" x2="100" y2="${s.zero}" stroke="var(--border)" stroke-width="0.5" stroke-dasharray="2 2"/>` +
      `<polyline points="${s.line}" fill="none" stroke="${cur.value >= 0 ? 'var(--pos)' : 'var(--neg)'}" stroke-width="1.4" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/></svg>`
    : '';
  return (
    `<div class="pnl-value ${valueClass(cur.value)}">` +
    `<span style="font-size:0.6em;vertical-align:middle;margin-right:4px">${arrow(cur.value)}</span>${fmtPct(cur.value)}</div>` +
    `<div class="asof">as of ${fmtDate(cur.date)}</div>${svg}`
  );
}

// Rows of the history table (newest first).
export function tableRowsHTML(history: ReturnEntry[]): string {
  const cell = (v: number | null) =>
    v === null || v === undefined
      ? '<td class="na">—</td>'
      : `<td class="${v > 0 ? 'up' : v < 0 ? 'down' : ''}">${fmtPct(v)}</td>`;
  return history
    .slice()
    .reverse()
    .map((r) => `<tr><td>${fmtDate(r.date)}</td>${cell(r.us)}${cell(r.crypto)}</tr>`)
    .join('');
}
