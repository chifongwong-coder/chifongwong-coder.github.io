// Build-time fallback data. The SAME file (public/data/returns.json) is also
// served as a static endpoint and fetched live in the browser — so a visit
// always shows the freshest data, while the build-time copy is the no-JS /
// offline fallback.
import raw from '../../public/data/returns.json';
import { sortHistory, latest as _latest, series as _series, type Market, type ReturnEntry } from '../lib/returns-core';

export type { Market, ReturnEntry };
export { MARKETS as markets } from '../lib/returns-core';

export const history: ReturnEntry[] = sortHistory(raw.entries as ReturnEntry[]);
export const lastUpdated: string =
  (raw as any)._updated ?? history[history.length - 1]?.date ?? '';

export const latest = (market: Market) => _latest(history, market);
export const series = (market: Market, n = 14) => _series(history, market, n);
