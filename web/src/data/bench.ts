// Numbers copied verbatim from bench/quatron-report.md and the README comparison table.
// Hardware: Windows, 16 logical threads, release build with LTO=fat.

export const CORPUS = { bytes: 4_194_366, docs: 3_378 };

export type VocabRow = {
  target: number;
  hash: string;
  startupMs: number;
  single: number;
  parallel: number;
  decode: number;
  vectors: number;
  bpt: number;
  rss: number;
  peak: number;
};

export const VOCABS: VocabRow[] = [
  { target: 65_536, hash: "ff55314c5a9e", startupMs: 409.7, single: 18.14, parallel: 147.09, decode: 1251.39, vectors: 2.11, bpt: 2.82, rss: 59.65, peak: 99.27 },
  { target: 81_920, hash: "59584df15a5a", startupMs: 418.0, single: 19.75, parallel: 151.13, decode: 1268.25, vectors: 2.26, bpt: 2.826, rss: 61.66, peak: 99.48 },
  { target: 97_920, hash: "0dbb0b1caa40", startupMs: 414.5, single: 18.93, parallel: 142.37, decode: 1144.15, vectors: 2.01, bpt: 2.853, rss: 63.0, peak: 100.87 },
];

export type RouteRow = {
  key: string;
  label: { en: string; tr: string };
  engine: string;
  color: string;
  single: number;
  parallel: number;
  decode: number;
  vectors: number;
  bpt: number;
  peak: number;
};

export const ROUTES: RouteRow[] = [
  { key: "auto", label: { en: "auto (mixed)", tr: "auto (karma)" }, engine: "Router", color: "#9b7fed", single: 19.75, parallel: 151.13, decode: 1268.25, vectors: 2.26, bpt: 2.826, peak: 99.48 },
  { key: "tr", label: { en: "tr", tr: "tr" }, engine: "KöktenV2", color: "#ee5c73", single: 154.22, parallel: 419.73, decode: 887.64, vectors: 1.51, bpt: 1.975, peak: 106.84 },
  { key: "en", label: { en: "en", tr: "en" }, engine: "English", color: "#5397eb", single: 70.73, parallel: 301.56, decode: 866.85, vectors: 5.99, bpt: 2.062, peak: 97.57 },
  { key: "rust", label: { en: "rust", tr: "rust" }, engine: "Codex", color: "#00b17a", single: 24.88, parallel: 174.1, decode: 1072.46, vectors: 6.74, bpt: 2.41, peak: 96.42 },
  { key: "python", label: { en: "python", tr: "python" }, engine: "Codex", color: "#00b17a", single: 25.43, parallel: 160.06, decode: 1122.89, vectors: 7.92, bpt: 2.41, peak: 96.68 },
  { key: "math", label: { en: "math", tr: "math" }, engine: "Codex LaTeX", color: "#c48a00", single: 29.46, parallel: 164.86, decode: 1073.01, vectors: 7.53, bpt: 2.275, peak: 96.0 },
  { key: "src", label: { en: "real Rust source", tr: "gerçek Rust kodu" }, engine: "Codex", color: "#00b17a", single: 29.43, parallel: 46.67, decode: 1590.92, vectors: 9.08, bpt: 3.668, peak: 92.91 },
];

export type Contender = "quatron" | "o200k" | "cl100k" | "r50k";

export const CONTENDERS: { key: Contender; name: string; vocab: string; color: string }[] = [
  { key: "quatron", name: "Quatron", vocab: "81.9K", color: "#c084fc" },
  { key: "o200k", name: "tiktoken o200k", vocab: "200K", color: "#71717a" },
  { key: "cl100k", name: "tiktoken cl100k", vocab: "100K", color: "#52525b" },
  { key: "r50k", name: "tiktoken r50k", vocab: "50K", color: "#3f3f46" },
];

export type CompareRow = {
  key: string;
  label: { en: string; tr: string };
  color: string;
  data: Record<Contender, { tokens: number; bpt: number; mbps: number }>;
};

export const COMPARE: CompareRow[] = [
  {
    key: "tr",
    label: { en: "Turkish", tr: "Türkçe" },
    color: "#ee5c73",
    data: {
      quatron: { tokens: 73_471, bpt: 3.29, mbps: 101.2 },
      o200k: { tokens: 56_320, bpt: 4.3, mbps: 19.4 },
      cl100k: { tokens: 81_408, bpt: 2.97, mbps: 18.1 },
      r50k: { tokens: 109_823, bpt: 2.2, mbps: 17.8 },
    },
  },
  {
    key: "en",
    label: { en: "English", tr: "İngilizce" },
    color: "#5397eb",
    data: {
      quatron: { tokens: 38_143, bpt: 5.48, mbps: 112.1 },
      o200k: { tokens: 29_696, bpt: 7.04, mbps: 19.1 },
      cl100k: { tokens: 30_208, bpt: 6.92, mbps: 17.0 },
      r50k: { tokens: 33_023, bpt: 6.33, mbps: 18.2 },
    },
  },
  {
    key: "code",
    label: { en: "Code (Py/Rust)", tr: "Kod (Py/Rust)" },
    color: "#00b17a",
    data: {
      quatron: { tokens: 126_207, bpt: 2.06, mbps: 109.6 },
      o200k: { tokens: 72_192, bpt: 3.61, mbps: 20.2 },
      cl100k: { tokens: 71_680, bpt: 3.63, mbps: 17.0 },
      r50k: { tokens: 112_895, bpt: 2.31, mbps: 16.9 },
    },
  },
  {
    key: "math",
    label: { en: "Math (LaTeX)", tr: "Matematik (LaTeX)" },
    color: "#c48a00",
    data: {
      quatron: { tokens: 81_663, bpt: 2.04, mbps: 81.7 },
      o200k: { tokens: 64_000, bpt: 2.6, mbps: 14.0 },
      cl100k: { tokens: 65_024, bpt: 2.56, mbps: 13.3 },
      r50k: { tokens: 67_327, bpt: 2.48, mbps: 13.8 },
    },
  },
  {
    key: "mixed",
    label: { en: "Mixed (all)", tr: "Karma (hepsi)" },
    color: "#9b7fed",
    data: {
      quatron: { tokens: 81_279, bpt: 2.7, mbps: 87.3 },
      o200k: { tokens: 55_552, bpt: 3.95, mbps: 26.9 },
      cl100k: { tokens: 62_080, bpt: 3.53, mbps: 22.2 },
      r50k: { tokens: 80_639, bpt: 2.72, mbps: 23.0 },
    },
  },
];

/** Quatron speed divided by the fastest tiktoken encoding, per domain. */
export const SPEEDUPS = COMPARE.map((r) => {
  const best = Math.max(r.data.o200k.mbps, r.data.cl100k.mbps, r.data.r50k.mbps);
  return { key: r.key, label: r.label, x: r.data.quatron.mbps / best };
});
export const MIN_SPEEDUP = Math.min(...SPEEDUPS.map((s) => s.x));
export const MAX_SPEEDUP = Math.max(...SPEEDUPS.map((s) => s.x));
