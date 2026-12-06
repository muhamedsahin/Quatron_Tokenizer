import { AnimatePresence, motion } from "motion/react";
import { ArrowUpRight, CheckCircle2, Cpu, Gauge, MemoryStick, Route as RouteIcon, Table2, Timer } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import { REPO } from "../components/Nav";
import { Counter, PageHero, Reveal, SectionHead } from "../components/ui";
import { COMPARE, CONTENDERS, CORPUS, ROUTES, SPEEDUPS, VOCABS, type Contender } from "../data/bench";
import { useLang, type Text } from "../i18n";

const ease = [0.22, 1, 0.36, 1] as const;

function Tabs<T extends string>({ value, options, onChange, layoutId }: { value: T; options: { k: T; label: string }[]; onChange: (v: T) => void; layoutId: string }) {
  return (
    <div className="thin-scroll flex max-w-full gap-1 overflow-x-auto rounded-xl bg-white/[0.03] p-1 ring-1 ring-white/[0.07]">
      {options.map((o) => (
        <button
          key={o.k}
          onClick={() => onChange(o.k)}
          aria-pressed={o.k === value}
          className={`relative rounded-lg px-3.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${o.k === value ? "text-white" : "text-zinc-500 hover:text-zinc-300"}`}
        >
          {o.k === value && <motion.span layoutId={layoutId} className="absolute inset-0 -z-10 rounded-lg bg-white/[0.09] ring-1 ring-white/10" transition={{ type: "spring", bounce: 0.2, duration: 0.45 }} />}
          {o.label}
        </button>
      ))}
    </div>
  );
}

type Bar = { key: string; label: string; sub?: string; value: number; color: string; strong?: boolean; tip: ReactNode };

/** Horizontal bars: ≤24px thick, 4px rounded data end, value at the tip, hover tooltip. */
function HBars({ rows, format, max }: { rows: Bar[]; format: (v: number) => string; max?: number }) {
  const top = max ?? Math.max(...rows.map((r) => r.value)) * 1.08;
  const [hover, setHover] = useState<string | null>(null);
  return (
    <div className="relative" role="list">
      {/* gridlines */}
      <div className="pointer-events-none absolute inset-y-0 right-24 left-[12rem] hidden sm:block">
        {[0, 0.25, 0.5, 0.75, 1].map((g) => (
          <span key={g} className="absolute inset-y-0 w-px bg-white/[0.05]" style={{ left: `${g * 100}%` }} />
        ))}
      </div>
      <div className="space-y-2.5">
        {rows.map((r) => (
          <div
            key={r.key}
            role="listitem"
            tabIndex={0}
            onMouseEnter={() => setHover(r.key)}
            onMouseLeave={() => setHover(null)}
            onFocus={() => setHover(r.key)}
            onBlur={() => setHover(null)}
            className={`relative grid grid-cols-[1fr_auto] items-center gap-x-2 gap-y-1 rounded-xl py-1.5 pr-2 outline-none transition-colors sm:grid-cols-[11.5rem_1fr_6rem] ${hover === r.key ? "bg-white/[0.03]" : ""}`}
          >
            <div className="truncate pl-2 text-sm">
              <span className={r.strong ? "font-semibold text-white" : "text-zinc-300"}>{r.label}</span>
              {r.sub && <span className="ml-1.5 font-mono text-[11px] text-zinc-600">{r.sub}</span>}
            </div>
            <div className="relative order-last col-span-2 ml-2 h-6 sm:order-none sm:col-span-1 sm:ml-0">
              <motion.div
                className="absolute top-0 left-0 h-[22px] rounded-r-[4px]"
                style={{ background: r.color, boxShadow: r.strong ? `0 0 28px -6px ${r.color}` : undefined }}
                initial={{ width: 0 }}
                animate={{ width: `${Math.max(0.6, (r.value / top) * 100)}%` }}
                transition={{ duration: 0.9, ease }}
              />
            </div>
            <div className="text-right font-mono text-sm text-zinc-200 tabular-nums">{format(r.value)}</div>
            <AnimatePresence>
              {hover === r.key && (
                <motion.div
                  initial={{ opacity: 0, y: 4 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.15 }}
                  className="glass pointer-events-none absolute right-2 bottom-full z-20 mb-1 rounded-xl px-3 py-2 text-xs text-zinc-300 shadow-xl sm:right-24"
                >
                  {r.tip}
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        ))}
      </div>
    </div>
  );
}

function Methodology() {
  const { t, fmt } = useLang();
  const chips = [
    { icon: Cpu, v: t({ en: "Windows · 16 logical threads", tr: "Windows · 16 mantıksal iş parçacığı" }) },
    { icon: Gauge, v: "release · LTO=fat" },
    { icon: Timer, v: t({ en: "median of 5 runs", tr: "5 koşunun medyanı" }) },
    { icon: MemoryStick, v: t({ en: `${fmt(CORPUS.bytes / 1048576, 2)} MB mixed corpus · ${fmt(CORPUS.docs)} docs`, tr: `${fmt(CORPUS.bytes / 1048576, 2)} MB karma derlem · ${fmt(CORPUS.docs)} belge` }) },
    { icon: CheckCircle2, v: t({ en: "100% lossless on every run", tr: "Her koşuda %100 kayıpsız" }) },
  ];
  return (
    <div className="mt-10 flex flex-wrap gap-2">
      {chips.map((c, i) => (
        <motion.span key={i} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.45 + i * 0.06 }} className="glass inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs text-zinc-300">
          <c.icon className="h-3.5 w-3.5 text-violet-300" />
          {c.v}
        </motion.span>
      ))}
    </div>
  );
}

type Metric = "mbps" | "tokens" | "bpt";

function VsTiktoken() {
  const { t, fmt } = useLang();
  const [dom, setDom] = useState(COMPARE[0].key);
  const [metric, setMetric] = useState<Metric>("mbps");
  const [table, setTable] = useState(false);
  const row = COMPARE.find((r) => r.key === dom)!;
  const q = row.data.quatron;
  const bestTik = Math.max(row.data.o200k.mbps, row.data.cl100k.mbps, row.data.r50k.mbps);
  const speed = q.mbps / bestTik;
  const vsCl = (q.tokens - row.data.cl100k.tokens) / row.data.cl100k.tokens;
  const trRow = COMPARE[0].data;
  const trGain = ((trRow.cl100k.tokens - trRow.quatron.tokens) / trRow.cl100k.tokens) * 100;

  const metricText: Record<Metric, Text> = {
    mbps: { en: "Throughput · MB/s (higher is faster)", tr: "Hız · MB/sn (yüksek = hızlı)" },
    tokens: { en: "Token count (lower is denser)", tr: "Token sayısı (düşük = yoğun)" },
    bpt: { en: "Bytes per token (higher is denser)", tr: "Token başına bayt (yüksek = yoğun)" },
  };

  const rows: Bar[] = CONTENDERS.map((c) => {
    const d = row.data[c.key as Contender];
    return {
      key: c.key,
      label: c.name,
      sub: c.vocab,
      value: d[metric],
      color: c.color,
      strong: c.key === "quatron",
      tip: (
        <div className="space-y-0.5 font-mono">
          <div className="font-sans font-semibold text-white">
            {c.name} · {t(row.label)}
          </div>
          <div>{fmt(d.mbps, 1)} MB/s</div>
          <div>
            {fmt(d.tokens)} tokens · {fmt(d.bpt, 2)} B/tok
          </div>
        </div>
      ),
    };
  });

  return (
    <section className="mx-auto max-w-6xl px-6 py-20">
      <SectionHead
        kicker={t({ en: "Head to head", tr: "Kafa kafaya" })}
        title={t({ en: "Quatron vs tiktoken.", tr: "Quatron ve tiktoken." })}
        accent={t({ en: "Same machine, same text.", tr: "Aynı makine, aynı metin." })}
        desc={t({
          en: "Python batch encoding: Quatron encode_batch against tiktoken encode_ordinary_batch with 8 threads. Every Quatron run was verified to round-trip byte for byte.",
          tr: "Python toplu kodlama: Quatron encode_batch ile 8 iş parçacıklı tiktoken encode_ordinary_batch karşılaştırıldı. Her Quatron koşusunun bayt bayt geri döndüğü doğrulandı.",
        })}
      />

      <Reveal delay={0.1} className="mt-12">
        <div className="card p-5 sm:p-8">
          {/* one filter row above the chart */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <Tabs layoutId="cmp-dom" value={dom} onChange={setDom} options={COMPARE.map((r) => ({ k: r.key, label: t(r.label) }))} />
            <Tabs
              layoutId="cmp-metric"
              value={metric}
              onChange={setMetric}
              options={[
                { k: "mbps", label: "MB/s" },
                { k: "tokens", label: t({ en: "Tokens", tr: "Token" }) },
                { k: "bpt", label: t({ en: "Bytes/token", tr: "Bayt/token" }) },
              ]}
            />
          </div>

          <div className="mt-8 grid gap-8 lg:grid-cols-[1fr_260px]">
            <div>
              <div className="mb-4 text-sm text-zinc-500">{t(metricText[metric])}</div>
              <HBars
                rows={rows}
                format={(v) => (metric === "mbps" ? fmt(v, 1) : metric === "bpt" ? fmt(v, 2) : fmt(v))}
              />
            </div>
            <div className="grid content-start gap-3">
              <div className="rounded-2xl border border-violet-400/20 bg-violet-500/[0.07] p-5">
                <div className="text-xs text-violet-200/80">{t({ en: "vs. fastest tiktoken", tr: "en hızlı tiktoken’a göre" })}</div>
                <motion.div key={dom} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="mt-1 text-5xl font-semibold tracking-tight text-white">
                  {fmt(speed, 1)}×
                </motion.div>
                <div className="mt-1 text-sm text-zinc-400">{t({ en: "faster", tr: "daha hızlı" })}</div>
              </div>
              <div className="rounded-2xl border border-white/[0.07] bg-white/[0.02] p-5">
                <div className="text-xs text-zinc-500">{t({ en: "Tokens vs. cl100k_base", tr: "cl100k_base’e göre token" })}</div>
                <motion.div key={`${dom}-cl`} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="mt-1 text-3xl font-semibold tracking-tight text-white">
                  {vsCl < 0 ? "−" : "+"}
                  {fmt(Math.abs(vsCl) * 100, 1)}%
                </motion.div>
                <div className="mt-1 text-sm text-zinc-400">
                  {vsCl < 0
                    ? t({ en: "fewer tokens for the same text", tr: "aynı metin için daha az token" })
                    : t({ en: "more tokens, by design (see note)", tr: "daha fazla token, bilinçli tercih (nota bak)" })}
                </div>
              </div>
            </div>
          </div>

          <div className="mt-8 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-5">
            <p className="max-w-3xl text-sm leading-6 text-zinc-500">
              <b className="font-semibold text-zinc-300">{t({ en: "Design note:", tr: "Tasarım notu:" })}</b>{" "}
              {t({
                en: `on English, code and math, Quatron deliberately splits roots, affixes and single digits instead of merging them into opaque multi-character blobs. It trades raw density for compositional pieces and 20-channel conditioning. On Turkish it still uses ${fmt(trGain, 1)}% fewer tokens than cl100k.`,
                tr: `İngilizce, kod ve matematikte Quatron kökleri, ekleri ve tek rakamları anlamsız çok karakterli parçalara birleştirmek yerine bilerek ayırır. Ham yoğunluk yerine birleşimsel parçaları ve 20 kanallı koşullamayı seçer. Türkçede yine de cl100k’dan %${fmt(trGain, 1)} daha az token kullanır.`,
              })}
            </p>
            <button onClick={() => setTable((v) => !v)} className="flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs text-zinc-400 ring-1 ring-white/10 hover:text-white">
              <Table2 className="h-3.5 w-3.5" />
              {table ? t({ en: "Hide table", tr: "Tabloyu gizle" }) : t({ en: "Show all numbers", tr: "Tüm sayıları göster" })}
            </button>
          </div>

          <AnimatePresence>
            {table && (
              <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="overflow-hidden">
                <div className="thin-scroll mt-5 overflow-x-auto">
                  <table className="w-full min-w-[720px] text-left text-sm">
                    <thead>
                      <tr className="border-b border-white/10 text-xs text-zinc-500">
                        <th className="py-2 pr-4 font-medium">{t({ en: "Domain", tr: "Alan" })}</th>
                        {CONTENDERS.map((c) => (
                          <th key={c.key} className="py-2 pr-4 text-right font-medium">
                            {c.name} <span className="text-zinc-600">({c.vocab})</span>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {COMPARE.map((r) => (
                        <tr key={r.key} className="border-b border-white/[0.05]">
                          <td className="py-2.5 pr-4 text-zinc-300">{t(r.label)}</td>
                          {CONTENDERS.map((c) => {
                            const d = r.data[c.key];
                            return (
                              <td key={c.key} className={`py-2.5 pr-4 text-right font-mono text-xs tabular-nums ${c.key === "quatron" ? "text-white" : "text-zinc-400"}`}>
                                {fmt(d.tokens)} · {fmt(d.bpt, 2)} B/t · {fmt(d.mbps, 1)} MB/s
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </Reveal>

      <div className="mt-6 grid grid-cols-2 gap-3 md:grid-cols-5">
        {SPEEDUPS.map((s, i) => (
          <Reveal key={s.key} delay={i * 0.05}>
            <button onClick={() => setDom(s.key)} className={`card w-full px-5 py-5 text-left transition ${dom === s.key ? "ring-1 ring-violet-400/40" : "hover:border-white/15"}`}>
              <div className="text-xs text-zinc-500">{t(s.label)}</div>
              <div className="mt-1 text-3xl font-semibold tracking-tight text-white">
                <Counter to={s.x} digits={1} suffix="×" />
              </div>
              <div className="mt-0.5 text-xs text-zinc-600">{t({ en: "faster", tr: "daha hızlı" })}</div>
            </button>
          </Reveal>
        ))}
      </div>
    </section>
  );
}

type VMetric = "parallel" | "single" | "decode" | "bpt" | "rss" | "peak" | "startupMs";

function VocabTargets() {
  const { t, fmt } = useLang();
  const [m, setM] = useState<VMetric>("parallel");
  const opts: { k: VMetric; label: string; unit: string; digits: number }[] = [
    { k: "parallel", label: t({ en: "Parallel 16T", tr: "Paralel 16T" }), unit: "MB/s", digits: 1 },
    { k: "single", label: t({ en: "Single thread", tr: "Tek iş parçacığı" }), unit: "MB/s", digits: 2 },
    { k: "decode", label: "Decode", unit: "MB/s", digits: 0 },
    { k: "bpt", label: t({ en: "Bytes/token", tr: "Bayt/token" }), unit: "B/tok", digits: 3 },
    { k: "rss", label: t({ en: "Loaded RSS", tr: "Yüklü RSS" }), unit: "MB", digits: 2 },
    { k: "peak", label: t({ en: "Peak RSS", tr: "Tepe RSS" }), unit: "MB", digits: 2 },
    { k: "startupMs", label: t({ en: "Startup", tr: "Başlatma" }), unit: "ms", digits: 1 },
  ];
  const o = opts.find((x) => x.k === m)!;
  const max = Math.max(...VOCABS.map((v) => v[m])) * 1.12;
  return (
    <section className="mx-auto max-w-6xl px-6 py-20">
      <SectionHead
        kicker={t({ en: "Rust CLI · quatron bench", tr: "Rust CLI · quatron bench" })}
        title={t({ en: "Three vocabularies.", tr: "Üç sözlük." })}
        accent={t({ en: "Pick your trade-off.", tr: "Dengeni seç." })}
        desc={t({
          en: "All three targets on the same 4 MB mixed corpus with automatic routing. The default 81,920 is the fastest; 97,920 compresses the most; 65,536 has the smallest footprint.",
          tr: "Üç hedef de aynı 4 MB karma derlemde otomatik yönlendirmeyle ölçüldü. Varsayılan 81.920 en hızlısı; 97.920 en çok sıkıştıranı; 65.536 en küçük ayak izine sahip.",
        })}
      />
      <Reveal delay={0.1} className="mt-12">
        <div className="card p-5 sm:p-8">
          <Tabs layoutId="voc-metric" value={m} onChange={setM} options={opts.map((x) => ({ k: x.k, label: x.label }))} />
          <div className="mt-8 grid gap-10 lg:grid-cols-[1fr_1.1fr]">
            {/* columns: single series → one color */}
            <div className="relative flex h-72 items-end justify-around gap-6 border-b border-white/10 px-4">
              {[0.25, 0.5, 0.75].map((g) => (
                <span key={g} className="pointer-events-none absolute inset-x-0 h-px bg-white/[0.05]" style={{ bottom: `${g * 100}%` }} />
              ))}
              {VOCABS.map((v) => (
                <div key={v.target} className="group relative flex h-full w-16 flex-col items-center justify-end sm:w-20">
                  <motion.div key={`${m}-${v.target}`} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="mb-2 font-mono text-sm text-white tabular-nums">
                    {fmt(v[m], o.digits)}
                  </motion.div>
                  <motion.div
                    className="w-full max-w-[24px] rounded-t-[4px] sm:max-w-[24px]"
                    style={{ background: v.target === 81920 ? "#a78bfa" : "#7c6bc4" }}
                    initial={{ height: 0 }}
                    animate={{ height: `${(v[m] / max) * 100}%` }}
                    transition={{ duration: 0.8, ease }}
                  />
                  <div className="absolute -bottom-8 font-mono text-xs whitespace-nowrap text-zinc-400">{v.target.toLocaleString("en-US")}</div>
                </div>
              ))}
            </div>
            <div className="thin-scroll overflow-x-auto pt-2 lg:pt-0">
              <table className="w-full min-w-[420px] text-sm">
                <thead>
                  <tr className="border-b border-white/10 text-left text-xs text-zinc-500">
                    <th className="py-2 pr-3 font-medium">{t({ en: "Metric", tr: "Ölçüt" })}</th>
                    {VOCABS.map((v) => (
                      <th key={v.target} className="py-2 pr-3 text-right font-mono font-medium">
                        {v.target.toLocaleString("en-US")}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {opts.map((x) => (
                    <tr key={x.k} onClick={() => setM(x.k)} className={`cursor-pointer border-b border-white/[0.05] transition-colors ${x.k === m ? "bg-violet-500/[0.07]" : "hover:bg-white/[0.02]"}`}>
                      <td className="py-2.5 pr-3 text-zinc-300">
                        {x.label} <span className="text-xs text-zinc-600">{x.unit}</span>
                      </td>
                      {VOCABS.map((v) => (
                        <td key={v.target} className="py-2.5 pr-3 text-right font-mono text-xs text-zinc-200 tabular-nums">
                          {fmt(v[x.k], x.digits)}
                        </td>
                      ))}
                    </tr>
                  ))}
                  <tr>
                    <td className="py-2.5 pr-3 text-zinc-300">SHA-256</td>
                    {VOCABS.map((v) => (
                      <td key={v.target} className="py-2.5 pr-3 text-right font-mono text-[11px] text-zinc-500">
                        {v.hash}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
          <div className="h-8" />
        </div>
      </Reveal>
    </section>
  );
}

type RMetric = "parallel" | "single" | "decode" | "vectors" | "bpt" | "peak";

function Routes() {
  const { t, fmt } = useLang();
  const [m, setM] = useState<RMetric>("parallel");
  const opts: { k: RMetric; label: string; unit: string; digits: number }[] = [
    { k: "parallel", label: t({ en: "Parallel 16T", tr: "Paralel 16T" }), unit: "MB/s", digits: 1 },
    { k: "single", label: t({ en: "Single thread", tr: "Tek iş parçacığı" }), unit: "MB/s", digits: 1 },
    { k: "decode", label: "Decode", unit: "MB/s", digits: 0 },
    { k: "vectors", label: t({ en: "20-ch vectors", tr: "20 kanal vektör" }), unit: "MB/s", digits: 2 },
    { k: "bpt", label: t({ en: "Bytes/token", tr: "Bayt/token" }), unit: "B/tok", digits: 3 },
    { k: "peak", label: t({ en: "Peak RSS", tr: "Tepe RSS" }), unit: "MB", digits: 1 },
  ];
  const o = opts.find((x) => x.k === m)!;
  const engines = [
    { k: "Router", c: "#9b7fed", l: t({ en: "Router (auto)", tr: "Yönlendirici (auto)" }) },
    { k: "KöktenV2", c: "#ee5c73", l: "KöktenV2" },
    { k: "English", c: "#5397eb", l: "EnglishTokenizer" },
    { k: "Codex", c: "#00b17a", l: "CodexTokenizer" },
    { k: "Codex LaTeX", c: "#c48a00", l: "Codex LaTeX" },
  ];
  const rows: Bar[] = useMemo(
    () =>
      ROUTES.map((r) => ({
        key: r.key,
        label: t(r.label),
        sub: r.key === "src" ? "157 KB" : undefined,
        value: r[m],
        color: r.color,
        strong: r.key === "auto",
        tip: (
          <div className="space-y-0.5 font-mono">
            <div className="font-sans font-semibold text-white">
              {t(r.label)} · {r.engine}
            </div>
            <div>
              1T {fmt(r.single, 1)} · 16T {fmt(r.parallel, 1)} MB/s
            </div>
            <div>
              decode {fmt(r.decode, 0)} MB/s · {fmt(r.bpt, 3)} B/tok
            </div>
          </div>
        ),
      })),
    [m, t, fmt],
  );
  return (
    <section className="mx-auto max-w-6xl px-6 py-20">
      <SectionHead
        kicker={t({ en: "81,920 vocabulary", tr: "81.920 sözlük" })}
        title={t({ en: "Every route,", tr: "Her yönlendirme," })}
        accent={t({ en: "measured.", tr: "ölçüldü." })}
        desc={t({
          en: "The same corpus forced through each engine, plus real Rust source code from quatron-core. Forcing one engine on mixed text is fast but wasteful: auto routing improves bytes per token by 17–43%.",
          tr: "Aynı derlem her motordan zorla geçirildi; ayrıca quatron-core’un gerçek Rust kaynak kodu ölçüldü. Karma metni tek motora zorlamak hızlıdır ama israftır: otomatik yönlendirme token başına baytı %17–43 iyileştirir.",
        })}
      />
      <Reveal delay={0.1} className="mt-12">
        <div className="card p-5 sm:p-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <Tabs layoutId="route-metric" value={m} onChange={setM} options={opts.map((x) => ({ k: x.k, label: x.label }))} />
          </div>
          <div className="mt-8 mb-4 text-sm text-zinc-500">
            {o.label} · {o.unit}
          </div>
          <HBars rows={rows} format={(v) => fmt(v, o.digits)} />
          <div className="mt-6 flex flex-wrap gap-x-5 gap-y-2 border-t border-white/[0.06] pt-5">
            {engines.map((e) => (
              <span key={e.k} className="flex items-center gap-2 text-xs text-zinc-400">
                <span className="h-2.5 w-2.5 rounded-[3px]" style={{ background: e.c }} />
                {e.l}
              </span>
            ))}
          </div>
        </div>
      </Reveal>
    </section>
  );
}

function Findings() {
  const { t } = useLang();
  const items = [
    {
      icon: RouteIcon,
      v: "17–43%",
      title: t({ en: "Router compression gain", tr: "Yönlendirici sıkıştırma kazancı" }),
      body: t({ en: "Auto routing beats forcing any single engine on mixed text (2.826 vs 1.975–2.410 bytes/token).", tr: "Karma metinde otomatik yönlendirme, tek motora zorlamaktan iyidir (2,826 / 1,975–2,410 bayt/token)." }),
    },
    {
      icon: MemoryStick,
      v: "61.7 MB",
      title: t({ en: "All three engines loaded", tr: "Üç motor birden yüklü" }),
      body: t({ en: "Reduced vocabularies, flat O(1) lookup tables and one surface pool are shared through Arc. Peak stays near 100 MB.", tr: "İndirgenmiş sözlükler, düz O(1) arama tabloları ve tek yüzey havuzu Arc ile paylaşılır. Tepe değer 100 MB civarında kalır." }),
    },
    {
      icon: Gauge,
      v: "1.27–1.59 GB/s",
      title: t({ en: "Decode throughput", tr: "Decode hızı" }),
      body: t({ en: "decode_into writes into one pre-allocated buffer with fixed-width copies from a padded surface pool.", tr: "decode_into, dolgulu yüzey havuzundan sabit genişlikli kopyalarla tek bir önceden ayrılmış tampona yazar." }),
    },
  ];
  const gates = [
    ["Clippy", "cargo clippy … -D warnings", t({ en: "0 warnings", tr: "0 uyarı" })],
    [t({ en: "Rust tests", tr: "Rust testleri" }), "cargo test --release --workspace", "13/13"],
    [t({ en: "Python tests", tr: "Python testleri" }), "maturin build + pytest", "7/7"],
    ["Benchmark", "quatron bench --repeat 5 --json", t({ en: "100% lossless", tr: "%100 kayıpsız" })],
  ];
  return (
    <section className="mx-auto max-w-6xl px-6 py-20">
      <div className="grid gap-5 md:grid-cols-3">
        {items.map((it, i) => (
          <Reveal key={i} delay={i * 0.06}>
            <div className="card h-full p-7">
              <it.icon className="h-5 w-5 text-violet-300" />
              <div className="mt-5 text-4xl font-semibold tracking-tight text-white">{it.v}</div>
              <div className="mt-2 font-semibold text-zinc-200">{it.title}</div>
              <p className="mt-2 text-sm leading-6 text-zinc-500">{it.body}</p>
            </div>
          </Reveal>
        ))}
      </div>
      <Reveal delay={0.1} className="mt-6">
        <div className="card p-6 sm:p-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-lg font-semibold text-white">{t({ en: "Acceptance gates", tr: "Kabul kapıları" })}</h3>
            <a href={`${REPO}/blob/main/bench/quatron-report.md`} target="_blank" rel="noreferrer" className="group inline-flex items-center gap-1.5 text-sm text-zinc-400 hover:text-white">
              {t({ en: "Full measurement report", tr: "Tam ölçüm raporu" })}
              <ArrowUpRight className="h-4 w-4 transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
            </a>
          </div>
          <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {gates.map(([k, cmd, v]) => (
              <div key={k} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                <div className="flex items-center gap-2 text-sm font-medium text-white">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  {k}
                </div>
                <div className="mt-2 font-mono text-[11px] text-zinc-500">{cmd}</div>
                <div className="mt-2 text-lg font-semibold text-emerald-300">{v}</div>
              </div>
            ))}
          </div>
        </div>
      </Reveal>
    </section>
  );
}

export default function Benchmarks() {
  const { t } = useLang();
  return (
    <>
      <PageHero
        kicker={t({ en: "Performance", tr: "Performans" })}
        title={t({ en: "Benchmarks,", tr: "Benchmarklar," })}
        accent={t({ en: "measured, not promised.", tr: "vaat değil, ölçüm." })}
        desc={t({
          en: "Throughput, compression and memory on real hardware. Hover a bar for details, switch metrics, or open the raw numbers.",
          tr: "Gerçek donanımda hız, sıkıştırma ve bellek. Ayrıntı için bir çubuğun üstüne gel, ölçütü değiştir ya da ham sayıları aç.",
        })}
      >
        <Methodology />
      </PageHero>
      <VsTiktoken />
      <VocabTargets />
      <Routes />
      <Findings />
    </>
  );
}
