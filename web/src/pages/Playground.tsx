import { AnimatePresence, motion } from "motion/react";
import { Check, Copy, Cpu, Eraser, Hash, Loader2, Server, ShieldCheck, Type, TriangleAlert, Zap } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { STATUS_META } from "../components/ChannelMatrix";
import { PageHero, useCopy } from "../components/ui";
import { useLang } from "../i18n";
import { DOMAIN_META, domainOf, tokenize, visible, type Backend, type TokenInfo, type TokenizeResult } from "../lib/tokenize";

// Must match web/scripts/make_snapshots.py → SAMPLES (used as an offline fallback).
const SAMPLES = [
  {
    en: "Mixed",
    tr: "Karma",
    text: "<think>Adım adım düşünelim.</think>\nMerhaba dünya! Tokenizers should understand every language.\n```python\ndef add(a, b):\n    return a + b\n```\n$$x^2 + 123 = 456$$",
  },
  { en: "Turkish", tr: "Türkçe", text: "Gözlükçülerimizden aldığımız kitapları okuyorduk. İstanbul'dakilerden misiniz?" },
  { en: "English", tr: "İngilizce", text: "Unbelievably, the researchers were rethinking how language models read words." },
  { en: "Rust", tr: "Rust", text: '```rust\nfn main() {\n    let total: u32 = (1..=10).sum();\n    println!("{total}");\n}\n```' },
  { en: "Math", tr: "Matematik", text: "$$\\int_0^1 x^2 \\, dx = \\frac{1}{3}$$" },
];

const ROUTES = ["auto", "tr", "en", "python", "rust", "bash", "sql", "js", "c", "math"];
const VOCABS = [65536, 81920, 97920];
const MAX_CHIPS = 3000;

// Value names for the shared core channels (docs/02_CAUSAL_CHANNELS_AND_FILM.md)
const CORE_VALUES: Record<number, string[]> = {
  0: ["tr", "en", "code", "math"],
  1: ["content", "pad", "unk", "bos", "eos", "other_special", "think_open", "think_close"],
  2: ["ascii", "utf8", "partial", "invalid"],
  3: ["other", "lower", "upper", "cap", "camel", "pascal", "snake", "screaming", "digit", "punct", "ws"],
  5: ["continuation", "unit_begin", "multi_unit"],
};
const DOM_NAMES: string[][] = [
  ["UPOS", "CASE", "NUMBER", "PERSON", "NUMBER_PSOR", "PERSON_PSOR", "TENSE", "ASPECT", "MOOD", "EVIDENT", "POLARITY", "VOICE", "VERBFORM", "DERIV"],
  ["LEXEME", "POS", "MORPH", "NOMINAL", "PRONOMINAL", "DEGREE", "VERBFORM", "VP", "ORTH", "SHAPE", "—", "—", "—", "—"],
  ["region", "lex_kind", "lex_subkind", "delim_depth", "indent_depth", "ident_shape", "symbol_role", "event", "closed_kind", "layout", "—", "—", "—", "—"],
];

type View = "tokens" | "ids" | "text";

function BackendBadge({ backend, busy }: { backend: Backend | null; busy: boolean }) {
  const { t } = useLang();
  const meta = {
    api: { icon: Server, label: t({ en: "Python API · local server", tr: "Python API · yerel sunucu" }), c: "text-sky-300" },
    wasm: { icon: Zap, label: t({ en: "Rust → WebAssembly · in your browser", tr: "Rust → WebAssembly · tarayıcında" }), c: "text-emerald-300" },
    snapshot: { icon: Cpu, label: t({ en: "Recorded output (engine offline)", tr: "Kayıtlı çıktı (motor çevrimdışı)" }), c: "text-amber-300" },
  };
  const m = backend ? meta[backend] : null;
  return (
    <span className="glass inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-xs text-zinc-300">
      {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin text-violet-300" /> : m ? <m.icon className={`h-3.5 w-3.5 ${m.c}`} /> : <Cpu className="h-3.5 w-3.5" />}
      {busy && !m ? t({ en: "Loading engine…", tr: "Motor yükleniyor…" }) : m?.label ?? t({ en: "Engine", tr: "Motor" })}
    </span>
  );
}

function Segmented<T extends string | number>({ value, options, onChange, render }: { value: T; options: T[]; onChange: (v: T) => void; render?: (v: T) => string }) {
  const id = useMemo(() => Math.random().toString(36).slice(2), []);
  return (
    <div className="flex rounded-xl bg-white/[0.03] p-1 ring-1 ring-white/[0.07]">
      {options.map((o) => (
        <button
          key={String(o)}
          onClick={() => onChange(o)}
          aria-pressed={o === value}
          className={`relative flex-1 rounded-lg px-3 py-1.5 font-mono text-xs whitespace-nowrap transition-colors ${o === value ? "text-white" : "text-zinc-500 hover:text-zinc-300"}`}
        >
          {o === value && <motion.span layoutId={`seg-${id}`} className="absolute inset-0 -z-10 rounded-lg bg-white/[0.09] ring-1 ring-white/10" transition={{ type: "spring", bounce: 0.2, duration: 0.45 }} />}
          {render ? render(o) : String(o)}
        </button>
      ))}
    </div>
  );
}

function Toggle({ label, on, onChange }: { label: string; on: boolean; onChange: (v: boolean) => void }) {
  return (
    <button onClick={() => onChange(!on)} role="switch" aria-checked={on} className="flex items-center gap-2 font-mono text-xs text-zinc-400 hover:text-white">
      <span className={`relative h-5 w-9 rounded-full transition-colors ${on ? "bg-violet-500" : "bg-white/10"}`}>
        <motion.span layout className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow ${on ? "right-0.5" : "left-0.5"}`} transition={{ type: "spring", bounce: 0.3, duration: 0.35 }} />
      </span>
      {label}
    </button>
  );
}

function Stat({ label, value, sub, ok }: { label: string; value: string; sub?: string; ok?: boolean }) {
  return (
    <div className="rounded-2xl border border-white/[0.07] bg-white/[0.025] px-4 py-3.5">
      <div className="text-[11px] tracking-wide text-zinc-500 uppercase">{label}</div>
      <div className={`mt-1 flex items-center gap-1.5 text-2xl font-semibold tracking-tight ${ok === false ? "text-rose-300" : "text-white"}`}>
        {ok !== undefined && (ok ? <ShieldCheck className="h-5 w-5 text-emerald-400" /> : <TriangleAlert className="h-5 w-5" />)}
        {value}
      </div>
      {sub && <div className="mt-0.5 font-mono text-[11px] text-zinc-600">{sub}</div>}
    </div>
  );
}

function Inspector({ tok, res }: { tok: TokenInfo; res: TokenizeResult }) {
  const { t } = useLang();
  const d = domainOf(tok);
  const domIdx = tok.domain_id === 3 ? 2 : tok.domain_id; // math uses Codex channels
  const valueName = (c: number, v: number) => {
    if (CORE_VALUES[c]) return CORE_VALUES[c][v] ?? String(v);
    return String(v);
  };
  return (
    <motion.div key={tok.index} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }} className="grid gap-5 lg:grid-cols-[260px_1fr]">
      <div className="rounded-2xl border border-white/[0.07] bg-black/20 p-5">
        <div className="text-[11px] tracking-wide text-zinc-500 uppercase">{t({ en: "Selected token", tr: "Seçili token" })}</div>
        <div className="mt-3 inline-block max-w-full rounded-xl border px-3 py-2 font-mono text-2xl break-all whitespace-pre-wrap text-white" style={{ borderColor: `color-mix(in oklab, ${d.color} 55%, transparent)`, background: `color-mix(in oklab, ${d.color} 18%, transparent)` }}>
          {visible(tok.text)}
        </div>
        <dl className="mt-5 grid grid-cols-2 gap-x-4 gap-y-3 font-mono text-xs">
          <dt className="text-zinc-500">ID</dt>
          <dd className="text-right text-white">{tok.id}</dd>
          <dt className="text-zinc-500">{t({ en: "Index", tr: "Sıra" })}</dt>
          <dd className="text-right text-white">#{tok.index}</dd>
          <dt className="text-zinc-500">{t({ en: "Engine", tr: "Motor" })}</dt>
          <dd className="flex items-center justify-end gap-1.5 text-white">
            <span className="h-2 w-2 rounded-full" style={{ background: d.color }} />
            {t(d)}
          </dd>
          <dt className="text-zinc-500">{t({ en: "Bytes", tr: "Bayt" })}</dt>
          <dd className="text-right text-white">
            [{tok.start}, {tok.end})
          </dd>
          <dt className="col-span-2 text-zinc-500">HEX</dt>
          <dd className="col-span-2 rounded-lg bg-white/[0.04] px-2 py-1.5 break-all text-emerald-200">{tok.hex || "—"}</dd>
        </dl>
      </div>
      <div className="rounded-2xl border border-white/[0.07] bg-black/20 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-[11px] tracking-wide text-zinc-500 uppercase">{t({ en: "20 causal channels", tr: "20 nedensel kanal" })}</div>
          <div className="flex flex-wrap gap-3">
            {STATUS_META.map((s, i) => (
              <span key={i} className="flex items-center gap-1.5 text-[11px] text-zinc-500">
                <span className="h-2 w-2 rounded-[2px]" style={{ background: i === 4 ? "transparent" : s.color, boxShadow: i === 4 ? `inset 0 0 0 1px ${s.color}` : i === 3 ? "inset 0 0 0 1px #3f3f46" : undefined }} />
                {t(s)}
              </span>
            ))}
          </div>
        </div>
        <div className="mt-4 grid grid-cols-2 gap-1.5 sm:grid-cols-4">
          {res.channels.map((ch, c) => {
            const st = tok.statuses[c];
            const sm = STATUS_META[st] ?? STATUS_META[3];
            const alias = c >= 6 && !tok.is_special && !tok.is_think ? DOM_NAMES[domIdx]?.[c - 6] : undefined;
            const active = st <= 2;
            return (
              <div
                key={ch.name}
                title={ch.doc}
                className={`rounded-lg border px-2.5 py-2 transition-colors ${active ? "border-white/10 bg-white/[0.04]" : "border-white/[0.04] bg-transparent opacity-50"}`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="truncate font-mono text-[10px] text-zinc-500">{alias && alias !== "—" ? alias : ch.name}</span>
                  <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: st === 4 ? "transparent" : sm.color, boxShadow: st === 4 ? `inset 0 0 0 1px ${sm.color}` : st === 3 ? "inset 0 0 0 1px #52525b" : undefined }} />
                </div>
                <div className="mt-0.5 truncate font-mono text-sm text-white">{st === 3 ? "—" : st === 4 ? "…" : valueName(c, tok.values[c])}</div>
              </div>
            );
          })}
        </div>
      </div>
    </motion.div>
  );
}

export default function Playground() {
  const { t, fmt } = useLang();
  const [text, setText] = useState(SAMPLES[0].text);
  const [target, setTarget] = useState(81920);
  const [domain, setDomain] = useState("auto");
  const [bos, setBos] = useState(false);
  const [eos, setEos] = useState(false);
  const [view, setView] = useState<View>("tokens");
  const [res, setRes] = useState<TokenizeResult | null>(null);
  const [backend, setBackend] = useState<Backend | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState(0);
  const seq = useRef(0);
  const ids = useCopy();

  const run = useCallback(async (args: { text: string; target: number; domain: string; bos: boolean; eos: boolean }, signal: AbortSignal) => {
    const ticket = ++seq.current;
    setBusy(true);
    try {
      const out = await tokenize(args, signal);
      if (ticket !== seq.current) return;
      setRes(out.result);
      setBackend(out.backend);
      setError(null);
      setSelected((s) => Math.min(s, Math.max(0, out.result.tokens.length - 1)));
    } catch (e) {
      if ((e as Error).name === "AbortError" || ticket !== seq.current) return;
      setError((e as Error).message || "error");
    } finally {
      if (ticket === seq.current) setBusy(false);
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    const id = setTimeout(() => run({ text, target, domain, bos, eos }, ctrl.signal), 180);
    return () => {
      clearTimeout(id);
      ctrl.abort();
    };
  }, [text, target, domain, bos, eos, run]);

  const bytes = useMemo(() => new TextEncoder().encode(text).length, [text]);
  const mix = useMemo(() => {
    const counts = [0, 0, 0, 0, 0];
    res?.tokens.forEach((tk) => {
      if (tk.is_special || tk.is_think) counts[4]++;
      else counts[tk.domain_id] = (counts[tk.domain_id] ?? 0) + 1;
    });
    return counts;
  }, [res]);
  const total = res?.tokens.length ?? 0;
  const tok = res?.tokens[selected];

  const onKey = (e: React.KeyboardEvent) => {
    if (!res) return;
    if (e.key === "ArrowRight") setSelected((s) => Math.min(res.tokens.length - 1, s + 1));
    if (e.key === "ArrowLeft") setSelected((s) => Math.max(0, s - 1));
  };

  const activeSample = SAMPLES.findIndex((s) => s.text === text);

  return (
    <>
      <PageHero
        kicker={t({ en: "Interactive lab", tr: "Etkileşimli laboratuvar" })}
        title={t({ en: "Tokenizer", tr: "Tokenizer" })}
        accent={t({ en: "Playground", tr: "Deneme alanı" })}
        desc={t({
          en: "Type anything: Turkish, English, code in fences, LaTeX between $$. Every keystroke runs the real QuatronTokenizer. Click a token to see its bytes and all 20 causal channels.",
          tr: "Ne istersen yaz: Türkçe, İngilizce, çit içinde kod, $$ arasında LaTeX. Her tuş vuruşunda gerçek QuatronTokenizer çalışır. Baytlarını ve 20 nedensel kanalını görmek için bir tokena tıkla.",
        })}
      />

      <section className="mx-auto max-w-6xl px-4 sm:px-6">
        <motion.div initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8, delay: 0.3, ease: [0.22, 1, 0.36, 1] }} className="conic-border rounded-[28px] bg-[#09090f]/90 p-3 backdrop-blur-xl sm:p-5">
          {/* top bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 px-1 pb-4">
            <div className="flex flex-wrap gap-1.5">
              {SAMPLES.map((s, i) => (
                <button
                  key={i}
                  onClick={() => setText(s.text)}
                  className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition ${activeSample === i ? "bg-white text-zinc-950" : "bg-white/[0.04] text-zinc-400 ring-1 ring-white/[0.07] hover:text-white"}`}
                >
                  {t(s)}
                </button>
              ))}
            </div>
            <BackendBadge backend={backend} busy={busy && !res} />
          </div>

          <div className="grid gap-4 lg:grid-cols-[1fr_1.15fr]">
            {/* input */}
            <div className="flex flex-col gap-4">
              <div className="rounded-2xl border border-white/[0.07] bg-black/30 focus-within:border-violet-400/40 focus-within:shadow-[0_0_0_4px_rgb(167_139_250/0.08)]">
                <div className="flex items-center justify-between border-b border-white/[0.06] px-4 py-2.5">
                  <span className="font-mono text-[11px] tracking-[0.18em] text-zinc-500 uppercase">{t({ en: "Input", tr: "Girdi" })}</span>
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[11px] text-zinc-600">
                      {fmt(Array.from(text).length)} {t({ en: "chars", tr: "karakter" })} · {fmt(bytes)} {t({ en: "bytes", tr: "bayt" })}
                    </span>
                    <button onClick={() => setText("")} className="text-zinc-500 hover:text-white" aria-label={t({ en: "Clear", tr: "Temizle" })} title={t({ en: "Clear", tr: "Temizle" })}>
                      <Eraser className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
                <textarea
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  spellCheck={false}
                  placeholder={t({ en: "Type or paste text…", tr: "Metin yaz ya da yapıştır…" })}
                  aria-label={t({ en: "Text to tokenize", tr: "Tokenlara ayrılacak metin" })}
                  className="thin-scroll block max-h-[420px] min-h-[220px] w-full resize-y bg-transparent px-4 py-3.5 font-mono text-[14px] leading-6 text-zinc-100 outline-none placeholder:text-zinc-600"
                />
              </div>

              <div className="grid gap-3 rounded-2xl border border-white/[0.07] bg-white/[0.02] p-4">
                <div className="grid gap-3 sm:grid-cols-[auto_1fr] sm:items-center">
                  <span className="text-xs text-zinc-500">{t({ en: "Vocabulary", tr: "Sözlük" })}</span>
                  <Segmented value={target} options={VOCABS} onChange={setTarget} render={(v) => v.toLocaleString("en-US")} />
                  <span className="text-xs text-zinc-500">{t({ en: "Route", tr: "Yönlendirme" })}</span>
                  <div className="thin-scroll flex gap-1 overflow-x-auto rounded-xl bg-white/[0.03] p-1 ring-1 ring-white/[0.07]">
                    {ROUTES.map((r) => (
                      <button
                        key={r}
                        onClick={() => setDomain(r)}
                        aria-pressed={domain === r}
                        className={`rounded-lg px-2.5 py-1.5 font-mono text-xs whitespace-nowrap transition ${domain === r ? "bg-white/[0.09] text-white ring-1 ring-white/10" : "text-zinc-500 hover:text-zinc-300"}`}
                      >
                        {r}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-5 border-t border-white/[0.06] pt-3">
                  <Toggle label="BOS <s>" on={bos} onChange={setBos} />
                  <Toggle label="EOS </s>" on={eos} onChange={setEos} />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <Stat label={t({ en: "Tokens", tr: "Token" })} value={res ? fmt(res.n_tokens) : "—"} sub={res ? `${fmt(res.vocab_size)} vocab` : undefined} />
                <Stat label={t({ en: "Bytes / token", tr: "Bayt / token" })} value={res ? fmt(res.bytes_per_token, 2) : "—"} sub={res ? `${fmt(res.n_bytes)} ${t({ en: "bytes", tr: "bayt" })}` : undefined} />
                <Stat label={t({ en: "Round-trip", tr: "Geri dönüş" })} value={res ? (res.lossless ? t({ en: "Lossless", tr: "Kayıpsız" }) : t({ en: "Mismatch", tr: "Uyumsuz" })) : "—"} ok={res ? res.lossless : undefined} sub="decode(encode(x)) == x" />
                <Stat label={t({ en: "Vocab hash", tr: "Sözlük özeti" })} value={res ? res.vocab_hash.slice(0, 8) : "—"} sub="SHA-256" />
              </div>

              {res && total > 0 && (
                <div className="rounded-2xl border border-white/[0.07] bg-white/[0.02] p-4">
                  <div className="mb-3 text-[11px] tracking-wide text-zinc-500 uppercase">{t({ en: "Engine mix", tr: "Motor dağılımı" })}</div>
                  <div className="flex h-2 gap-[2px] overflow-hidden rounded-full">
                    {[...DOMAIN_META, { color: "var(--color-ctrl)" }].map((m, i) =>
                      mix[i] ? <motion.div key={i} layout className="h-full rounded-full" style={{ background: m.color, flexGrow: mix[i] }} transition={{ duration: 0.5 }} /> : null,
                    )}
                  </div>
                  <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5">
                    {[...DOMAIN_META, { en: "Control", tr: "Kontrol", color: "var(--color-ctrl)" }].map((m, i) =>
                      mix[i] ? (
                        <span key={i} className="flex items-center gap-1.5 text-xs text-zinc-400">
                          <span className="h-2 w-2 rounded-full" style={{ background: m.color }} />
                          {t(m)} <span className="font-mono text-zinc-600">{mix[i]} · {fmt((mix[i] / total) * 100, 0)}%</span>
                        </span>
                      ) : null,
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* output */}
            <div className="flex min-w-0 flex-col rounded-2xl border border-white/[0.07] bg-black/30">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] px-4 py-2.5">
                <span className="font-mono text-[11px] tracking-[0.18em] text-zinc-500 uppercase">{t({ en: "Token stream", tr: "Token akışı" })}</span>
                <div className="flex items-center gap-2">
                  <div className="flex rounded-lg bg-white/[0.03] p-0.5 ring-1 ring-white/[0.07]">
                    {(
                      [
                        ["tokens", Type, t({ en: "Tokens", tr: "Token" })],
                        ["ids", Hash, "IDs"],
                        ["text", Zap, t({ en: "Inline", tr: "Satır içi" })],
                      ] as const
                    ).map(([k, Icon, label]) => (
                      <button key={k} onClick={() => setView(k)} aria-pressed={view === k} className={`flex items-center gap-1 rounded-md px-2 py-1 text-[11px] transition ${view === k ? "bg-white/10 text-white" : "text-zinc-500 hover:text-zinc-300"}`}>
                        <Icon className="h-3 w-3" />
                        {label}
                      </button>
                    ))}
                  </div>
                  <button
                    onClick={() => res && ids.copy(JSON.stringify(res.tokens.map((x) => x.id)))}
                    className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-zinc-500 ring-1 ring-white/[0.07] hover:text-white"
                    title={t({ en: "Copy IDs as JSON", tr: "ID’leri JSON olarak kopyala" })}
                  >
                    {ids.copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                    IDs
                  </button>
                </div>
              </div>

              <div tabIndex={0} onKeyDown={onKey} className={`thin-scroll relative max-h-[520px] min-h-[300px] flex-1 overflow-auto p-4 outline-none transition-opacity ${busy && res ? "opacity-60" : ""}`}>
                {error && (
                  <div className="flex items-start gap-2 rounded-xl border border-rose-400/20 bg-rose-400/[0.06] p-4 text-sm text-rose-200">
                    <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" />
                    <div>
                      {t({ en: "The tokenizer could not run here.", tr: "Tokenizer burada çalıştırılamadı." })}
                      <div className="mt-1 font-mono text-xs text-rose-300/70">{error}</div>
                      <div className="mt-2 text-xs text-zinc-400">{t({ en: "Start the local server: python web/server.py", tr: "Yerel sunucuyu başlat: python web/server.py" })}</div>
                    </div>
                  </div>
                )}
                {!error && res && res.tokens.length === 0 && <div className="grid h-full min-h-[240px] place-items-center text-sm text-zinc-600">{t({ en: "Type something to see tokens.", tr: "Tokenları görmek için bir şey yaz." })}</div>}
                {!error && !res && (
                  <div className="flex flex-wrap gap-2">
                    {Array.from({ length: 24 }).map((_, i) => (
                      <span key={i} className="h-8 animate-pulse rounded-lg bg-white/[0.05]" style={{ width: `${32 + ((i * 37) % 60)}px`, animationDelay: `${i * 40}ms` }} />
                    ))}
                  </div>
                )}
                {!error && res && view !== "text" && (
                  <div className="flex flex-wrap gap-1.5">
                    <AnimatePresence initial={false}>
                      {res.tokens.slice(0, MAX_CHIPS).map((tk, i) => {
                        const d = domainOf(tk);
                        const sel = i === selected;
                        return (
                          <motion.button
                            key={`${tk.index}-${tk.id}`}
                            layout="position"
                            initial={{ opacity: 0, scale: 0.85 }}
                            animate={{ opacity: 1, scale: 1 }}
                            transition={{ duration: 0.18, delay: Math.min(i, 40) * 0.006 }}
                            onClick={() => setSelected(i)}
                            title={`#${tk.index} · ID ${tk.id} · ${t(d)}`}
                            className="rounded-lg border px-2 py-1 font-mono text-[13px] leading-5 whitespace-pre text-zinc-100 transition-[box-shadow,transform] hover:-translate-y-0.5"
                            style={{
                              borderColor: `color-mix(in oklab, ${d.color} ${sel ? 90 : 40}%, transparent)`,
                              background: `color-mix(in oklab, ${d.color} ${sel ? 34 : i % 2 ? 11 : 18}%, transparent)`,
                              boxShadow: sel ? `0 0 0 2px #09090f, 0 0 0 3px ${d.color}, 0 0 24px -6px ${d.color}` : undefined,
                            }}
                          >
                            {view === "ids" ? tk.id : visible(tk.text)}
                          </motion.button>
                        );
                      })}
                    </AnimatePresence>
                    {res.tokens.length > MAX_CHIPS && (
                      <span className="self-center px-2 text-xs text-zinc-500">
                        +{fmt(res.tokens.length - MAX_CHIPS)} {t({ en: "more", tr: "daha" })}
                      </span>
                    )}
                  </div>
                )}
                {!error && res && view === "text" && (
                  <p className="font-mono text-[15px] leading-8 break-words whitespace-pre-wrap">
                    {res.tokens.slice(0, MAX_CHIPS).map((tk, i) => {
                      const d = domainOf(tk);
                      return (
                        <span
                          key={i}
                          onClick={() => setSelected(i)}
                          className="cursor-pointer rounded-[3px] text-zinc-100 transition"
                          style={{
                            background: `color-mix(in oklab, ${d.color} ${i === selected ? 45 : i % 2 ? 14 : 28}%, transparent)`,
                            outline: i === selected ? `1px solid ${d.color}` : undefined,
                          }}
                        >
                          {tk.is_special || tk.is_think ? tk.text : tk.text}
                        </span>
                      );
                    })}
                  </p>
                )}
              </div>
              <div className="border-t border-white/[0.06] px-4 py-2 font-mono text-[11px] text-zinc-600">
                {t({ en: "Tip: click a token, then use ← → to step through the stream.", tr: "İpucu: bir tokena tıkla, sonra ← → ile akışta gezin." })}
              </div>
            </div>
          </div>

          {/* inspector */}
          <div className="mt-4">{res && tok ? <Inspector tok={tok} res={res} /> : null}</div>
        </motion.div>
      </section>
    </>
  );
}
