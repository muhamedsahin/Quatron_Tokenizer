import { AnimatePresence, motion, useInView, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import hero from "../data/hero.json";
import { useLang } from "../i18n";
import { DOMAIN_META } from "../lib/tokenize";

type Tok = [string, number, number];
const SAMPLES = [
  { key: "tr", engine: "KöktenV2", domain: 0 },
  { key: "en", engine: "EnglishTokenizer", domain: 1 },
  { key: "code", engine: "Codex · rust", domain: 2 },
  { key: "math", engine: "Codex · LaTeX", domain: 3 },
] as const;

const enc = new TextEncoder();

function show(s: string) {
  return s.replaceAll("\n", "↵");
}

/** Hero widget: real QuatronTokenizer output, typed in and split into colored tokens. */
export default function TokenPrism() {
  const { t, fmt } = useLang();
  const reduce = useReducedMotion();
  const [idx, setIdx] = useState(0);
  const [typed, setTyped] = useState(0);
  const [phase, setPhase] = useState<"typing" | "scan" | "split">(reduce ? "split" : "typing");
  const [paused, setPaused] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const inView = useInView(root, { margin: "-10% 0px" });

  const sample = SAMPLES[idx];
  const toks = (hero as unknown as Record<string, Tok[]>)[sample.key];
  const text = useMemo(() => toks.map((x) => x[0]).join(""), [toks]);
  const chars = useMemo(() => Array.from(text), [text]);
  const bytes = enc.encode(text).length;

  // typing → scan → split → next sample
  useEffect(() => {
    if (reduce) {
      setPhase("split");
      setTyped(chars.length);
      return;
    }
    if (!inView) return;
    let timer: ReturnType<typeof setTimeout>;
    if (phase === "typing") {
      if (typed < chars.length) {
        const step = Math.max(1, Math.round(chars.length / 38));
        timer = setTimeout(() => setTyped((n) => Math.min(chars.length, n + step)), 24);
      } else timer = setTimeout(() => setPhase("scan"), 260);
    } else if (phase === "scan") {
      timer = setTimeout(() => setPhase("split"), 650);
    } else if (!paused) {
      timer = setTimeout(() => {
        setIdx((i) => (i + 1) % SAMPLES.length);
        setTyped(0);
        setPhase("typing");
      }, 4200);
    }
    return () => clearTimeout(timer);
  }, [phase, typed, chars.length, paused, reduce, inView]);

  const choose = (i: number) => {
    const nextToks = (hero as unknown as Record<string, Tok[]>)[SAMPLES[i].key];
    const nextChars = Array.from(nextToks.map((x) => x[0]).join(""));
    setIdx(i);
    setTyped(nextChars.length);
    setPhase("split");
  };

  const color = DOMAIN_META[sample.domain].color;

  return (
    <div
      ref={root}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      className="conic-border relative rounded-[28px] bg-[#0a0a11]/85 shadow-[0_40px_120px_-40px_rgb(124_58_237/0.45)] backdrop-blur-xl"
    >
      {/* header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-5 py-3.5">
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-[#ff5f57]/80" />
          <span className="h-2.5 w-2.5 rounded-full bg-[#febc2e]/80" />
          <span className="h-2.5 w-2.5 rounded-full bg-[#28c840]/80" />
          <span className="ml-3 font-mono text-xs text-zinc-500">quatron · encode_vectors()</span>
        </div>
        <div className="flex gap-1 rounded-full bg-white/[0.03] p-1 ring-1 ring-white/[0.06]">
          {SAMPLES.map((s, i) => {
            const m = DOMAIN_META[s.domain];
            return (
              <button
                key={s.key}
                onClick={() => choose(i)}
                aria-pressed={i === idx}
                className={`relative rounded-full px-3 py-1 font-mono text-[11px] font-semibold transition-all duration-200 ${i === idx ? "text-white" : "text-zinc-500 hover:text-zinc-300"}`}
                style={
                  i === idx
                    ? {
                        background: `color-mix(in oklab, ${m.color} 22%, transparent)`,
                        boxShadow: `inset 0 0 0 1px color-mix(in oklab, ${m.color} 45%, transparent)`,
                      }
                    : undefined
                }
              >
                {m.short}
              </button>
            );
          })}
        </div>
      </div>

      <div className="relative grid gap-6 px-5 py-6 sm:px-7 sm:py-7">
        {/* input line */}
        <div>
          <div className="mb-2 flex items-center justify-between font-mono text-[10px] tracking-[0.2em] text-zinc-600 uppercase">
            <span>{t({ en: "Input · UTF-8", tr: "Girdi · UTF-8" })}</span>
            <span>{fmt(bytes)} {t({ en: "bytes", tr: "bayt" })}</span>
          </div>
          <div className="relative min-h-[3.25rem] overflow-hidden rounded-xl border border-white/[0.06] bg-black/30 px-4 py-3.5 font-mono text-[15px] leading-6 text-zinc-200 sm:text-base">
            <span className="break-all whitespace-pre-wrap">{show(chars.slice(0, phase === "typing" ? typed : chars.length).join(""))}</span>
            {phase === "typing" && <span className="ml-0.5 inline-block h-5 w-[2px] translate-y-1 animate-blink bg-violet-300" />}
            <AnimatePresence>
              {phase === "scan" && (
                <motion.span
                  key={`scan-${idx}`}
                  initial={{ left: "-10%" }}
                  animate={{ left: "110%" }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.6, ease: "easeInOut" }}
                  className="pointer-events-none absolute top-0 bottom-0 w-24"
                  style={{ background: `linear-gradient(90deg, transparent, color-mix(in oklab, ${color} 45%, transparent), transparent)` }}
                />
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* router line */}
        <div className="flex items-center gap-3 font-mono text-[11px] text-zinc-500">
          <span className="h-px flex-1 bg-gradient-to-r from-transparent via-white/15 to-white/15" />
          <motion.span
            key={`route-${idx}-${phase === "split"}`}
            initial={{ opacity: 0, scale: 0.9 }}
            animate={{ opacity: phase === "typing" ? 0.35 : 1, scale: 1 }}
            className="flex items-center gap-2 rounded-full border px-3 py-1"
            style={{ borderColor: `color-mix(in oklab, ${color} 40%, transparent)`, color }}
          >
            <span className="h-1.5 w-1.5 rounded-full" style={{ background: color, boxShadow: `0 0 12px ${color}` }} />
            router → {sample.engine}
          </motion.span>
          <span className="h-px flex-1 bg-gradient-to-l from-transparent via-white/15 to-white/15" />
        </div>

        {/* tokens */}
        <div>
          <div className="mb-2 flex items-center justify-between font-mono text-[10px] tracking-[0.2em] text-zinc-600 uppercase">
            <span>{t({ en: "Tokens · unified IDs", tr: "Tokenlar · birleşik ID" })}</span>
            <span>81,920 vocab</span>
          </div>
          <div className="flex min-h-[7.5rem] flex-wrap content-start gap-x-1.5 gap-y-2.5">
            <AnimatePresence mode="popLayout">
              {phase === "split" &&
                toks.map(([s, id, d], i) => {
                  const c = DOMAIN_META[d]?.color ?? "var(--color-ctrl)";
                  return (
                    <motion.div
                      key={`${idx}-${i}`}
                      initial={reduce ? false : { opacity: 0, y: 10, scale: 0.94 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      exit={{ opacity: 0, y: -6, transition: { duration: 0.12 } }}
                      transition={{ duration: 0.25, delay: Math.min(i * 0.02, 0.25), ease: [0.22, 1, 0.36, 1] }}
                      className="flex flex-col items-center gap-1"
                    >
                      <span
                        className="rounded-lg border px-2 py-1 font-mono text-[14px] leading-5 whitespace-pre text-white"
                        style={{
                          borderColor: `color-mix(in oklab, ${c} 50%, transparent)`,
                          background: `color-mix(in oklab, ${c} ${i % 2 ? 14 : 22}%, transparent)`,
                          boxShadow: `0 0 24px -10px ${c}`,
                        }}
                      >
                        {s === "\n" ? "↵" : s.replaceAll("\n", "↵").replaceAll(" ", "␣")}
                      </span>
                      <span className="font-mono text-[10px] text-zinc-600 tabular-nums">{id}</span>
                    </motion.div>
                  );
                })}
            </AnimatePresence>
          </div>
        </div>

        {/* footer metrics */}
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-white/[0.06] pt-4 font-mono text-[11px] text-zinc-500">
          <span>
            <b className="text-zinc-200">{toks.length}</b> tokens
          </span>
          <span>
            <b className="text-zinc-200">{fmt(bytes / toks.length, 2)}</b> B/tok
          </span>
          <span className="flex items-center gap-1.5 text-emerald-400">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
            {t({ en: "decode(encode(x)) == x", tr: "decode(encode(x)) == x" })}
          </span>
          <span className="ml-auto text-zinc-600">{t({ en: "real output · v0.1.0", tr: "gerçek çıktı · v0.1.0" })}</span>
        </div>
      </div>
    </div>
  );
}
