import { motion, useInView, useReducedMotion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import snapshots from "../data/snapshots.json";
import { useLang } from "../i18n";
import type { TokenizeResult } from "../lib/tokenize";

export const STATUS_META = [
  { en: "Known", tr: "Biliniyor", color: "#a78bfa" },
  { en: "Ambiguous", tr: "Belirsiz", color: "#fbbf24" },
  { en: "Unknown", tr: "Bilinmiyor", color: "#fb7185" },
  { en: "Inapplicable", tr: "Uygulanamaz", color: "#27272a" },
  { en: "Pending", tr: "Bekliyor", color: "#22d3ee" },
];

/** Real 20-channel rows for the Turkish sample, revealed one time step at a time. */
export default function ChannelMatrix() {
  const { t } = useLang();
  const res = (snapshots as { text: string; result: TokenizeResult }[])[1].result;
  const toks = res.tokens.slice(0, 12);
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { margin: "-100px" });
  const reduce = useReducedMotion();
  const [step, setStep] = useState(reduce ? toks.length : 0);

  useEffect(() => {
    if (reduce || !inView) return;
    const id = setInterval(() => setStep((s) => (s >= toks.length + 6 ? 0 : s + 1)), 420);
    return () => clearInterval(id);
  }, [inView, reduce, toks.length]);

  const shown = Math.min(step, toks.length);

  return (
    <div ref={ref} className="card p-5 sm:p-7">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div className="font-mono text-xs text-zinc-500">
          encode_vectors(<span className="text-tr">"Gözlükçülerimizden aldığımız…"</span>)
        </div>
        <div className="font-mono text-xs text-zinc-400">
          t = <span className="inline-block w-6 text-white tabular-nums">{shown}</span>
          <span className="text-zinc-600"> / {toks.length}</span>
        </div>
      </div>
      <div className="thin-scroll overflow-x-auto pb-2">
        <div className="grid min-w-[620px] gap-[3px]" style={{ gridTemplateColumns: `112px repeat(${toks.length}, minmax(0, 1fr))` }}>
          <div />
          {toks.map((tk, i) => (
            <motion.div
              key={i}
              animate={{ opacity: i < shown ? 1 : 0.18, y: i < shown ? 0 : 4 }}
              className="truncate rounded-md bg-tr/15 px-1 py-1 text-center font-mono text-[11px] text-white ring-1 ring-tr/30"
            >
              {tk.text.replaceAll(" ", "␣")}
            </motion.div>
          ))}
          {res.channels.map((ch, c) => (
            <div key={ch.name} className="contents">
              <div className={`truncate pr-2 font-mono text-[10px] leading-[18px] ${c < 6 ? "text-violet-300/80" : "text-zinc-500"}`} title={ch.doc}>
                {ch.name}
              </div>
              {toks.map((tk, i) => {
                const st = tk.statuses[c];
                const meta = STATUS_META[st] ?? STATUS_META[3];
                const on = i < shown;
                return (
                  <motion.div
                    key={i}
                    initial={false}
                    animate={{ opacity: on ? 1 : 0.08, scale: on ? 1 : 0.6 }}
                    transition={{ duration: 0.35, delay: on ? c * 0.012 : 0 }}
                    className="h-[18px] rounded-[4px]"
                    title={`${ch.name} = ${tk.values[c]} · ${t(meta)}`}
                    style={{
                      background:
                        st === 4
                          ? "transparent"
                          : st === 0
                            ? `color-mix(in oklab, ${meta.color} ${Math.round(40 + Math.min(1, tk.values[c] / 12) * 60)}%, transparent)`
                            : meta.color,
                      boxShadow: st === 4 ? `inset 0 0 0 1px ${meta.color}` : st === 0 ? `0 0 10px -3px ${meta.color}` : undefined,
                    }}
                  />
                );
              })}
            </div>
          ))}
        </div>
      </div>
      <div className="mt-5 flex flex-wrap gap-x-5 gap-y-2">
        {STATUS_META.map((s, i) => (
          <span key={i} className="flex items-center gap-2 text-xs text-zinc-400">
            <span className="h-3 w-3 rounded-[3px]" style={{ background: i === 4 ? "transparent" : s.color, boxShadow: i === 4 ? `inset 0 0 0 1px ${s.color}` : undefined }} />
            {i} · {t(s)}
          </span>
        ))}
      </div>
    </div>
  );
}
