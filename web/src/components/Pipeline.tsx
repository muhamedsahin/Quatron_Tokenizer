import { motion, useInView, useReducedMotion } from "motion/react";
import { useRef } from "react";
import { useLang } from "../i18n";

const C = { tr: "#ee5c73", en: "#5397eb", code: "#00b17a", math: "#c48a00", ctrl: "#9b7fed" };

// Paths in a 1000×440 canvas
const IN = [
  { d: "M232 150 C 300 150, 300 220, 330 220", c: C.tr },
  { d: "M232 198 C 290 198, 300 220, 330 220", c: C.en },
  { d: "M232 246 C 290 246, 300 220, 330 220", c: C.code },
  { d: "M232 294 C 300 294, 300 220, 330 220", c: C.math },
];
const MID = [
  { d: "M480 220 C 540 220, 540 95, 600 95", c: C.tr },
  { d: "M480 220 C 540 220, 540 220, 600 220", c: C.en },
  { d: "M480 220 C 540 220, 540 345, 600 345", c: C.code },
];
const OUT = [
  { d: "M790 95 C 830 95, 820 220, 850 220", c: C.tr },
  { d: "M790 220 C 820 220, 830 220, 850 220", c: C.en },
  { d: "M790 345 C 830 345, 820 220, 850 220", c: C.code },
];

export default function Pipeline() {
  const { t } = useLang();
  const ref = useRef<SVGSVGElement>(null);
  const inView = useInView(ref, { once: true, margin: "-120px" });
  const reduce = useReducedMotion();

  const draw = (delay: number) => ({
    initial: reduce ? false : { pathLength: 0, opacity: 0 },
    animate: inView ? { pathLength: 1, opacity: 1 } : {},
    transition: { duration: 1.1, delay, ease: [0.65, 0, 0.35, 1] as const },
  });
  const pop = (delay: number) => ({
    initial: reduce ? false : { opacity: 0, y: 12 },
    animate: inView ? { opacity: 1, y: 0 } : {},
    transition: { duration: 0.7, delay, ease: [0.22, 1, 0.36, 1] as const },
  });

  const engines = [
    { y: 55, name: "KöktenV2", sub: t({ en: "Turkish morphology · 19 UD ch", tr: "Türkçe morfoloji · 19 UD kanal" }), c: C.tr },
    { y: 180, name: "EnglishTokenizer", sub: t({ en: "root/affix BPE · 11 ch", tr: "kök/ek BPE · 11 kanal" }), c: C.en },
    { y: 305, name: "CodexTokenizer", sub: t({ en: "22 languages + LaTeX · 14 ch", tr: "22 dil + LaTeX · 14 kanal" }), c: C.code },
  ];

  return (
    <>
      {/* Desktop diagram */}
      <svg ref={ref} viewBox="0 0 1000 440" className="hidden w-full md:block" role="img" aria-label={t({ en: "Bytes flow through a causal router into three engines and come out as one vocabulary", tr: "Baytlar nedensel yönlendiriciden üç motora akar ve tek sözlük olarak çıkar" })}>
        <defs>
          <linearGradient id="routerGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#a78bfa" />
            <stop offset="0.5" stopColor="#f472b6" />
            <stop offset="1" stopColor="#22d3ee" />
          </linearGradient>
          <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4" result="b" />
            <feMerge>
              <feMergeNode in="b" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {[...IN, ...MID, ...OUT].map((p, i) => (
          <g key={i}>
            <path d={p.d} fill="none" stroke="rgb(255 255 255 / 0.06)" strokeWidth="2" />
            <motion.path d={p.d} fill="none" stroke={p.c} strokeOpacity="0.55" strokeWidth="1.5" {...draw(0.2 + (i < 4 ? 0 : i < 7 ? 0.6 : 1.1))} />
            {inView && !reduce && (
              <circle r="3.2" fill={p.c} filter="url(#glow)">
                <animateMotion dur={`${2.4 + (i % 3) * 0.35}s`} begin={`${1.6 + i * 0.18}s`} repeatCount="indefinite" path={p.d} />
              </circle>
            )}
          </g>
        ))}

        {/* input */}
        <motion.g {...pop(0)}>
          <rect x="20" y="110" width="212" height="220" rx="18" fill="rgb(255 255 255 / 0.03)" stroke="rgb(255 255 255 / 0.09)" />
          <text x="40" y="138" fill="#71717a" fontSize="11" fontFamily="var(--font-mono)" letterSpacing="2">{t({ en: "INPUT BYTES", tr: "GİRDİ BAYTLARI" })}</text>
          {[
            ["Merhaba dünya!", C.tr],
            ["Hello, world.", C.en],
            ["```rust fn x()```", C.code],
            ["$$x^2 + 123$$", C.math],
          ].map(([s, c], i) => (
            <g key={i}>
              <rect x="36" y={160 + i * 48 - 18} width="180" height="30" rx="8" fill={`${c}14`} stroke={`${c}55`} />
              <text x="48" y={160 + i * 48 + 2} fill="#e4e4e7" fontSize="13" fontFamily="var(--font-mono)">
                {s}
              </text>
            </g>
          ))}
        </motion.g>

        {/* router */}
        <motion.g {...pop(0.45)}>
          <rect x="330" y="168" width="150" height="104" rx="22" fill="#0d0d16" stroke="url(#routerGrad)" strokeWidth="1.5" />
          <rect x="330" y="168" width="150" height="104" rx="22" fill="url(#routerGrad)" opacity="0.07" />
          <text x="405" y="210" textAnchor="middle" fill="#fff" fontSize="15" fontWeight="600">
            {t({ en: "Causal Router", tr: "Yönlendirici" })}
          </text>
          <text x="405" y="232" textAnchor="middle" fill="#a1a1aa" fontSize="11" fontFamily="var(--font-mono)">
            {t({ en: "O(1) memory", tr: "O(1) bellek" })}
          </text>
          <text x="405" y="250" textAnchor="middle" fill="#a1a1aa" fontSize="11" fontFamily="var(--font-mono)">
            {t({ en: "zero lookahead", tr: "geleceğe bakmaz" })}
          </text>
        </motion.g>

        {/* engines */}
        {engines.map((e, i) => (
          <motion.g key={e.name} {...pop(0.9 + i * 0.12)}>
            <rect x="600" y={e.y} width="190" height="80" rx="16" fill="#0d0d16" stroke={`${e.c}66`} />
            <rect x="600" y={e.y} width="4" height="80" rx="2" fill={e.c} />
            <text x="620" y={e.y + 34} fill="#fff" fontSize="15" fontWeight="600">
              {e.name}
            </text>
            <text x="620" y={e.y + 56} fill="#a1a1aa" fontSize="11" fontFamily="var(--font-mono)">
              {e.sub}
            </text>
          </motion.g>
        ))}

        {/* output */}
        <motion.g {...pop(1.4)}>
          <rect x="850" y="130" width="135" height="180" rx="18" fill="rgb(255 255 255 / 0.03)" stroke="rgb(255 255 255 / 0.12)" />
          <text x="866" y="158" fill="#71717a" fontSize="11" fontFamily="var(--font-mono)" letterSpacing="2">
            {t({ en: "OUTPUT", tr: "ÇIKTI" })}
          </text>
          <text x="866" y="190" fill="#fff" fontSize="22" fontWeight="600">
            81,920
          </text>
          <text x="866" y="208" fill="#a1a1aa" fontSize="11">
            {t({ en: "unified IDs", tr: "birleşik ID" })}
          </text>
          {Array.from({ length: 20 }).map((_, k) => (
            <rect key={k} x={866 + (k % 10) * 10.5} y={226 + Math.floor(k / 10) * 12} width="8" height="9" rx="2" fill={k < 6 ? "#a78bfa" : ["#ff6b81", "#60a5fa", "#34d399"][k % 3]} opacity={0.35 + ((k * 37) % 60) / 100} />
          ))}
          <text x="866" y="270" fill="#fff" fontSize="13" fontWeight="600">
            20 × u8
          </text>
          <text x="866" y="288" fill="#a1a1aa" fontSize="11">
            {t({ en: "causal channels", tr: "nedensel kanal" })}
          </text>
        </motion.g>
      </svg>

      {/* Mobile: vertical flow */}
      <div className="grid gap-3 md:hidden">
        {[
          { k: t({ en: "Input bytes", tr: "Girdi baytları" }), v: "TR · EN · Code · Math", c: "#a1a1aa" },
          { k: t({ en: "Causal router", tr: "Nedensel yönlendirici" }), v: t({ en: "O(1) memory, zero lookahead", tr: "O(1) bellek, geleceğe bakmaz" }), c: "#c4b5fd" },
          ...engines.map((e) => ({ k: e.name, v: e.sub, c: e.c })),
          { k: t({ en: "One vocabulary", tr: "Tek sözlük" }), v: t({ en: "81,920 IDs + 20 causal channels", tr: "81.920 ID + 20 nedensel kanal" }), c: "#67e8f9" },
        ].map((s, i) => (
          <motion.div key={i} initial={{ opacity: 0, x: -12 }} whileInView={{ opacity: 1, x: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.06 }} className="card flex items-center gap-4 px-4 py-3.5">
            <span className="h-8 w-1 rounded-full" style={{ background: s.c }} />
            <div>
              <div className="text-sm font-semibold text-white">{s.k}</div>
              <div className="font-mono text-xs text-zinc-500">{s.v}</div>
            </div>
          </motion.div>
        ))}
      </div>
    </>
  );
}
