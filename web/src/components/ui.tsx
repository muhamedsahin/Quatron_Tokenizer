import { animate, motion, useInView, useReducedMotion } from "motion/react";
import { Check, Copy } from "lucide-react";
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { useLang } from "../i18n";

const ease = [0.22, 1, 0.36, 1] as const;

export function Reveal({
  children,
  delay = 0,
  y = 18,
  className,
  as = "div",
}: {
  children: ReactNode;
  delay?: number;
  y?: number;
  className?: string;
  as?: "div" | "section" | "li" | "article";
}) {
  const reduce = useReducedMotion();
  const Comp = motion[as];
  return (
    <Comp
      className={className}
      initial={reduce ? false : { opacity: 0, y }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: "some" }}
      transition={{ duration: 0.45, delay: Math.min(delay, 0.2), ease }}
    >
      {children}
    </Comp>
  );
}

/** Kinetic headline: words rise cleanly without blur stalls. */
export function SplitWords({ text, className, delay = 0, stagger = 0.04 }: { text: string; className?: string; delay?: number; stagger?: number }) {
  const reduce = useReducedMotion();
  const words = text.split(" ");
  return (
    <span className={className} aria-label={text}>
      {words.map((w, i) => (
        <span key={`${w}-${i}`} aria-hidden className="inline-block overflow-hidden pb-[0.12em] align-bottom">
          <motion.span
            className="inline-block"
            initial={reduce ? false : { y: "100%", opacity: 0 }}
            animate={{ y: "0%", opacity: 1 }}
            transition={{ duration: 0.55, delay: delay + i * stagger, ease }}
          >
            {w}
            {i < words.length - 1 ? " " : ""}
          </motion.span>
        </span>
      ))}
    </span>
  );
}

export function Kicker({ children, color = "#a78bfa" }: { children: ReactNode; color?: string }) {
  return (
    <span className="glass inline-flex items-center gap-2 rounded-full px-3 py-1 font-mono text-[11px] tracking-[0.18em] text-zinc-300 uppercase">
      <span className="relative flex h-1.5 w-1.5">
        <span className="absolute inline-flex h-full w-full animate-ping rounded-full opacity-60" style={{ background: color }} />
        <span className="relative inline-flex h-1.5 w-1.5 rounded-full" style={{ background: color }} />
      </span>
      {children}
    </span>
  );
}

export function SectionHead({
  kicker,
  title,
  accent,
  desc,
  center = false,
}: {
  kicker: string;
  title: string;
  accent?: string;
  desc?: string;
  center?: boolean;
}) {
  return (
    <div className={center ? "mx-auto max-w-3xl text-center" : "max-w-3xl"}>
      <Reveal>
        <Kicker>{kicker}</Kicker>
      </Reveal>
      <Reveal delay={0.05}>
        <h2 className="mt-5 text-4xl leading-[1.05] font-semibold tracking-[-0.035em] text-balance text-white sm:text-5xl md:text-6xl">
          <span className="text-dim-gradient">{title}</span>{" "}
          {accent && <span className="font-serif font-normal tracking-normal text-gradient italic">{accent}</span>}
        </h2>
      </Reveal>
      {desc && (
        <Reveal delay={0.1}>
          <p className={`mt-5 text-lg leading-8 text-pretty text-zinc-400 ${center ? "mx-auto max-w-2xl" : "max-w-2xl"}`}>{desc}</p>
        </Reveal>
      )}
    </div>
  );
}

/** Card with a pointer-following spotlight and glowing border. */
export function Spotlight({ children, className = "", style }: { children: ReactNode; className?: string; style?: CSSProperties }) {
  const ref = useRef<HTMLDivElement>(null);
  return (
    <div
      ref={ref}
      style={style}
      onPointerMove={(e) => {
        const el = ref.current;
        if (!el) return;
        const r = el.getBoundingClientRect();
        el.style.setProperty("--mx", `${e.clientX - r.left}px`);
        el.style.setProperty("--my", `${e.clientY - r.top}px`);
      }}
      className={`card spotlight spotlight-border ${className}`}
    >
      {children}
    </div>
  );
}

/** Number that counts up when it scrolls into view. */
export function Counter({ to, digits = 0, suffix = "", prefix = "", duration = 1.6 }: { to: number; digits?: number; suffix?: string; prefix?: string; duration?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, margin: "-40px" });
  const { fmt } = useLang();
  const [v, setV] = useState(0);
  const reduce = useReducedMotion();
  useEffect(() => {
    if (!inView) return;
    if (reduce) {
      setV(to);
      return;
    }
    const c = animate(0, to, { duration, ease, onUpdate: setV });
    return () => c.stop();
  }, [inView, to, duration, reduce]);
  return (
    <span ref={ref}>
      {prefix}
      {fmt(v, digits)}
      {suffix}
    </span>
  );
}

export function useCopy() {
  const [copied, setCopied] = useState(false);
  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.append(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };
  return { copied, copy };
}

export function CopyPill({ cmd, className = "" }: { cmd: string; className?: string }) {
  const { copied, copy } = useCopy();
  const { t } = useLang();
  return (
    <button
      onClick={() => copy(cmd)}
      className={`group glass inline-flex items-center gap-3 rounded-xl px-4 py-3 font-mono text-[13px] text-zinc-200 transition hover:border-white/20 hover:bg-white/[0.07] ${className}`}
      aria-label={t({ en: `Copy: ${cmd}`, tr: `Kopyala: ${cmd}` })}
    >
      <span className="text-violet-300">$</span>
      <span>{cmd}</span>
      <span className="ml-1 text-zinc-500 transition group-hover:text-white">
        {copied ? <Check className="h-4 w-4 text-emerald-400" /> : <Copy className="h-4 w-4" />}
      </span>
    </button>
  );
}

export function Pill({ children, color }: { children: ReactNode; color: string }) {
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium"
      style={{ borderColor: `color-mix(in oklab, ${color} 35%, transparent)`, background: `color-mix(in oklab, ${color} 12%, transparent)`, color }}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ background: color }} />
      {children}
    </span>
  );
}

export function PageHero({ kicker, title, accent, desc, children }: { kicker: string; title: string; accent: string; desc: string; children?: ReactNode }) {
  return (
    <section className="relative pt-36 pb-14 sm:pt-44">
      <div className="bg-grid pointer-events-none absolute inset-0 -z-10" />
      <div className="mx-auto max-w-6xl px-6">
        <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
          <Kicker>{kicker}</Kicker>
        </motion.div>
        <h1 className="mt-6 text-5xl leading-[1] font-semibold tracking-[-0.045em] text-white sm:text-7xl">
          <SplitWords text={title} className="text-dim-gradient" />{" "}
          <SplitWords text={accent} delay={0.12} className="font-serif font-normal tracking-normal text-gradient italic" />
        </h1>
        <motion.p
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, delay: 0.16, ease }}
          className="mt-6 max-w-2xl text-lg leading-8 text-pretty text-zinc-400"
        >
          {desc}
        </motion.p>
        {children}
      </div>
    </section>
  );
}
