import { AnimatePresence, motion, useMotionValueEvent, useScroll } from "motion/react";
import { Menu, X } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { useLang, type Lang } from "../i18n";
import { prefetchEngine } from "../lib/tokenize";

export const REPO = "https://github.com/muhamedsahin/Quatron_Tokenizer";

export function Github({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden className={className}>
      <path d="M12 .5C5.65.5.5 5.65.5 12a11.5 11.5 0 0 0 7.86 10.92c.58.1.79-.25.79-.56v-2c-3.2.7-3.87-1.37-3.87-1.37-.53-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.41-2.69 5.38-5.26 5.67.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
    </svg>
  );
}

export function Logo({ className = "" }: { className?: string }) {
  return (
    <span className={`relative grid h-8 w-8 grid-cols-2 gap-[3px] rounded-[10px] bg-white/[0.04] p-[5px] ring-1 ring-white/10 ${className}`}>
      <span className="rounded-[3px] bg-tr" />
      <span className="rounded-[3px] bg-en" />
      <span className="rounded-[3px] bg-code" />
      <span className="rounded-[3px] bg-gradient-to-br from-violet-400 via-fuchsia-400 to-cyan-300" />
    </span>
  );
}

export function LangSwitch({ compact = false }: { compact?: boolean }) {
  const { lang, setLang, t } = useLang();
  const opts: { k: Lang; label: string; name: string; dot: string }[] = [
    { k: "tr", label: "TR", name: "Türkçe", dot: "#e30a17" },
    { k: "en", label: "EN", name: "English", dot: "#5397eb" },
  ];
  return (
    <div role="group" aria-label={t({ en: "Language", tr: "Dil" })} className="relative flex rounded-full bg-white/[0.04] p-1 ring-1 ring-white/10">
      {opts.map((o) => (
        <button
          key={o.k}
          onClick={() => setLang(o.k)}
          aria-pressed={lang === o.k}
          title={o.name}
          className={`relative z-10 flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold transition-colors ${lang === o.k ? "text-white" : "text-zinc-500 hover:text-zinc-300"}`}
        >
          {lang === o.k && (
            <motion.span layoutId={compact ? "lang-pill-m" : "lang-pill"} className="absolute inset-0 -z-10 rounded-full bg-white/10 ring-1 ring-white/15" transition={{ type: "spring", bounce: 0.25, duration: 0.5 }} />
          )}
          <span aria-hidden className="h-1.5 w-1.5 rounded-full transition-opacity" style={{ background: o.dot, opacity: lang === o.k ? 1 : 0.4 }} />
          {o.label}
        </button>
      ))}
    </div>
  );
}

export default function Nav() {
  const { t } = useLang();
  const { scrollY } = useScroll();
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  useMotionValueEvent(scrollY, "change", (v) => setScrolled(v > 24));
  useEffect(() => setOpen(false), [loc.pathname]);

  const links = [
    { to: "/", label: t({ en: "Overview", tr: "Genel bakış" }) },
    { to: "/playground", label: t({ en: "Playground", tr: "Dene" }), onEnter: prefetchEngine },
    { to: "/benchmarks", label: t({ en: "Benchmarks", tr: "Benchmarklar" }) },
    { to: "/docs", label: t({ en: "Docs", tr: "Dokümantasyon" }) },
  ];

  return (
    <header className="fixed inset-x-0 top-0 z-50 flex justify-center px-4 pt-4">
      <motion.nav
        initial={{ y: -30, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
        className={`flex w-full items-center justify-between gap-4 rounded-2xl px-3 py-2 transition-all duration-500 ${
          scrolled ? "nav-glass max-w-5xl shadow-[0_8px_40px_-12px_rgb(0_0_0/0.85)]" : "max-w-6xl border border-transparent"
        }`}
      >
        <Link to="/" className="flex items-center gap-2.5 pl-1 text-[15px] font-semibold tracking-tight text-white">
          <Logo />
          <span>
            Quatron<span className="font-normal text-zinc-500">Tokenizer</span>
          </span>
        </Link>

        <div className="hidden items-center gap-1 md:flex">
          {links.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              end={l.to === "/"}
              onMouseEnter={l.onEnter}
              className={({ isActive }) =>
                `relative rounded-full px-3.5 py-1.5 text-sm transition-colors ${isActive ? "text-white" : "text-zinc-400 hover:text-white"}`
              }
            >
              {({ isActive }) => (
                <>
                  {isActive && (
                    <motion.span layoutId="nav-pill" className="absolute inset-0 -z-10 rounded-full bg-white/[0.08] ring-1 ring-white/10" transition={{ type: "spring", bounce: 0.2, duration: 0.55 }} />
                  )}
                  {l.label}
                </>
              )}
            </NavLink>
          ))}
        </div>

        <div className="hidden items-center gap-2 md:flex">
          <LangSwitch />
          <a href={REPO} target="_blank" rel="noreferrer" className="grid h-9 w-9 place-items-center rounded-full text-zinc-400 ring-1 ring-white/10 transition hover:bg-white/5 hover:text-white" aria-label="GitHub">
            <Github className="h-4 w-4" />
          </a>
        </div>

        <button className="grid h-10 w-10 place-items-center rounded-xl text-zinc-300 ring-1 ring-white/10 md:hidden" onClick={() => setOpen((o) => !o)} aria-label={t({ en: "Menu", tr: "Menü" })} aria-expanded={open}>
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </motion.nav>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: -12, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -12, scale: 0.98 }}
            transition={{ duration: 0.25 }}
            className="glass absolute inset-x-4 top-20 rounded-2xl p-3 md:hidden"
          >
            {links.map((l) => (
              <NavLink key={l.to} to={l.to} end={l.to === "/"} className={({ isActive }) => `block rounded-xl px-4 py-3 text-base ${isActive ? "bg-white/[0.08] text-white" : "text-zinc-300"}`}>
                {l.label}
              </NavLink>
            ))}
            <div className="mt-2 flex items-center justify-between border-t border-white/10 px-2 pt-3">
              <LangSwitch compact />
              <a href={REPO} target="_blank" rel="noreferrer" className="flex items-center gap-2 text-sm text-zinc-300">
                <Github className="h-4 w-4" /> GitHub
              </a>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  );
}
