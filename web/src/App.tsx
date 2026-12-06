import Lenis from "lenis";
import { AnimatePresence, motion } from "motion/react";
import { Languages, X } from "lucide-react";
import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { HashRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import Aurora from "./components/Aurora";
import Footer from "./components/Footer";
import Nav from "./components/Nav";
import { LangProvider, useLang } from "./i18n";
import Home from "./pages/Home";

// After a redeploy an open tab may ask for a chunk that no longer exists: reload once to pick up the new build.
function page<T>(load: () => Promise<T>) {
  return lazy(() =>
    load()
      .then((m) => {
        sessionStorage.removeItem("quatron-reloaded");
        return m as { default: React.ComponentType };
      })
      .catch((e) => {
        if (!sessionStorage.getItem("quatron-reloaded")) {
          sessionStorage.setItem("quatron-reloaded", "1");
          location.reload();
          return new Promise<never>(() => {});
        }
        throw e;
      }),
  );
}
const Playground = page(() => import("./pages/Playground"));
const Benchmarks = page(() => import("./pages/Benchmarks"));
const Docs = page(() => import("./pages/Docs"));

let lenis: Lenis | null = null;
export function scrollToY(y: number, immediate = false) {
  if (lenis) lenis.scrollTo(y, { immediate, offset: 0 });
  else window.scrollTo({ top: y, behavior: immediate ? "auto" : "smooth" });
}
export function scrollToEl(el: Element, offset = -104, immediate = false) {
  const top = Math.max(0, el.getBoundingClientRect().top + window.scrollY + offset);
  if (lenis) {
    lenis.resize();
    lenis.scrollTo(top, { immediate, force: true });
  } else window.scrollTo({ top, behavior: immediate ? "auto" : "smooth" });
}

function useSmoothScroll() {
  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    // naiveDimensions reads the live page height: the cached one went stale on long pages (docs deep links stopped short).
    lenis = new Lenis({ duration: 0.65, smoothWheel: true, wheelMultiplier: 0.95, naiveDimensions: true });
    let raf = 0;
    const loop = (time: number) => {
      lenis?.raf(time);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      lenis?.destroy();
      lenis = null;
    };
  }, []);
}

/** A small, dismissible note that says which language was picked from the visitor's location. */
function LocaleToast() {
  const { source, lang, setLang, country, t } = useLang();
  const [open, setOpen] = useState(false);
  const shown = useRef(false);
  useEffect(() => {
    if (source !== "location" || shown.current) return;
    try {
      if (sessionStorage.getItem("quatron-toast")) return;
      sessionStorage.setItem("quatron-toast", "1");
    } catch {
      /* ignore */
    }
    shown.current = true;
    setOpen(true);
  }, [source]);
  useEffect(() => {
    if (!open) return;
    const id = setTimeout(() => setOpen(false), 7000);
    return () => clearTimeout(id);
  }, [open]);
  const other = lang === "tr" ? "en" : "tr";
  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0, y: 24, scale: 0.96 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: 24, scale: 0.96 }}
          className="glass fixed right-4 bottom-4 z-[70] flex max-w-sm items-center gap-3 rounded-2xl py-3 pr-3 pl-4 text-sm text-zinc-300 shadow-2xl"
          role="status"
        >
          <Languages className="h-4 w-4 shrink-0 text-violet-300" />
          <span>
            {lang === "tr"
              ? `Konumuna göre (${country}) Türkçe gösteriliyor.`
              : `Showing English based on your location${country ? ` (${country})` : ""}.`}
          </span>
          <button
            onClick={() => {
              setLang(other);
              setOpen(false);
            }}
            className="shrink-0 rounded-lg bg-white/10 px-2.5 py-1 text-xs font-semibold text-white hover:bg-white/15"
          >
            {other === "tr" ? "Türkçe" : "English"}
          </button>
          <button onClick={() => setOpen(false)} aria-label={t({ en: "Close", tr: "Kapat" })} className="text-zinc-500 hover:text-white">
            <X className="h-4 w-4" />
          </button>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

function Shell() {
  const loc = useLocation();
  useSmoothScroll();
  useEffect(() => {
    if (!new URLSearchParams(loc.search).get("s")) scrollToY(0, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loc.pathname]);

  return (
    <div className="grain relative min-h-screen">
      <Aurora intensity={loc.pathname === "/" ? 1 : 0.55} />
      <Nav />
      <AnimatePresence mode="wait">
        <motion.main
          key={loc.pathname}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
        >
          <Suspense fallback={<div className="min-h-screen" />}>
            <Routes location={loc}>
              <Route path="/" element={<Home />} />
              <Route path="/playground" element={<Playground />} />
              <Route path="/benchmarks" element={<Benchmarks />} />
              <Route path="/docs" element={<Docs />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        </motion.main>
      </AnimatePresence>
      <Footer />
      <LocaleToast />
    </div>
  );
}

export default function App() {
  return (
    <LangProvider>
      <HashRouter>
        <Shell />
      </HashRouter>
    </LangProvider>
  );
}
