import { AnimatePresence, motion } from "motion/react";
import { ArrowUpRight, Info, Lightbulb, Package, TriangleAlert } from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import { scrollToEl } from "../App";
import CodeBlock from "../components/CodeBlock";
import { REPO } from "../components/Nav";
import { PageHero } from "../components/ui";
import { PYTHON, RUST, type Block, type Section } from "../data/docs";
import { useLang, type Text } from "../i18n";

type Sdk = "python" | "rust";

/** Renders `code` and **bold** inside a sentence. */
function Inline({ text }: { text: string }) {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return (
    <>
      {parts.map((part, i) =>
        part.startsWith("`") && part.endsWith("`") && part.length > 1 ? (
          <code key={i} className="inline">
            {part.slice(1, -1)}
          </code>
        ) : part.startsWith("**") && part.endsWith("**") ? (
          <strong key={i} className="font-semibold text-white">
            {part.slice(2, -2)}
          </strong>
        ) : (
          <Fragment key={i}>{part}</Fragment>
        ),
      )}
    </>
  );
}

function CodeTabs({ tabs }: { tabs: { label: string; code: string; lang: "bash" | "powershell" | "toml" | "python" | "rust" | "json" | "text" }[] }) {
  const [i, setI] = useState(0);
  const id = useMemo(() => Math.random().toString(36).slice(2), []);
  return (
    <div className="my-5">
      <div className="thin-scroll mb-2 flex gap-1 overflow-x-auto">
        {tabs.map((tb, k) => (
          <button
            key={tb.label}
            onClick={() => setI(k)}
            className={`relative rounded-lg px-3 py-1.5 font-mono text-xs whitespace-nowrap transition-colors ${k === i ? "text-white" : "text-zinc-500 hover:text-zinc-300"}`}
          >
            {k === i && <motion.span layoutId={`ct-${id}`} className="absolute inset-0 -z-10 rounded-lg bg-white/[0.08] ring-1 ring-white/10" />}
            {tb.label}
          </button>
        ))}
      </div>
      <CodeBlock code={tabs[i].code} lang={tabs[i].lang} />
    </div>
  );
}

function Note({ tone, children }: { tone: "info" | "tip" | "warn"; children: ReactNode }) {
  const m = {
    info: { icon: Info, c: "border-sky-400/20 bg-sky-400/[0.05]", ic: "text-sky-300" },
    tip: { icon: Lightbulb, c: "border-violet-400/20 bg-violet-400/[0.06]", ic: "text-violet-300" },
    warn: { icon: TriangleAlert, c: "border-amber-400/20 bg-amber-400/[0.06]", ic: "text-amber-300" },
  }[tone];
  return (
    <div className={`my-5 flex gap-3 rounded-xl border px-4 py-3.5 text-sm leading-6 text-zinc-300 ${m.c}`}>
      <m.icon className={`mt-0.5 h-4 w-4 shrink-0 ${m.ic}`} />
      <div>{children}</div>
    </div>
  );
}

function RenderBlock({ b }: { b: Block }) {
  const { t } = useLang();
  const s = (x: string | Text) => (typeof x === "string" ? x : t(x));
  switch (b.kind) {
    case "p":
      return (
        <p>
          <Inline text={t(b.text)} />
        </p>
      );
    case "h":
      return <h3>{t(b.text)}</h3>;
    case "code":
      return <CodeBlock code={b.code} lang={b.lang} file={b.file} className="my-5" />;
    case "tabs":
      return <CodeTabs tabs={b.tabs} />;
    case "note":
      return (
        <Note tone={b.tone}>
          <Inline text={t(b.text)} />
        </Note>
      );
    case "list":
      return (
        <ul className="my-4 space-y-2">
          {b.items.map((it, i) => (
            <li key={i} className="flex gap-3 text-zinc-400">
              <span className="mt-2.5 h-1 w-1 shrink-0 rounded-full bg-violet-400" />
              <Inline text={t(it)} />
            </li>
          ))}
        </ul>
      );
    case "table":
      return (
        <div className="thin-scroll my-5 overflow-x-auto rounded-xl border border-white/[0.08]">
          <table className="w-full min-w-[560px] text-left text-sm">
            <thead className="bg-white/[0.03]">
              <tr>
                {b.head.map((hd, i) => (
                  <th key={i} className="px-4 py-2.5 text-xs font-medium text-zinc-500">
                    {s(hd)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {b.rows.map((row, r) => (
                <tr key={r} className="border-t border-white/[0.05]">
                  {row.map((cell, c) => (
                    <td key={c} className={`px-4 py-2.5 align-top ${c === 0 ? "font-mono text-[13px] text-violet-200" : "text-zinc-400"}`}>
                      {s(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
  }
}

function SdkCard({ active, onClick, title, cmd, req, accent, logo }: { active: boolean; onClick: () => void; title: string; cmd: string; req: string; accent: string; logo: ReactNode }) {
  return (
    <button
      onClick={onClick}
      aria-pressed={active}
      className={`card group relative flex items-center gap-4 p-5 text-left transition-all duration-300 ${active ? "" : "opacity-60 hover:opacity-100"}`}
      style={active ? { borderColor: `color-mix(in oklab, ${accent} 55%, transparent)`, boxShadow: `0 0 50px -20px ${accent}` } : undefined}
    >
      {active && <motion.span layoutId="sdk-glow" className="absolute inset-0 -z-10" style={{ background: `radial-gradient(400px circle at 0% 0%, color-mix(in oklab, ${accent} 16%, transparent), transparent 60%)` }} />}
      <span className="grid h-12 w-12 shrink-0 place-items-center rounded-xl bg-white/[0.04] ring-1 ring-white/10">{logo}</span>
      <span className="min-w-0">
        <span className="block text-lg font-semibold text-white">{title}</span>
        <span className="block truncate font-mono text-xs text-zinc-400">{cmd}</span>
        <span className="mt-1 block text-xs text-zinc-600">{req}</span>
      </span>
    </button>
  );
}

const PyLogo = (
  <svg viewBox="0 0 24 24" className="h-6 w-6" aria-hidden>
    <path fill="#5397eb" d="M11.9 2c-5 0-4.7 2.2-4.7 2.2v2.3h4.8v.7H5.3S2 6.8 2 11.9s2.9 4.9 2.9 4.9h1.7v-2.4s-.1-2.9 2.8-2.9h4.8s2.7 0 2.7-2.6V4.6S17.3 2 11.9 2Zm-2.7 1.5a.9.9 0 1 1 0 1.7.9.9 0 0 1 0-1.7Z" />
    <path fill="#fbbf24" d="M12.1 22c5 0 4.7-2.2 4.7-2.2v-2.3H12v-.7h6.7s3.3.4 3.3-4.7-2.9-4.9-2.9-4.9h-1.7v2.4s.1 2.9-2.8 2.9H9.8s-2.7 0-2.7 2.6v4.3S6.7 22 12.1 22Zm2.7-1.5a.9.9 0 1 1 0-1.7.9.9 0 0 1 0 1.7Z" />
  </svg>
);
const RustLogo = (
  <svg viewBox="0 0 24 24" className="h-6 w-6" aria-hidden fill="none" stroke="#f97316" strokeWidth="1.6">
    <circle cx="12" cy="12" r="7.2" />
    <circle cx="12" cy="12" r="9.6" strokeDasharray="1.6 1.4" />
    <path d="M9 9.2h3.6a1.6 1.6 0 0 1 0 3.2H9m0-3.2v6m3.4-2.8 2 2.8" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export default function Docs() {
  const { t } = useLang();
  const [params, setParams] = useSearchParams();
  const sdk: Sdk = params.get("sdk") === "rust" ? "rust" : "python";
  const sections: Section[] = sdk === "rust" ? RUST : PYTHON;
  const [active, setActive] = useState(sections[0].id);
  const refs = useRef<Record<string, HTMLElement | null>>({});

  const setSdk = (s: Sdk) => {
    setParams({ sdk: s }, { replace: true });
  };

  // jump to ?s=<section>
  useEffect(() => {
    const target = params.get("s");
    if (!target) return;
    let cancelled = false;
    const cancel = () => {
      cancelled = true;
    };
    window.addEventListener("wheel", cancel, { once: true, passive: true });
    window.addEventListener("touchstart", cancel, { once: true, passive: true });
    const jump = () => {
      if (cancelled) return;
      const el = refs.current[target];
      if (el) scrollToEl(el, -104, true);
    };
    const t0 = setTimeout(jump, 120);
    const t1 = setTimeout(jump, 450);
    const t2 = setTimeout(jump, 950);
    return () => {
      cancelled = true;
      window.removeEventListener("wheel", cancel);
      window.removeEventListener("touchstart", cancel);
      clearTimeout(t0);
      clearTimeout(t1);
      clearTimeout(t2);
    };
  }, [params]);

  // scroll-spy
  useEffect(() => {
    setActive(sections[0].id);
    const obs = new IntersectionObserver(
      (entries) => {
        const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (vis[0]) setActive(vis[0].target.id.replace("doc-", ""));
      },
      { rootMargin: "-120px 0px -60% 0px", threshold: 0 },
    );
    Object.values(refs.current).forEach((el) => el && obs.observe(el));
    return () => obs.disconnect();
  }, [sdk, sections]);

  const go = (id: string) => {
    const el = refs.current[id];
    if (el) scrollToEl(el, -104, false);
  };

  return (
    <>
      <PageHero
        kicker={t({ en: "Developer guide", tr: "Geliştirici rehberi" })}
        title={t({ en: "Documentation", tr: "Dokümantasyon" })}
        accent={t({ en: "for Python & Rust.", tr: "Python ve Rust için." })}
        desc={t({
          en: "Install, encode your first sentence, then go deeper: batching, 20 causal channels, streaming and training shards. Every snippet is copy-paste ready.",
          tr: "Kur, ilk cümleni kodla, sonra derine in: toplu kodlama, 20 nedensel kanal, akış ve eğitim parçaları. Her örnek kopyala-yapıştır hazır.",
        })}
      >
        <div className="mt-10 grid max-w-3xl gap-4 sm:grid-cols-2">
          <SdkCard active={sdk === "python"} onClick={() => setSdk("python")} title="Python" cmd="pip install quatron-tokenizer" req="Python 3.11+ · Linux · macOS · Windows" accent="#5397eb" logo={PyLogo} />
          <SdkCard active={sdk === "rust"} onClick={() => setSdk("rust")} title="Rust" cmd="cargo add quatron-core" req="Rust 1.87+ · crate + CLI" accent="#f97316" logo={RustLogo} />
        </div>
      </PageHero>

      <div className="mx-auto max-w-6xl px-6">
        <div className="grid gap-10 lg:grid-cols-[220px_1fr]">
          {/* sidebar */}
          <aside className="hidden lg:block">
            <nav className="sticky top-28">
              <div className="mb-3 flex items-center gap-2 font-mono text-xs text-zinc-500">
                <Package className="h-3.5 w-3.5" />
                {sdk === "rust" ? "quatron-core" : "quatron-tokenizer"}
              </div>
              <ul className="relative space-y-0.5 border-l border-white/[0.07]">
                {sections.map((s) => (
                  <li key={s.id} className="relative">
                    {active === s.id && <motion.span layoutId="doc-spy" className="absolute top-0 bottom-0 -left-px w-px bg-gradient-to-b from-violet-400 to-cyan-300" />}
                    <button onClick={() => go(s.id)} className={`block w-full py-1.5 pl-4 text-left text-sm transition-colors ${active === s.id ? "text-white" : "text-zinc-500 hover:text-zinc-300"}`}>
                      {t(s.title)}
                    </button>
                  </li>
                ))}
              </ul>
              <div className="mt-8 space-y-2 border-t border-white/[0.07] pt-6 text-sm">
                <a className="flex items-center gap-1.5 text-zinc-500 hover:text-white" href={`${REPO}/tree/main/docs`} target="_blank" rel="noreferrer">
                  {t({ en: "Guides on GitHub", tr: "GitHub’daki rehberler" })} <ArrowUpRight className="h-3.5 w-3.5" />
                </a>
                <a
                  className="flex items-center gap-1.5 text-zinc-500 hover:text-white"
                  href={sdk === "rust" ? "https://docs.rs/quatron-core" : "https://pypi.org/project/quatron-tokenizer/"}
                  target="_blank"
                  rel="noreferrer"
                >
                  {sdk === "rust" ? "docs.rs" : "PyPI"} <ArrowUpRight className="h-3.5 w-3.5" />
                </a>
              </div>
            </nav>
          </aside>

          {/* mobile section chips */}
          <div className="no-scrollbar -mx-6 flex gap-2 overflow-x-auto px-6 py-1 lg:hidden">
            {sections.map((s) => (
              <button key={s.id} onClick={() => go(s.id)} className={`shrink-0 rounded-full px-3 py-1.5 text-xs ring-1 transition-colors ${active === s.id ? "bg-white/10 text-white ring-white/15" : "text-zinc-500 ring-white/[0.07] hover:text-zinc-300"}`}>
                {t(s.title)}
              </button>
            ))}
          </div>

          {/* content */}
          <AnimatePresence mode="wait">
            <motion.article key={sdk} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.22 }} className="prose-doc min-w-0">
              {sections.map((s, i) => (
                <section key={s.id} id={`doc-${s.id}`} ref={(el) => void (refs.current[s.id] = el)} className="scroll-mt-32 border-b border-white/[0.06] pt-4 pb-14 last:border-0">
                  <div className="mb-2 font-mono text-xs text-violet-300/70">{String(i + 1).padStart(2, "0")}</div>
                  <h2>{t(s.title)}</h2>
                  {s.blocks.map((b, k) => (
                    <RenderBlock key={k} b={b} />
                  ))}
                  {s.id === "api" && (
                    <div className="flex flex-wrap gap-3">
                      <a href={`${REPO}/blob/main/docs/04_PYTHON_AND_RUST_API.md`} target="_blank" rel="noreferrer" className="glass inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm text-white hover:bg-white/[0.08]">
                        {t({ en: "Full API reference", tr: "Tam API başvurusu" })} <ArrowUpRight className="h-4 w-4" />
                      </a>
                      {sdk === "rust" && (
                        <a href="https://docs.rs/quatron-core" target="_blank" rel="noreferrer" className="glass inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm text-white hover:bg-white/[0.08]">
                          docs.rs <ArrowUpRight className="h-4 w-4" />
                        </a>
                      )}
                    </div>
                  )}
                </section>
              ))}
            </motion.article>
          </AnimatePresence>
        </div>
      </div>
    </>
  );
}
