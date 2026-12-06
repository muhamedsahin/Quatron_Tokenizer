import { Link } from "react-router-dom";
import { useLang } from "../i18n";
import { Logo, REPO } from "./Nav";

export default function Footer() {
  const { t } = useLang();
  const cols = [
    {
      title: t({ en: "Product", tr: "Ürün" }),
      links: [
        { label: t({ en: "Overview", tr: "Genel bakış" }), to: "/" },
        { label: t({ en: "Playground", tr: "Dene" }), to: "/playground" },
        { label: t({ en: "Benchmarks", tr: "Benchmarklar" }), to: "/benchmarks" },
      ],
    },
    {
      title: t({ en: "Docs", tr: "Dokümantasyon" }),
      links: [
        { label: "Python", to: "/docs?sdk=python" },
        { label: "Rust", to: "/docs?sdk=rust" },
        { label: "CLI", to: "/docs?sdk=rust&s=cli" },
      ],
    },
    {
      title: t({ en: "Packages", tr: "Paketler" }),
      links: [
        { label: "PyPI", href: "https://pypi.org/project/quatron-tokenizer/" },
        { label: "crates.io", href: "https://crates.io/crates/quatron-core" },
        { label: "Hugging Face", href: "https://huggingface.co/muhamedsahin/QuatronTokenizer" },
        { label: "GitHub", href: REPO },
      ],
    },
  ];
  return (
    <footer className="relative mt-32 border-t border-white/[0.06]">
      <div className="mx-auto grid max-w-6xl gap-12 px-6 py-16 md:grid-cols-[1.4fr_1fr_1fr_1fr]">
        <div>
          <Link to="/" className="flex items-center gap-2.5 text-[15px] font-semibold text-white">
            <Logo /> Quatron<span className="-ml-2.5 font-normal text-zinc-500">Tokenizer</span>
          </Link>
          <p className="mt-4 max-w-xs text-sm leading-6 text-zinc-500">
            {t({
              en: "One lossless, causal tokenizer for Turkish, English, source code and math.",
              tr: "Türkçe, İngilizce, kaynak kod ve matematik için tek, kayıpsız ve nedensel tokenizer.",
            })}
          </p>
          <p className="mt-6 font-mono text-xs text-zinc-600">Apache-2.0 · v0.1.0 · Rust 1.87+ · Python 3.11+</p>
        </div>
        {cols.map((c) => (
          <div key={c.title}>
            <h4 className="text-xs font-semibold tracking-[0.16em] text-zinc-500 uppercase">{c.title}</h4>
            <ul className="mt-4 space-y-2.5">
              {c.links.map((l) => (
                <li key={l.label}>
                  {"to" in l && l.to ? (
                    <Link to={l.to} className="text-sm text-zinc-400 transition hover:text-white">
                      {l.label}
                    </Link>
                  ) : (
                    <a href={(l as { href: string }).href} target="_blank" rel="noreferrer" className="text-sm text-zinc-400 transition hover:text-white">
                      {l.label} ↗
                    </a>
                  )}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <div className="pointer-events-none overflow-hidden">
        <div className="mx-auto max-w-6xl px-6">
          <p className="translate-y-[28%] text-center font-semibold tracking-[-0.06em] text-white/[0.035] select-none" style={{ fontSize: "clamp(4rem, 15vw, 12rem)", lineHeight: 1 }}>
            QUATRON
          </p>
        </div>
      </div>
    </footer>
  );
}
