import { Check, Copy, FileCode2, Terminal } from "lucide-react";
import { useEffect, useState } from "react";
import { useLang } from "../i18n";
import { highlight, type CodeLang } from "../lib/highlight";
import { useCopy } from "./ui";

export default function CodeBlock({
  code,
  lang,
  file,
  className = "",
}: {
  code: string;
  lang: CodeLang;
  file?: string;
  className?: string;
}) {
  const [html, setHtml] = useState<string | null>(null);
  const { copied, copy } = useCopy();
  const { t } = useLang();

  useEffect(() => {
    let alive = true;
    highlight(code, lang)
      .then((h) => alive && setHtml(h))
      .catch(() => alive && setHtml(null));
    return () => {
      alive = false;
    };
  }, [code, lang]);

  const isShell = lang === "bash" || lang === "powershell";
  const copyText = isShell ? code.split("\n").filter((l) => !l.trim().startsWith("#")).join("\n").trim() : code;

  return (
    <div className={`group relative overflow-hidden rounded-2xl border border-white/[0.08] bg-[#0b0b12]/80 shadow-[0_20px_60px_-30px_rgb(0_0_0/0.9)] backdrop-blur ${className}`}>
      <div className="flex items-center justify-between border-b border-white/[0.06] bg-white/[0.02] px-4 py-2.5">
        <div className="flex items-center gap-3">
          <div className="flex gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-white/10" />
            <span className="h-2.5 w-2.5 rounded-full bg-white/10" />
            <span className="h-2.5 w-2.5 rounded-full bg-white/10" />
          </div>
          <span className="flex items-center gap-1.5 font-mono text-xs text-zinc-500">
            {isShell ? <Terminal className="h-3.5 w-3.5" /> : <FileCode2 className="h-3.5 w-3.5" />}
            {file ?? (isShell ? "terminal" : lang)}
          </span>
        </div>
        <button
          onClick={() => copy(copyText)}
          className="flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs text-zinc-500 transition hover:bg-white/5 hover:text-white"
          aria-label={t({ en: "Copy code", tr: "Kodu kopyala" })}
        >
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
          {copied ? t({ en: "Copied", tr: "Kopyalandı" }) : t({ en: "Copy", tr: "Kopyala" })}
        </button>
      </div>
      {html ? (
        <div className="shiki-wrap thin-scroll" dangerouslySetInnerHTML={{ __html: html }} />
      ) : (
        <div className="shiki-wrap thin-scroll">
          <pre>
            <code className="text-zinc-300">{code}</code>
          </pre>
        </div>
      )}
    </div>
  );
}
