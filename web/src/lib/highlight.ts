import type { HighlighterCore, ThemeRegistrationRaw } from "shiki/core";

export type CodeLang = "python" | "rust" | "bash" | "toml" | "powershell" | "json" | "text";

/** A theme tuned to the site palette (violet keywords, cyan calls, emerald strings, amber numbers). */
const quatronTheme: ThemeRegistrationRaw = {
  name: "quatron-night",
  type: "dark",
  colors: { "editor.background": "#00000000", "editor.foreground": "#d4d4e4" },
  // Shiki reads `settings` first, so the rules live there (an empty array would hide them).
  settings: [
    { settings: { foreground: "#d4d4e4", background: "#00000000" } },
    { scope: ["comment", "punctuation.definition.comment"], settings: { foreground: "#6b6b85", fontStyle: "italic" } },
    { scope: ["keyword", "storage", "storage.type", "storage.modifier", "keyword.control"], settings: { foreground: "#c4b5fd" } },
    { scope: ["keyword.operator", "punctuation.separator", "punctuation.terminator"], settings: { foreground: "#a1a1b8" } },
    { scope: ["string", "string.quoted", "punctuation.definition.string"], settings: { foreground: "#6ee7b7" } },
    { scope: ["constant.numeric", "constant.language", "constant.character"], settings: { foreground: "#fcd34d" } },
    { scope: ["entity.name.function", "support.function", "meta.function-call", "variable.function"], settings: { foreground: "#67e8f9" } },
    { scope: ["entity.name.type", "support.type", "entity.name.class", "support.class", "entity.name.namespace"], settings: { foreground: "#f9a8d4" } },
    { scope: ["variable.parameter", "variable.other.member"], settings: { foreground: "#fda4af" } },
    { scope: ["entity.name.macro", "support.macro", "meta.macro"], settings: { foreground: "#fdba74" } },
    { scope: ["entity.name.tag", "meta.attribute"], settings: { foreground: "#93c5fd" } },
    { scope: ["support.variable", "variable.language"], settings: { foreground: "#f0abfc" } },
  ],
};

let hl: Promise<HighlighterCore> | null = null;

function getHighlighter() {
  if (!hl) {
    hl = (async () => {
      const [{ createHighlighterCore }, { createJavaScriptRegexEngine }] = await Promise.all([
        import("shiki/core"),
        import("shiki/engine/javascript"),
      ]);
      return createHighlighterCore({
        themes: [quatronTheme],
        langs: [
          import("@shikijs/langs/python"),
          import("@shikijs/langs/rust"),
          import("@shikijs/langs/bash"),
          import("@shikijs/langs/toml"),
          import("@shikijs/langs/powershell"),
          import("@shikijs/langs/json"),
        ],
        engine: createJavaScriptRegexEngine(),
      });
    })();
  }
  return hl;
}

export async function highlight(code: string, lang: CodeLang): Promise<string> {
  const h = await getHighlighter();
  return h.codeToHtml(code, { lang: lang === "text" ? "text" : lang, theme: "quatron-night" });
}
