import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

export type Lang = "tr" | "en";
export type Text = { en: string; tr: string };

type LangState = {
  lang: Lang;
  /** "manual" when the visitor picked a language, otherwise detected from location */
  source: "manual" | "location" | "default";
  country: string;
  setLang: (l: Lang) => void;
  t: (x: Text) => string;
  fmt: (n: number, digits?: number) => string;
};

const LangContext = createContext<LangState | null>(null);

const MANUAL_KEY = "quatron-language";
const COUNTRY_KEY = "quatron-country";

function read(store: "localStorage" | "sessionStorage", key: string): string | null {
  try {
    return window[store].getItem(key);
  } catch {
    return null;
  }
}
function write(store: "localStorage" | "sessionStorage", key: string, value: string) {
  try {
    window[store].setItem(key, value);
  } catch {
    /* private mode etc. */
  }
}

/** Instant, offline first guess: the visitor's time zone says where they are. */
function guessFromTimeZone(): Lang {
  try {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
    return tz === "Europe/Istanbul" || tz === "Asia/Istanbul" ? "tr" : "en";
  } catch {
    return "en";
  }
}

/** Country code from the serving proxy (server.py / Cloudflare) or a public IP-country lookup. */
async function detectCountry(): Promise<string> {
  const isStatic = location.protocol === "file:" || location.hostname.endsWith(".github.io");
  if (!isStatic) {
    try {
      const r = await fetch("./api/locale", { signal: AbortSignal.timeout(1500) });
      if (r.ok && r.headers.get("content-type")?.includes("json")) {
        const cc = String((await r.json()).country || "");
        if (/^[A-Z]{2}$/.test(cc)) return cc;
      }
    } catch {
      /* fall through */
    }
  }
  const r = await fetch("https://api.country.is/", {
    credentials: "omit",
    referrerPolicy: "no-referrer",
    signal: AbortSignal.timeout(3000),
  });
  if (!r.ok) return "";
  const cc = String((await r.json()).country || "").toUpperCase();
  return /^[A-Z]{2}$/.test(cc) ? cc : "";
}

export function LangProvider({ children }: { children: ReactNode }) {
  const manual = read("localStorage", MANUAL_KEY);
  const cached = read("sessionStorage", COUNTRY_KEY) ?? "";
  const [state, setState] = useState<{ lang: Lang; source: LangState["source"]; country: string }>(() => {
    if (manual === "tr" || manual === "en") return { lang: manual, source: "manual", country: cached };
    if (cached) return { lang: cached === "TR" ? "tr" : "en", source: "location", country: cached };
    return { lang: guessFromTimeZone(), source: "default", country: "" };
  });
  const manualRef = useRef(manual === "tr" || manual === "en");

  useEffect(() => {
    if (manualRef.current || cached) return;
    let alive = true;
    detectCountry()
      .then((cc) => {
        if (!alive || !cc) return;
        write("sessionStorage", COUNTRY_KEY, cc);
        if (!manualRef.current) setState({ lang: cc === "TR" ? "tr" : "en", source: "location", country: cc });
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [cached]);

  useEffect(() => {
    document.documentElement.lang = state.lang;
    document.title = state.lang === "tr" ? "QuatronTokenizer — Her dil. Tek token akışı." : "QuatronTokenizer — Every language. One token stream.";
  }, [state.lang]);

  const setLang = useCallback((l: Lang) => {
    manualRef.current = true;
    write("localStorage", MANUAL_KEY, l);
    setState((s) => ({ ...s, lang: l, source: "manual" }));
  }, []);

  const value = useMemo<LangState>(() => {
    const locale = state.lang === "tr" ? "tr-TR" : "en-US";
    return {
      ...state,
      setLang,
      t: (x) => x[state.lang],
      fmt: (n, digits = 0) =>
        n.toLocaleString(locale, { minimumFractionDigits: digits, maximumFractionDigits: digits }),
    };
  }, [state, setLang]);

  return <LangContext.Provider value={value}>{children}</LangContext.Provider>;
}

export function useLang() {
  const ctx = useContext(LangContext);
  if (!ctx) throw new Error("useLang must be used inside <LangProvider>");
  return ctx;
}
