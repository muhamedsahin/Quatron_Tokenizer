import snapshots from "../data/snapshots.json";

export type TokenInfo = {
  index: number;
  id: number;
  text: string;
  hex: string;
  start: number;
  end: number;
  domain_id: number;
  is_special: boolean;
  is_think: boolean;
  values: number[];
  statuses: number[];
};

export type TokenizeResult = {
  vocab_size: number;
  vocab_hash: string;
  n_bytes: number;
  n_tokens: number;
  bytes_per_token: number;
  lossless: boolean;
  channels: { id: number; name: string; doc: string }[];
  status_names: string[];
  tokens: TokenInfo[];
};

export type TokenizeArgs = {
  text: string;
  target: number;
  domain: string;
  bos: boolean;
  eos: boolean;
};

export type Backend = "api" | "wasm" | "snapshot";

type WasmModule = {
  default: (input?: unknown) => Promise<unknown>;
  tokenize_json: (text: string, target: number, domain: string, bos: boolean, eos: boolean) => string;
};

let wasmPromise: Promise<WasmModule> | null = null;
// `?engine=wasm` forces the in-browser engine even when a local API is reachable.
let apiDisabled =
  location.protocol === "file:" ||
  location.hostname.endsWith(".github.io") ||
  new URLSearchParams(location.search).get("engine") === "wasm";

function loadWasm(): Promise<WasmModule> {
  if (!wasmPromise) {
    const url = new URL("./pkg/quatron_wasm.js", document.baseURI).href;
    wasmPromise = import(/* @vite-ignore */ url)
      .then(async (m: WasmModule) => {
        await m.default();
        return m;
      })
      .catch((e) => {
        wasmPromise = null;
        throw e;
      });
  }
  return wasmPromise;
}

async function viaApi(args: TokenizeArgs, signal?: AbortSignal): Promise<TokenizeResult | null> {
  if (apiDisabled) return null;
  try {
    const r = await fetch("./api/tokenize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(args),
      signal,
    });
    if (r.ok && r.headers.get("content-type")?.includes("json")) return (await r.json()) as TokenizeResult;
    if (r.status === 400 || r.status === 413) {
      const body = await r.json().catch(() => ({}));
      throw new Error(body.error || `HTTP ${r.status}`);
    }
    apiDisabled = true; // static hosting: stop asking
    return null;
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    if ((e as Error).message && !(e instanceof TypeError)) throw e;
    apiDisabled = true;
    return null;
  }
}

function viaSnapshot(args: TokenizeArgs): TokenizeResult | null {
  if (args.target !== 81920 || args.domain !== "auto" || args.bos || args.eos) return null;
  const hit = (snapshots as { text: string; result: TokenizeResult }[]).find((s) => s.text === args.text);
  return hit ? hit.result : null;
}

/** Runs the real tokenizer: local Python API first, then Rust→WASM in the browser, then recorded output. */
export async function tokenize(
  args: TokenizeArgs,
  signal?: AbortSignal,
): Promise<{ result: TokenizeResult; backend: Backend }> {
  const api = await viaApi(args, signal);
  if (api) return { result: api, backend: "api" };
  try {
    const m = await loadWasm();
    const json = m.tokenize_json(args.text, args.target, args.domain, args.bos, args.eos);
    return { result: JSON.parse(json) as TokenizeResult, backend: "wasm" };
  } catch (e) {
    const snap = viaSnapshot(args);
    if (snap) return { result: snap, backend: "snapshot" };
    throw e instanceof Error ? e : new Error(String(e));
  }
}

/** Starts downloading the WASM engine early (e.g. when the user hovers the Playground link). */
export function prefetchEngine() {
  if (apiDisabled) loadWasm().catch(() => {});
}

export const DOMAIN_META = [
  { key: "tr", short: "TR", color: "var(--color-tr)", en: "Turkish", tr: "Türkçe" },
  { key: "en", short: "EN", color: "var(--color-en)", en: "English", tr: "İngilizce" },
  { key: "code", short: "CODE", color: "var(--color-code)", en: "Code", tr: "Kod" },
  { key: "math", short: "MATH", color: "var(--color-math)", en: "Math", tr: "Matematik" },
] as const;

export const CTRL_META = { key: "ctrl", short: "CTRL", color: "var(--color-ctrl)", en: "Control", tr: "Kontrol" };

export function domainOf(t: Pick<TokenInfo, "domain_id" | "is_special" | "is_think">) {
  if (t.is_special || t.is_think) return CTRL_META;
  return DOMAIN_META[t.domain_id] ?? CTRL_META;
}

export function visible(text: string) {
  return text.replaceAll(" ", "·").replaceAll("\n", "↵").replaceAll("\t", "⇥") || "∅";
}
