import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";
import {
  ArrowRight,
  ArrowUpRight,
  Binary,
  Boxes,
  Brain,
  Cpu,
  Globe2,
  Layers,
  MemoryStick,
  Play,
  Radio,
  ShieldCheck,
  Sigma,
  Sparkles,
} from "lucide-react";
import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import ChannelMatrix from "../components/ChannelMatrix";
import CodeBlock from "../components/CodeBlock";
import Pipeline from "../components/Pipeline";
import TokenPrism from "../components/TokenPrism";
import { CopyPill, Counter, Kicker, Reveal, SectionHead, SplitWords, Spotlight } from "../components/ui";
import hero from "../data/hero.json";
import { COMPARE, MAX_SPEEDUP, MIN_SPEEDUP } from "../data/bench";
import { useLang } from "../i18n";
import { prefetchEngine } from "../lib/tokenize";

const ease = [0.22, 1, 0.36, 1] as const;

function Hero() {
  const { t } = useLang();
  const ref = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start end", "start 25%"] });
  const rotateX = useTransform(scrollYProgress, [0, 1], [reduce ? 0 : 18, 0]);
  const scale = useTransform(scrollYProgress, [0, 1], [reduce ? 1 : 0.92, 1]);
  const opacity = useTransform(scrollYProgress, [0, 0.6], [0.5, 1]);

  return (
    <section className="relative overflow-hidden pt-36 pb-24 sm:pt-44">
      <div className="bg-grid pointer-events-none absolute inset-0 -z-10" />
      <div className="mx-auto max-w-6xl px-6 text-center">
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7, ease }}>
          <Link
            to="/docs"
            className="group glass inline-flex items-center gap-2 rounded-full py-1 pr-3 pl-1 text-xs text-zinc-300 transition hover:border-white/20"
          >
            <span className="rounded-full bg-gradient-to-r from-violet-500 to-fuchsia-500 px-2 py-0.5 text-[10px] font-semibold tracking-wide text-white uppercase">v0.1.0</span>
            {t({ en: "Now on PyPI, crates.io & Hugging Face", tr: "PyPI, crates.io ve Hugging Face’te yayında" })}
            <ArrowRight className="h-3.5 w-3.5 transition group-hover:translate-x-0.5" />
          </Link>
        </motion.div>

        <h1 className="mx-auto mt-8 max-w-5xl text-[clamp(2.9rem,8.4vw,6.6rem)] leading-[0.95] font-semibold tracking-[-0.055em] text-white">
          <SplitWords text={t({ en: "Every language.", tr: "Her dil." })} className="text-dim-gradient" delay={0.1} />
          <br />
          <SplitWords
            text={t({ en: "One token stream.", tr: "Tek token akışı." })}
            delay={0.32}
            className="font-serif font-normal tracking-[-0.02em] text-gradient italic"
          />
        </h1>

        <motion.p
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, delay: 0.2, ease }}
          className="mx-auto mt-8 max-w-2xl text-lg leading-8 text-pretty text-zinc-400 sm:text-xl"
        >
          {t({
            en: "QuatronTokenizer routes Turkish, English, source code and math to three specialist engines, then merges them into one lossless, causal vocabulary for language models.",
            tr: "QuatronTokenizer Türkçe, İngilizce, kaynak kod ve matematiği üç uzman motora yönlendirir; ardından hepsini dil modelleri için tek, kayıpsız ve nedensel bir sözlükte birleştirir.",
          })}
        </motion.p>

        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, delay: 0.28, ease }}
          className="mt-10 flex flex-wrap items-center justify-center gap-3"
        >
          <Link
            to="/playground"
            onMouseEnter={prefetchEngine}
            className="group relative inline-flex items-center gap-2 overflow-hidden rounded-xl bg-white px-6 py-3.5 text-sm font-semibold text-zinc-950 shadow-[0_0_40px_-8px_rgb(196_181_253/0.7)] transition hover:shadow-[0_0_60px_-6px_rgb(196_181_253/0.9)]"
          >
            <Play className="h-4 w-4 fill-current" />
            {t({ en: "Try it live", tr: "Canlı dene" })}
            <ArrowRight className="h-4 w-4 transition group-hover:translate-x-0.5" />
            <span className="absolute inset-0 -translate-x-full bg-gradient-to-r from-transparent via-violet-200/60 to-transparent transition-transform duration-700 group-hover:translate-x-full" />
          </Link>
          <Link to="/docs" className="glass inline-flex items-center gap-2 rounded-xl px-6 py-3.5 text-sm font-semibold text-white transition hover:bg-white/[0.08]">
            {t({ en: "Read the docs", tr: "Dokümantasyonu oku" })}
          </Link>
        </motion.div>
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.36, duration: 0.45 }} className="mt-5 flex justify-center">
          <CopyPill cmd="pip install quatron-tokenizer" />
        </motion.div>
      </div>

      <div ref={ref} className="mx-auto mt-20 max-w-4xl px-4 [perspective:1400px] sm:px-6">
        <motion.div style={{ rotateX, scale, opacity, transformOrigin: "50% 0%" }}>
          <TokenPrism />
        </motion.div>
      </div>
    </section>
  );
}

function Marquee() {
  const items = ["Rust 1.87+", "PyO3 · abi3", "NumPy zero-copy", "Rayon", "WebAssembly", "KOKTEN2S", "FiLM-ready", "128-aligned", "UTF-8 lossless", "<think>", "PyPI", "crates.io", "Hugging Face"];
  return (
    <div className="mask-fade-x relative overflow-hidden border-y border-white/[0.06] py-5">
      <div className="flex w-max animate-marquee gap-12 pr-12 hover:[animation-play-state:paused]">
        {[...items, ...items].map((x, i) => (
          <span key={i} className="flex items-center gap-3 font-mono text-sm whitespace-nowrap text-zinc-500">
            <Sparkles className="h-3.5 w-3.5 text-violet-400/60" />
            {x}
          </span>
        ))}
      </div>
    </div>
  );
}

function Stats() {
  const { t, fmt } = useLang();
  const stats = [
    { v: <Counter to={3} />, l: t({ en: "specialist engines", tr: "uzman motor" }) },
    { v: <Counter to={20} />, l: t({ en: "causal channels per token", tr: "token başına nedensel kanal" }) },
    { v: <Counter to={22} />, l: t({ en: "programming languages", tr: "programlama dili" }) },
    { v: <Counter to={100} suffix="%" />, l: t({ en: "byte-lossless round-trip", tr: "bayt kayıpsız geri dönüş" }) },
    {
      v: (
        <>
          <Counter to={MIN_SPEEDUP} digits={1} />–<Counter to={MAX_SPEEDUP} digits={1} suffix="×" />
        </>
      ),
      l: t({ en: "faster than tiktoken*", tr: "tiktoken’dan hızlı*" }),
    },
    { v: <Counter to={61.7} digits={1} suffix=" MB" />, l: t({ en: "RSS with all 3 engines", tr: "3 motor yüklüyken RSS" }) },
  ];
  return (
    <section className="mx-auto max-w-6xl px-6 py-24">
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-3xl border border-white/[0.07] bg-white/[0.06] md:grid-cols-3 lg:grid-cols-6">
        {stats.map((s, i) => (
          <Reveal key={i} delay={i * 0.05} className="bg-ink-950/90 px-6 py-8 backdrop-blur">
            <div className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">{s.v}</div>
            <div className="mt-2 text-sm leading-5 text-zinc-500">{s.l}</div>
          </Reveal>
        ))}
      </div>
      <p className="mt-4 text-xs text-zinc-600">
        *{" "}
        {t({
          en: `Python batch encoding vs. the fastest tiktoken encoding per domain (8 threads, median of 5). Mixed corpus: ${fmt(COMPARE[4].data.quatron.mbps, 1)} vs ${fmt(COMPARE[4].data.o200k.mbps, 1)} MB/s.`,
          tr: `Python toplu kodlama, her alanda en hızlı tiktoken kodlamasına karşı (8 iş parçacığı, 5 koşunun medyanı). Karma derlem: ${fmt(COMPARE[4].data.quatron.mbps, 1)} / ${fmt(COMPARE[4].data.o200k.mbps, 1)} MB/sn.`,
        })}{" "}
        <Link to="/benchmarks" className="text-zinc-400 underline decoration-white/20 underline-offset-4 hover:text-white">
          {t({ en: "See all benchmarks", tr: "Tüm benchmarklar" })}
        </Link>
      </p>
    </section>
  );
}

function Mission() {
  const { t } = useLang();
  const word = (hero as unknown as Record<string, [string, number, number][]>).word;
  const gloss = [
    { en: "eye", tr: "göz" },
    { en: "→ glasses", tr: "→ gözlük" },
    { en: "→ optician", tr: "→ gözlükçü" },
    { en: "plural", tr: "çoğul" },
    { en: "our", tr: "bizim" },
    { en: "from", tr: "-den hâli" },
  ];
  const [hover, setHover] = useState<number | null>(null);

  const cards = [
    {
      icon: Globe2,
      c: "var(--color-tr)",
      title: t({ en: "Morphology, not frequency", tr: "Frekans değil, morfoloji" }),
      body: t({
        en: "A single Turkish word can hold a whole sentence. Generic BPE cuts it wherever byte pairs were common in English-heavy data. KöktenV2 cuts at real root and suffix boundaries.",
        tr: "Tek bir Türkçe kelime koca bir cümle taşıyabilir. Genel BPE onu İngilizce ağırlıklı veride sık geçen bayt çiftlerine göre böler. KöktenV2 ise gerçek kök ve ek sınırlarından keser.",
      }),
    },
    {
      icon: Sigma,
      c: "var(--color-math)",
      title: t({ en: "Digits stay digits", tr: "Rakamlar rakam kalır" }),
      body: t({
        en: "123 becomes 1 · 2 · 3, in code and in LaTeX. Arithmetic stays compositional instead of hiding inside opaque multi-digit blobs.",
        tr: "123, kodda da LaTeX’te de 1 · 2 · 3 olur. Aritmetik, anlamsız çok basamaklı parçaların içine gizlenmez; birleşimsel kalır.",
      }),
    },
    {
      icon: Layers,
      c: "var(--color-ctrl)",
      title: t({ en: "One ID space for everything", tr: "Her şey için tek ID uzayı" }),
      body: t({
        en: "Three engines share one 128-aligned vocabulary: the same control tokens, the same byte fallback, single-token <think> boundaries. Your model sees one stream.",
        tr: "Üç motor 128’e hizalı tek bir sözlüğü paylaşır: aynı kontrol tokenları, aynı bayt yedeği, tek tokenlık <think> sınırları. Modelin tek bir akış görür.",
      }),
    },
  ];

  return (
    <section className="relative mx-auto max-w-6xl px-6 py-24">
      <SectionHead
        kicker={t({ en: "Why Quatron", tr: "Neden Quatron" })}
        title={t({ en: "Tokenizers were built for English.", tr: "Tokenizer’lar İngilizce için yapıldı." })}
        accent={t({ en: "The rest of the world deserves better.", tr: "Dünyanın geri kalanı daha iyisini hak ediyor." })}
        desc={t({
          en: "Our goal is simple: a tokenizer that respects how each language actually works, keeps every byte, and never peeks at the future, so models learn structure instead of fighting their own input.",
          tr: "Amacımız basit: her dilin gerçekte nasıl çalıştığına saygı duyan, her baytı koruyan ve asla geleceğe bakmayan bir tokenizer. Böylece modeller kendi girdileriyle boğuşmak yerine yapıyı öğrenir.",
        })}
      />

      {/* Morphology showcase */}
      <Reveal delay={0.1} className="mt-14">
        <div className="card overflow-hidden p-6 sm:p-10">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="font-mono text-xs tracking-[0.18em] text-zinc-500 uppercase">{t({ en: "Real QuatronTokenizer output", tr: "Gerçek QuatronTokenizer çıktısı" })}</span>
            <span className="font-mono text-xs text-zinc-500">
              "{word.map((w) => w[0]).join("")}" = {t({ en: "“from our opticians”", tr: "“bizim gözlükçülerden”" })}
            </span>
          </div>
          <div className="mt-10 flex flex-wrap items-end justify-center gap-2 sm:gap-3">
            {word.map(([s, id], i) => (
              <motion.div
                key={i}
                onHoverStart={() => setHover(i)}
                onHoverEnd={() => setHover(null)}
                initial={{ opacity: 0, y: 30, rotateX: -60 }}
                whileInView={{ opacity: 1, y: 0, rotateX: 0 }}
                viewport={{ once: true, margin: "-60px" }}
                transition={{ type: "spring", stiffness: 260, damping: 22, delay: 0.15 + i * 0.12 }}
                className="flex cursor-default flex-col items-center gap-3"
              >
                <span
                  className="rounded-2xl border px-4 py-3 text-4xl font-semibold tracking-tight text-white transition-all duration-300 sm:px-5 sm:text-6xl"
                  style={{
                    borderColor: `color-mix(in oklab, var(--color-tr) ${hover === i ? 80 : 40}%, transparent)`,
                    background: `color-mix(in oklab, var(--color-tr) ${hover === i ? 30 : i === 0 ? 22 : 12}%, transparent)`,
                    boxShadow: hover === i ? "0 0 50px -10px var(--color-tr)" : "none",
                    transform: hover === i ? "translateY(-6px)" : undefined,
                  }}
                >
                  {s}
                </span>
                <span className="font-mono text-[11px] text-zinc-500">#{id}</span>
                <span className={`text-sm transition-colors ${hover === i ? "text-white" : "text-zinc-400"}`}>{t(gloss[i])}</span>
              </motion.div>
            ))}
          </div>
          <p className="mx-auto mt-10 max-w-2xl text-center text-sm leading-6 text-zinc-500">
            {t({
              en: "Six tokens, six morphemes: root, derivation, derivation, plural, possessive, case. Each piece means something, so the model can reuse it across thousands of words.",
              tr: "Altı token, altı biçimbirim: kök, yapım eki, yapım eki, çoğul, iyelik, hâl eki. Her parçanın bir anlamı var; model onu binlerce kelimede yeniden kullanabilir.",
            })}
          </p>
        </div>
      </Reveal>

      <div className="mt-6 grid gap-6 md:grid-cols-3">
        {cards.map((c, i) => (
          <Reveal key={i} delay={i * 0.08}>
            <Spotlight className="h-full p-7">
              <span className="grid h-11 w-11 place-items-center rounded-xl ring-1" style={{ background: `color-mix(in oklab, ${c.c} 15%, transparent)`, boxShadow: `inset 0 0 0 1px color-mix(in oklab, ${c.c} 35%, transparent)` }}>
                <c.icon className="h-5 w-5 text-white" />
              </span>
              <h3 className="mt-6 text-lg font-semibold text-white">{c.title}</h3>
              <p className="mt-3 text-[15px] leading-7 text-zinc-400">{c.body}</p>
            </Spotlight>
          </Reveal>
        ))}
      </div>
    </section>
  );
}

function HowItWorks() {
  const { t } = useLang();
  const rules = [
    { k: "```lang", v: t({ en: "Fenced code goes to Codex in that language", tr: "Çitli kod, o dilde Codex’e gider" }), c: "var(--color-code)" },
    { k: "$$ … $$", v: t({ en: "LaTeX spans go to the math engine", tr: "LaTeX alanları matematik motoruna gider" }), c: "var(--color-math)" },
    { k: "ç ğ ı ö ş ü", v: t({ en: "Turkish cues route prose to KöktenV2", tr: "Türkçe ipuçları metni KöktenV2’ye yönlendirir" }), c: "var(--color-tr)" },
    { k: "ASCII prose", v: t({ en: "English prose goes to EnglishTokenizer", tr: "İngilizce metin EnglishTokenizer’a gider" }), c: "var(--color-en)" },
  ];
  return (
    <section className="relative mx-auto max-w-6xl px-6 py-24">
      <SectionHead
        kicker={t({ en: "How it works", tr: "Nasıl çalışır" })}
        title={t({ en: "A router reads the bytes.", tr: "Yönlendirici baytları okur." })}
        accent={t({ en: "Specialists do the rest.", tr: "Gerisini uzmanlar yapar." })}
        desc={t({
          en: "The causal router streams through UTF-8 in O(1) memory and decides, byte by byte, which engine owns each span. It never looks ahead, so training and generation tokenize the same way.",
          tr: "Nedensel yönlendirici UTF-8 akışını O(1) bellekle okur ve her alanın hangi motora ait olduğuna bayt bayt karar verir. Asla ileriye bakmaz; eğitim ve üretim aynı şekilde tokenlara ayrılır.",
        })}
      />
      <Reveal delay={0.1} className="mt-14">
        <div className="card bg-dots p-4 sm:p-8">
          <Pipeline />
        </div>
      </Reveal>
      <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {rules.map((r, i) => (
          <Reveal key={i} delay={i * 0.06}>
            <div className="card h-full px-5 py-4">
              <div className="flex items-center gap-2 font-mono text-sm text-white">
                <span className="h-2 w-2 rounded-full" style={{ background: r.c }} />
                {r.k}
              </div>
              <p className="mt-2 text-sm leading-6 text-zinc-400">{r.v}</p>
            </div>
          </Reveal>
        ))}
      </div>
    </section>
  );
}

function Bento() {
  const { t } = useLang();
  const hexBytes = Array.from(new TextEncoder().encode("Merhaba dünya!")).map((b) => b.toString(16).padStart(2, "0"));
  return (
    <section className="mx-auto max-w-6xl px-6 py-24">
      <SectionHead
        center
        kicker={t({ en: "Built for training", tr: "Eğitim için tasarlandı" })}
        title={t({ en: "Everything a model pipeline needs.", tr: "Bir model hattının ihtiyacı olan her şey." })}
        accent={t({ en: "Nothing it doesn’t.", tr: "Fazlası yok." })}
      />
      <div className="mt-14 grid auto-rows-[minmax(200px,auto)] gap-5 md:grid-cols-6">
        <Reveal className="md:col-span-4">
          <Spotlight className="flex h-full flex-col justify-between p-7">
            <div>
              <ShieldCheck className="h-6 w-6 text-emerald-400" />
              <h3 className="mt-5 text-2xl font-semibold text-white">{t({ en: "100% byte-lossless", tr: "%100 bayt kayıpsız" })}</h3>
              <p className="mt-2 max-w-md text-[15px] leading-7 text-zinc-400">
                {t({
                  en: "Every token maps back to its exact bytes, including emoji, broken UTF-8 and whitespace. 256 byte-fallback IDs mean nothing is ever <unk>.",
                  tr: "Her token tam olarak kendi baytlarına geri döner: emoji, bozuk UTF-8 ve boşluklar dahil. 256 bayt yedek ID sayesinde hiçbir şey <unk> olmaz.",
                })}
              </p>
            </div>
            <div className="mt-6 flex flex-wrap gap-1.5 font-mono text-xs">
              {hexBytes.map((h, i) => (
                <motion.span
                  key={i}
                  initial={{ opacity: 0, y: 8 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: 0.3 + i * 0.04 }}
                  className="rounded-md border border-emerald-400/20 bg-emerald-400/[0.07] px-2 py-1 text-emerald-200"
                >
                  {h}
                </motion.span>
              ))}
              <span className="px-2 py-1 text-zinc-500">→ "Merhaba dünya!" ✓</span>
            </div>
          </Spotlight>
        </Reveal>
        <Reveal className="md:col-span-2" delay={0.06}>
          <Spotlight className="h-full p-7">
            <Boxes className="h-6 w-6 text-violet-300" />
            <h3 className="mt-5 text-xl font-semibold text-white">{t({ en: "Three vocab sizes", tr: "Üç sözlük boyutu" })}</h3>
            <div className="mt-5 space-y-3">
              {[
                [65_536, 0.8, "512 × 128"],
                [81_920, 1, "640 × 128"],
                [97_920, 1.195, "765 × 128"],
              ].map(([n, w, s]) => (
                <div key={n as number}>
                  <div className="mb-1 flex justify-between font-mono text-xs text-zinc-400">
                    <span className={n === 81_920 ? "text-white" : ""}>
                      {(n as number).toLocaleString("en-US")} {n === 81_920 && <span className="text-violet-300">{t({ en: "default", tr: "varsayılan" })}</span>}
                    </span>
                    <span className="text-zinc-600">{s}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-white/[0.05]">
                    <motion.div
                      initial={{ width: 0 }}
                      whileInView={{ width: `${((w as number) / 1.2) * 100}%` }}
                      viewport={{ once: true }}
                      transition={{ duration: 1.2, ease }}
                      className="h-full rounded-full bg-gradient-to-r from-violet-500 to-fuchsia-400"
                    />
                  </div>
                </div>
              ))}
            </div>
            <p className="mt-4 text-sm text-zinc-500">{t({ en: "Aligned to 128 for Tensor Cores & TPUs.", tr: "Tensor Core ve TPU’lar için 128’e hizalı." })}</p>
          </Spotlight>
        </Reveal>

        {[
          { icon: Binary, c: "text-cyan-300", span: "md:col-span-2", title: t({ en: "Zero-copy NumPy", tr: "Sıfır kopya NumPy" }), body: t({ en: "Results arrive as Python buffers; numpy.asarray() wraps them without copying a byte.", tr: "Sonuçlar Python buffer olarak gelir; numpy.asarray() tek bayt kopyalamadan sarar." }) },
          { icon: Cpu, c: "text-amber-300", span: "md:col-span-2", title: t({ en: "GIL-free batches", tr: "GIL’siz toplu kodlama" }), body: t({ en: "encode_batch releases the GIL and fans out over Rayon threads.", tr: "encode_batch GIL’i bırakır ve işi Rayon iş parçacıklarına dağıtır." }) },
          { icon: Brain, c: "text-fuchsia-300", span: "md:col-span-2", title: t({ en: "<think> in one token", tr: "<think> tek token" }), body: t({ en: "Reasoning boundaries are guaranteed single tokens in every vocabulary.", tr: "Akıl yürütme sınırları her sözlükte tek token olarak garanti edilir." }) },
          { icon: Radio, c: "text-sky-300", span: "md:col-span-3", title: t({ en: "Streaming with checkpoints", tr: "Kontrol noktalı akış" }), body: t({ en: "Push bytes as they arrive, snapshot the stream to bytes, restore it anywhere. Output is bit-identical to one-shot encoding.", tr: "Baytları geldikçe it, akışın anlık görüntüsünü al, istediğin yerde geri yükle. Çıktı tek seferde kodlamayla bit bit aynıdır." }) },
          { icon: MemoryStick, c: "text-emerald-300", span: "md:col-span-3", title: t({ en: "KOKTEN2S training shards", tr: "KOKTEN2S eğitim parçaları" }), body: t({ en: "64-byte aligned columns with SHA-256 checksums, resumable encoding and replay verification. 53 bytes per token with channels.", tr: "SHA-256 sağlamalı, 64 bayta hizalı sütunlar; kaldığı yerden devam eden kodlama ve yeniden oynatma doğrulaması. Kanallarla token başına 53 bayt." }) },
        ].map((f, i) => (
          <Reveal key={i} className={f.span} delay={0.04 * i}>
            <Spotlight className="h-full p-7">
              <f.icon className={`h-6 w-6 ${f.c}`} />
              <h3 className="mt-5 text-lg font-semibold text-white">{f.title}</h3>
              <p className="mt-2 text-[15px] leading-7 text-zinc-400">{f.body}</p>
            </Spotlight>
          </Reveal>
        ))}
      </div>
    </section>
  );
}

function Channels() {
  const { t } = useLang();
  return (
    <section className="mx-auto max-w-6xl px-6 py-24">
      <div className="grid items-start gap-12 lg:grid-cols-[0.85fr_1.15fr]">
        <div className="lg:sticky lg:top-32">
          <SectionHead
            kicker={t({ en: "20 causal channels", tr: "20 nedensel kanal" })}
            title={t({ en: "Tokens that know", tr: "Ne olduğunu bilen" })}
            accent={t({ en: "what they are.", tr: "tokenlar." })}
            desc={t({
              en: "Every token carries 20 value + status bytes: domain, shape, UTF-8 state, and engine-specific grammar such as case, tense or bracket depth. A channel turns Known only once its unit has closed (available_at ≤ t), so nothing leaks from the future.",
              tr: "Her token 20 değer + durum baytı taşır: alan, biçim, UTF-8 durumu ve hâl, zaman ya da parantez derinliği gibi motora özgü dilbilgisi. Bir kanal ancak birimi kapandığında Biliniyor olur (available_at ≤ t); gelecekten hiçbir şey sızmaz.",
            })}
          />
          <Reveal delay={0.15}>
            <ul className="mt-8 space-y-3 text-sm text-zinc-400">
              {[
                t({ en: "Fixed-width 20 × uint8 rows, ready for FiLM conditioning", tr: "Sabit genişlikte 20 × uint8 satır, FiLM koşullaması için hazır" }),
                t({ en: "Identical prefixes give bit-identical rows", tr: "Aynı önekler bit bit aynı satırlar üretir" }),
                t({ en: "Zero-init FiLM example for PyTorch included", tr: "PyTorch için sıfırdan başlatılan FiLM örneği dahil" }),
              ].map((x, i) => (
                <li key={i} className="flex gap-3">
                  <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-violet-400" />
                  {x}
                </li>
              ))}
            </ul>
          </Reveal>
        </div>
        <Reveal delay={0.1}>
          <ChannelMatrix />
        </Reveal>
      </div>
    </section>
  );
}

function DevSection() {
  const { t } = useLang();
  const [sdk, setSdk] = useState<"python" | "rust">("python");
  const code = {
    python: `import quatron_tokenizer as qt

tok = qt.QuatronTokenizer(target=81920)

text = "Merhaba dünya! def add(a, b): return a + b"
ids = tok.encode(text)
assert tok.decode(ids) == text.encode("utf-8")   # lossless

vec = qt.numpy(tok.encode_vectors(text, bos=True, eos=True))
print(vec["value"].shape)                        # (T, 20)`,
    rust: `use quatron_core::{DomainHint, QuatronTokenizer};

fn main() -> quatron_core::Result<()> {
    let tok = QuatronTokenizer::from_builtin_target(81_920)?;

    let text = "Merhaba dünya! fn add(a: u32) -> u32 { a + 1 }";
    let ids = tok.encode_ids(text.as_bytes(), DomainHint::Auto);
    assert_eq!(tok.decode(&ids)?, text.as_bytes()); // lossless

    println!("{} tokens", ids.len());
    Ok(())
}`,
  };
  return (
    <section className="mx-auto max-w-6xl px-6 py-24">
      <div className="grid items-center gap-12 lg:grid-cols-2">
        <div>
          <SectionHead
            kicker={t({ en: "Developers first", tr: "Önce geliştirici" })}
            title={t({ en: "Install in seconds.", tr: "Saniyeler içinde kur." })}
            accent={t({ en: "Python or Rust.", tr: "Python ya da Rust." })}
            desc={t({
              en: "The same Rust engine powers both: a PyO3 wheel for Python 3.11+ on Linux, macOS and Windows, and native crates with a CLI for Rust.",
              tr: "İkisinin arkasında da aynı Rust motoru var: Linux, macOS ve Windows’ta Python 3.11+ için PyO3 wheel’i, Rust için CLI’lı yerel crate’ler.",
            })}
          />
          <Reveal delay={0.15} className="mt-8 flex flex-col items-start gap-3">
            <CopyPill cmd="pip install quatron-tokenizer" />
            <CopyPill cmd="cargo add quatron-core" />
          </Reveal>
          <Reveal delay={0.2} className="mt-8">
            <Link to={`/docs?sdk=${sdk}`} className="group inline-flex items-center gap-2 text-sm font-semibold text-white">
              {t({ en: "Read the full documentation", tr: "Tüm dokümantasyonu oku" })}
              <ArrowUpRight className="h-4 w-4 transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
            </Link>
          </Reveal>
        </div>
        <Reveal delay={0.1}>
          <div className="mb-3 flex gap-1 rounded-xl bg-white/[0.03] p-1 ring-1 ring-white/[0.06] sm:w-fit">
            {(["python", "rust"] as const).map((k) => (
              <button key={k} onClick={() => setSdk(k)} className={`relative flex-1 rounded-lg px-5 py-2 text-sm font-medium transition-colors ${sdk === k ? "text-white" : "text-zinc-500 hover:text-zinc-300"}`}>
                {sdk === k && <motion.span layoutId="dev-tab" className="absolute inset-0 -z-10 rounded-lg bg-white/[0.08] ring-1 ring-white/10" />}
                {k === "python" ? "Python" : "Rust"}
              </button>
            ))}
          </div>
          <CodeBlock code={code[sdk]} lang={sdk} file={sdk === "python" ? "quickstart.py" : "src/main.rs"} />
        </Reveal>
      </div>
    </section>
  );
}

function FinalCta() {
  const { t } = useLang();
  return (
    <section className="mx-auto max-w-6xl px-6 py-16">
      <Reveal>
        <div className="conic-border relative overflow-hidden rounded-[32px] bg-[#0b0b13] px-8 py-20 text-center sm:px-16">
          <div className="pointer-events-none absolute -top-40 left-1/2 h-80 w-[60rem] -translate-x-1/2 rounded-full bg-gradient-to-r from-violet-600/30 via-fuchsia-500/25 to-cyan-400/25 blur-3xl" />
          <Kicker>{t({ en: "Ready when you are", tr: "Sen hazırsan biz de hazırız" })}</Kicker>
          <h2 className="mx-auto mt-6 max-w-3xl text-4xl leading-[1.05] font-semibold tracking-[-0.04em] text-white sm:text-6xl">
            {t({ en: "Type a sentence.", tr: "Bir cümle yaz." })}{" "}
            <span className="font-serif font-normal text-gradient italic">{t({ en: "Watch it split.", tr: "Bölünüşünü izle." })}</span>
          </h2>
          <p className="mx-auto mt-5 max-w-xl text-lg text-zinc-400">
            {t({
              en: "The playground runs the real Rust engine, in your browser through WebAssembly or through the local Python server.",
              tr: "Playground gerçek Rust motorunu çalıştırır: tarayıcında WebAssembly ile ya da yerel Python sunucusu üzerinden.",
            })}
          </p>
          <div className="mt-10 flex flex-wrap justify-center gap-3">
            <Link to="/playground" onMouseEnter={prefetchEngine} className="inline-flex items-center gap-2 rounded-xl bg-white px-6 py-3.5 text-sm font-semibold text-zinc-950 transition hover:bg-zinc-200">
              <Play className="h-4 w-4 fill-current" />
              {t({ en: "Open the playground", tr: "Playground’u aç" })}
            </Link>
            <Link to="/benchmarks" className="glass inline-flex items-center gap-2 rounded-xl px-6 py-3.5 text-sm font-semibold text-white transition hover:bg-white/[0.08]">
              {t({ en: "See benchmarks", tr: "Benchmarkları gör" })}
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </Reveal>
    </section>
  );
}

export default function Home() {
  return (
    <>
      <Hero />
      <Marquee />
      <Stats />
      <Mission />
      <HowItWorks />
      <Bento />
      <Channels />
      <DevSection />
      <FinalCta />
    </>
  );
}
