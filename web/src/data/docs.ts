import type { Text } from "../i18n";
import type { CodeLang } from "../lib/highlight";

export type Block =
  | { kind: "p"; text: Text }
  | { kind: "h"; text: Text }
  | { kind: "code"; code: string; lang: CodeLang; file?: string }
  | { kind: "tabs"; tabs: { label: string; code: string; lang: CodeLang }[] }
  | { kind: "table"; head: (string | Text)[]; rows: (string | Text)[][] }
  | { kind: "note"; tone: "info" | "tip" | "warn"; text: Text }
  | { kind: "list"; items: Text[] };

export type Section = { id: string; title: Text; blocks: Block[] };

const p = (en: string, tr: string): Block => ({ kind: "p", text: { en, tr } });
const h = (en: string, tr: string): Block => ({ kind: "h", text: { en, tr } });
const code = (lang: CodeLang, c: string, file?: string): Block => ({ kind: "code", lang, code: c, file });
const note = (tone: "info" | "tip" | "warn", en: string, tr: string): Block => ({ kind: "note", tone, text: { en, tr } });
const T = (en: string, tr: string): Text => ({ en, tr });

const REPO = "https://github.com/muhamedsahin/Quatron_Tokenizer.git";

const VOCAB_TABLE: Block = {
  kind: "table",
  head: [T("Target", "Hedef"), T("Shape", "Şekil"), T("Best for", "En uygun"), "RSS"],
  rows: [
    ["65,536", "512 × 128", T("Compact models, smallest embedding table", "Kompakt modeller, en küçük gömme tablosu"), "59.65 MB"],
    ["81,920 ★", "640 × 128", T("Default: balanced TR + EN + code/math, fastest", "Varsayılan: dengeli TR + EN + kod/matematik, en hızlı"), "61.66 MB"],
    ["97,920", "765 × 128", T("Highest compression (2.853 bytes/token mixed)", "En yüksek sıkıştırma (karmada 2,853 bayt/token)"), "63.00 MB"],
  ],
};

const STATUS_TABLE: Block = {
  kind: "table",
  head: [T("Status", "Durum"), T("Name", "Ad"), T("Meaning", "Anlamı"), T("Use in a model", "Modelde kullanım")],
  rows: [
    ["0", "known", T("Resolved and valid at step t", "t adımında çözülmüş ve geçerli"), T("value + status", "değer + durum")],
    ["1", "ambiguous", T("Several valid parses", "Birden çok geçerli çözümleme"), T("status only", "yalnız durum")],
    ["2", "unknown", T("Out-of-lexicon surface", "Sözlük dışı yüzey"), T("status only", "yalnız durum")],
    ["3", "inapplicable", T("Channel does not apply here", "Kanal burada geçerli değil"), T("no contribution", "katkı yok")],
    ["4", "pending", T("Unit not closed yet at byte t", "Birim t baytında henüz kapanmadı"), T("no contribution (never leak)", "katkı yok (asla sızdırma)")],
  ],
};

const DOMAINS_LIST =
  "auto · tr · en · math · python · rust · bash · powershell · c · cpp · js · ts · go · java · csharp · sql · dockerfile · json · yaml · toml · html · css · markdown · generic";

export const PYTHON: Section[] = [
  {
    id: "install",
    title: T("Installation", "Kurulum"),
    blocks: [
      p(
        "QuatronTokenizer ships as a prebuilt wheel: the Rust engine plus PyO3 bindings (abi3), for Linux, macOS and Windows. You need **Python 3.11 or newer**; NumPy is installed automatically.",
        "QuatronTokenizer hazır derlenmiş bir wheel olarak gelir: Rust motoru ve PyO3 bağları (abi3), Linux, macOS ve Windows için. **Python 3.11 veya üstü** gerekir; NumPy otomatik kurulur.",
      ),
      {
        kind: "tabs",
        tabs: [
          { label: "pip", lang: "bash", code: "pip install quatron-tokenizer" },
          { label: "venv · Linux/macOS", lang: "bash", code: "python3 -m venv .venv\nsource .venv/bin/activate\npip install quatron-tokenizer" },
          { label: "venv · Windows", lang: "powershell", code: "py -m venv .venv\n.venv\\Scripts\\Activate.ps1\npip install quatron-tokenizer" },
          { label: "uv", lang: "bash", code: "uv pip install quatron-tokenizer" },
        ],
      },
      h("Check the install", "Kurulumu doğrula"),
      code("bash", 'python -c "import quatron_tokenizer as qt; print(qt.__version__, qt.TARGETS)"\n# 0.1.0 [65536, 81920, 97920]'),
      h("Build from source", "Kaynaktan derle"),
      p("You need a Rust toolchain (1.87+, via rustup) and maturin.", "Rust araç zinciri (1.87+, rustup ile) ve maturin gerekir."),
      code(
        "bash",
        `git clone ${REPO}\ncd Quatron_Tokenizer\npip install maturin numpy pytest\nmaturin build --release -o dist\npip install dist/quatron_tokenizer-*.whl\npytest -v crates/quatron-py/tests`,
      ),
    ],
  },
  {
    id: "quickstart",
    title: T("Quick start", "Hızlı başlangıç"),
    blocks: [
      p(
        "Create a tokenizer once and reuse it; loading takes about 0.4 s. `encode` accepts `str` or `bytes` and returns token IDs. `decode` returns the original **bytes**, exactly.",
        "Tokenizer’ı bir kez oluşturup yeniden kullan; yükleme yaklaşık 0,4 sn sürer. `encode`, `str` ya da `bytes` alır ve token ID’leri döndürür. `decode` özgün **baytları** birebir geri verir.",
      ),
      code(
        "python",
        `import quatron_tokenizer as qt

tok = qt.QuatronTokenizer(target=81920)   # 65536, 81920 (default) or 97920

text = "Merhaba dünya! Tokenizers should understand every language."
ids = tok.encode(text)
print(len(ids), ids[:8])

restored = tok.decode(ids)               # -> bytes
assert restored.decode("utf-8") == text  # 100% lossless`,
        "quickstart.py",
      ),
      note("tip", "Mixed input is routed automatically: Turkish, English, ```fenced``` code and $$LaTeX$$ can share one string.", "Karma girdi otomatik yönlendirilir: Türkçe, İngilizce, ```çitli``` kod ve $$LaTeX$$ aynı metinde olabilir."),
    ],
  },
  {
    id: "vocab",
    title: T("Vocabularies", "Sözlükler"),
    blocks: [
      p(
        "Three built-in unified vocabularies, all aligned to multiples of 128 for Tensor Cores and TPUs. They share IDs `0–15` (controls) and `16–271` (raw bytes), and every one has single-token `<think>` and `</think>`.",
        "Üç yerleşik birleşik sözlük var; hepsi Tensor Core ve TPU’lar için 128’in katlarına hizalı. `0–15` (kontrol) ve `16–271` (ham bayt) ID’lerini paylaşırlar; her birinde `<think>` ve `</think>` tek tokendır.",
      ),
      VOCAB_TABLE,
      code(
        "python",
        `import quatron_tokenizer as qt

tok = qt.QuatronTokenizer.from_target(65536)
print(tok.vocab_size, tok.vocab_hash[:12])
print(tok.think_open_id, tok.think_close_id)

# Save the vocabulary and load it later (pass a file path)
tok.vocab.save("vocab-65536.json")
tok2 = qt.QuatronTokenizer("vocab-65536.json")`,
      ),
    ],
  },
  {
    id: "routing",
    title: T("Routing & domains", "Yönlendirme ve alanlar"),
    blocks: [
      p(
        "With `domain=None` (auto) a causal router picks the engine for each span: fenced code goes to Codex in that language, `$…$` / `$$…$$` / `\\[…\\]` to math, and prose to KöktenV2 or EnglishTokenizer by Turkish cues. If you already know the domain, force it.",
        "`domain=None` (auto) ile nedensel yönlendirici her alan için motoru seçer: çitli kod o dilde Codex’e, `$…$` / `$$…$$` / `\\[…\\]` matematiğe, düz metin Türkçe ipuçlarına göre KöktenV2’ye ya da EnglishTokenizer’a gider. Alanı zaten biliyorsan zorla.",
      ),
      code(
        "python",
        `ids_auto = tok.encode("Merhaba! \`\`\`rust\\nfn main() {}\\n\`\`\`")
ids_tr   = tok.encode("Gözlükçülerimizden", domain="tr")
ids_py   = tok.encode("def add(a, b): return a + b", domain="python")
ids_math = tok.encode(r"\\frac{1}{2} + 123", domain="math")`,
      ),
      { kind: "note", tone: "info", text: T(`Accepted domain names: ${DOMAINS_LIST}`, `Kabul edilen alan adları: ${DOMAINS_LIST}`) },
    ],
  },
  {
    id: "numpy",
    title: T("Zero-copy NumPy", "Sıfır kopya NumPy"),
    blocks: [
      p(
        "Methods that return arrays give you a read-only `Buffer`. `numpy.asarray` wraps it without copying; `qt.numpy()` converts whole dicts and tuples of buffers at once.",
        "Dizi döndüren metotlar salt-okunur bir `Buffer` verir. `numpy.asarray` onu kopyalamadan sarar; `qt.numpy()` buffer içeren dict ve tuple’ları tek seferde çevirir.",
      ),
      code(
        "python",
        `import numpy as np

arr = np.asarray(tok.encode_np("Gözlükçülerimizden aldığımız kitapları okuduk."))
print(arr.dtype, arr.shape, arr.flags.writeable)   # uint32 (T,) False

vec = qt.numpy(tok.encode_vectors("Hello!"))       # every Buffer -> ndarray`,
      ),
    ],
  },
  {
    id: "batch",
    title: T("Batch encoding", "Toplu kodlama"),
    blocks: [
      p(
        "`encode_batch` releases the GIL and encodes documents in parallel on Rust threads (Rayon). It returns one flat ID array plus `B + 1` offsets.",
        "`encode_batch` GIL’i bırakır ve belgeleri Rust iş parçacıklarında (Rayon) paralel kodlar. Tek bir düz ID dizisi ve `B + 1` ofset döndürür.",
      ),
      code(
        "python",
        `docs = ["Merhaba Türkçe cümle.", "Hello English sentence.", "$$x^2 + y^2 = 25$$"]

flat, offsets = qt.numpy(tok.encode_batch(docs))
for i, doc in enumerate(docs):
    ids = flat[offsets[i]:offsets[i + 1]].tolist()
    assert tok.decode(ids).decode("utf-8") == doc

# Optional per-document domains
flat, offsets = qt.numpy(tok.encode_batch(docs, domains=["tr", "en", "math"]))`,
      ),
    ],
  },
  {
    id: "vectors",
    title: T("20 causal channels", "20 nedensel kanal"),
    blocks: [
      p(
        "`encode_vectors` returns IDs, byte offsets, the routed domain and a `(T, 20)` value + status matrix per token. Channels `0–5` are shared (domain, control, UTF-8, shape, sub-language, piece role); `6–19` carry engine-specific grammar.",
        "`encode_vectors`; ID’leri, bayt ofsetlerini, yönlendirilen alanı ve her token için `(T, 20)` değer + durum matrisini döndürür. `0–5` kanalları ortaktır (alan, kontrol, UTF-8, biçim, alt dil, parça rolü); `6–19` motora özgü dilbilgisini taşır.",
      ),
      code(
        "python",
        `vec = qt.numpy(tok.encode_vectors("Gözlükçülerimizden aldık.", bos=True, eos=True))

vec["ids"]          # (T,)    uint32
vec["start"], vec["end"]  # byte offsets
vec["domain_id"]    # (T,)    0=tr 1=en 2=code 3=math
vec["value"]        # (T, 20) uint8
vec["status"]       # (T, 20) uint8, see table below

usable = vec["status"] <= 2         # known / ambiguous / unknown
print(qt.CHANNELS[:6], usable.mean())`,
      ),
      STATUS_TABLE,
      note(
        "info",
        "Causality: a channel becomes known only after its unit closes (available_at ≤ t). Rows 0..t−1 are never rewritten, so identical prefixes give bit-identical rows. See examples/python_pytorch_film.py for a zero-init FiLM module.",
        "Nedensellik: bir kanal ancak birimi kapandıktan sonra known olur (available_at ≤ t). 0..t−1 satırları asla yeniden yazılmaz; aynı önekler bit bit aynı satırlar verir. Sıfırdan başlatılan FiLM modülü için examples/python_pytorch_film.py dosyasına bak.",
      ),
    ],
  },
  {
    id: "stream",
    title: T("Streaming", "Akış (streaming)"),
    blocks: [
      p(
        "Feed bytes as they arrive, even split in the middle of a UTF-8 character. A checkpoint is a compact byte string; restoring it continues exactly where you stopped, and the result equals one-shot `encode`.",
        "Baytları geldikçe ver; bir UTF-8 karakterinin ortasından bölünse bile olur. Kontrol noktası kompakt bir bayt dizisidir; geri yüklediğinde tam kaldığın yerden devam eder ve sonuç tek seferlik `encode` ile aynıdır.",
      ),
      code(
        "python",
        `st = qt.Stream(tok, domain="auto")
ids = st.push_bytes(b"Merhaba ")
ids += st.push_bytes("dünya! ".encode()[:2])     # split inside 'ü' is fine

ckpt = st.checkpoint()                            # -> bytes (SHA-256 checked)
st2 = qt.Stream.restore(tok, ckpt)
ids += st2.push_bytes("dünya! ".encode()[2:])
ids += st2.finish_document()

assert ids == tok.encode("Merhaba dünya! ")`,
      ),
    ],
  },
  {
    id: "chat",
    title: T("Special tokens & chat", "Özel tokenlar ve sohbet"),
    blocks: [
      p(
        "Control IDs `0–15` are module constants. Insert role markers programmatically instead of parsing them from user text; that keeps users from spoofing roles.",
        "`0–15` kontrol ID’leri modül sabitleridir. Rol işaretlerini kullanıcı metninden ayrıştırmak yerine programla ekle; böylece kullanıcılar rol taklidi yapamaz.",
      ),
      code(
        "python",
        `chat = (
    [qt.BOS, qt.CHAT_SYSTEM] + tok.encode("Kısa Türkçe yanıt ver.")
    + [qt.CHAT_USER]         + tok.encode("2 + 3 kaç eder?")
    + [qt.CHAT_ASSISTANT]    + tok.encode("<think>2 + 3 = 5.</think>\\n5 eder.")
    + [qt.EOS]
)
assert tok.think_open_id in chat   # <think> is one token`,
      ),
      {
        kind: "table",
        head: ["ID", T("Constant", "Sabit"), T("Purpose", "Amaç")],
        rows: [
          ["0–3", "PAD · UNK · BOS · EOS", T("padding, unknown, sequence start/end", "dolgu, bilinmeyen, dizi başı/sonu")],
          ["4–7", "MASK · SEP · CLS · EOT", T("masking, separator, classification, end of text", "maskeleme, ayırıcı, sınıflandırma, metin sonu")],
          ["8–10", "CHAT_USER · CHAT_ASSISTANT · CHAT_SYSTEM", T("chat roles", "sohbet rolleri")],
          ["11–14", "FIM_PREFIX · FIM_MIDDLE · FIM_SUFFIX · FIM_PAD", T("fill-in-the-middle", "ortayı doldurma")],
          ["16–271", "byte fallback", T("every raw byte 0x00–0xFF", "her ham bayt 0x00–0xFF")],
        ],
      },
    ],
  },
  {
    id: "shards",
    title: T("Training shards", "Eğitim parçaları"),
    blocks: [
      p(
        "Encode a JSONL corpus (`{\"text\": \"…\", \"domain\": \"auto\"}` per line) into verified, 64-byte aligned KOKTEN2S shards, then sample fixed-length windows for training.",
        "Bir JSONL derlemini (satır başına `{\"text\": \"…\", \"domain\": \"auto\"}`) doğrulanmış, 64 bayta hizalı KOKTEN2S parçalarına kodla; ardından eğitim için sabit uzunlukta pencereler örnekle.",
      ),
      code(
        "python",
        `import json

manifest = json.loads(qt.encode_corpus(
    tok, "corpus.jsonl", "shards/",
    docs_per_shard=4096, vectors=True, bos=True, eos=True, resume=True,
))
report = json.loads(qt.verify_corpus(tok, "shards/", replay=True))

sampler = qt.ShardSampler("shards/")
batch = qt.numpy(sampler.sample(batch=8, seq_len=2049, seed=42, step=0))
print(batch["ids"].shape, batch["value"].shape)`,
      ),
      note(
        "tip",
        "ShardSampler loads shards into RAM. For 10B+ tokens, open the .k2s columns with numpy.memmap using the offsets in each shard header.",
        "ShardSampler parçaları RAM’e yükler. 10 milyar+ token için .k2s sütunlarını her parça başlığındaki ofsetlerle numpy.memmap kullanarak aç.",
      ),
    ],
  },
  {
    id: "api",
    title: T("API reference", "API başvurusu"),
    blocks: [
      {
        kind: "table",
        head: [T("Call", "Çağrı"), T("Returns", "Döndürür")],
        rows: [
          ["QuatronTokenizer(vocab_path=None, target=None)", T("tokenizer (default target 81920)", "tokenizer (varsayılan hedef 81920)")],
          ["tok.encode(data, domain=None)", "list[int]"],
          ["tok.encode_np(data, domain=None)", "Buffer uint32"],
          ["tok.encode_batch(docs, domain=None, domains=None)", "(Buffer ids, Buffer offsets)"],
          ["tok.encode_vectors(data, domain=None, bos=False, eos=False)", "dict[str, Buffer]"],
          ["tok.decode(ids)", "bytes"],
          ["tok.vocab · vocab_size · vocab_hash · plan_hash", T("properties", "özellikler")],
          ["Stream(tok, domain=None, bos=False, eos=False)", "push_bytes · finish_document · reset_document · checkpoint · restore · observe_token"],
          ["UnifiedVocab.build_builtin(target) / .load(path)", "save · decode · token_bytes · id_to_token · reserved_mask"],
          ["encode_corpus(tok, input, out_dir, …) / verify_corpus(tok, dir, replay)", T("manifest JSON string", "manifest JSON dizesi")],
          ["ShardSampler(dir).sample(batch, seq_len, seed, step)", "dict[str, Buffer]"],
        ],
      },
      p("The complete reference with every signature lives in the repository.", "Tüm imzaları içeren eksiksiz başvuru depoda bulunur."),
    ],
  },
];

export const RUST: Section[] = [
  {
    id: "install",
    title: T("Installation", "Kurulum"),
    blocks: [
      p(
        "Add the core crate to a Cargo project. It needs **Rust 1.87 or newer** and has no system dependencies; the three engines and their vocabularies are compiled in.",
        "Çekirdek crate’i bir Cargo projesine ekle. **Rust 1.87 veya üstü** gerekir, sistem bağımlılığı yoktur; üç motor ve sözlükleri derlemeye gömülüdür.",
      ),
      {
        kind: "tabs",
        tabs: [
          { label: "cargo add", lang: "bash", code: "cargo add quatron-core" },
          { label: "Cargo.toml", lang: "toml", code: '[dependencies]\nquatron-core = "0.1"' },
          { label: "CLI", lang: "bash", code: "cargo install quatron-cli\nquatron --help" },
        ],
      },
      note("tip", "Build with --release. The workspace profile uses LTO=fat and one codegen unit; debug builds are many times slower.", "--release ile derle. Çalışma alanı profili LTO=fat ve tek codegen birimi kullanır; debug derlemeleri kat kat yavaştır."),
      h("Build from source", "Kaynaktan derle"),
      code("bash", `git clone ${REPO}\ncd Quatron_Tokenizer\ncargo test --release --workspace --exclude quatron-py\ncargo build --release -p quatron-cli\ncargo run --release -p quatron-core --example quickstart`),
    ],
  },
  {
    id: "quickstart",
    title: T("Quick start", "Hızlı başlangıç"),
    blocks: [
      p(
        "The tokenizer works on bytes. `DomainHint::Auto` routes mixed input; `decode` returns the exact original bytes.",
        "Tokenizer baytlarla çalışır. `DomainHint::Auto` karma girdiyi yönlendirir; `decode` özgün baytları birebir döndürür.",
      ),
      code(
        "rust",
        `use quatron_core::{DomainHint, QuatronTokenizer};

fn main() -> quatron_core::Result<()> {
    let tok = QuatronTokenizer::from_builtin_target(81_920)?;
    println!("{} ({} tokens)", tok.vocab().name, tok.vocab_size());

    let text = "Merhaba dünya! Tokenizers should understand every language.";
    let ids = tok.encode_ids(text.as_bytes(), DomainHint::Auto);
    assert_eq!(tok.decode(&ids)?, text.as_bytes()); // lossless

    println!("{} bytes -> {} tokens", text.len(), ids.len());
    Ok(())
}`,
        "src/main.rs",
      ),
    ],
  },
  {
    id: "vocab",
    title: T("Vocabularies", "Sözlükler"),
    blocks: [
      p("Pick a built-in target or load a unified vocabulary JSON written by the CLI.", "Yerleşik bir hedef seç ya da CLI’ın yazdığı birleşik sözlük JSON’unu yükle."),
      VOCAB_TABLE,
      code(
        "rust",
        `use quatron_core::{QuatronTokenizer, TARGETS};
use std::path::Path;

println!("{TARGETS:?}");                       // [65536, 81920, 97920]
let small = QuatronTokenizer::from_builtin_target(65_536)?;
let from_file = QuatronTokenizer::from_unified_file(Path::new("vocab-65536.json"))?;
println!("{}", small.vocab().hash);`,
      ),
    ],
  },
  {
    id: "routing",
    title: T("Routing & domains", "Yönlendirme ve alanlar"),
    blocks: [
      p("Use `DomainHint::Auto` for mixed text or parse a domain name to force one engine.", "Karma metin için `DomainHint::Auto` kullan ya da tek motoru zorlamak için bir alan adını ayrıştır."),
      code(
        "rust",
        `use quatron_core::DomainHint;

let tr = DomainHint::parse("tr").unwrap();
let py = DomainHint::parse("python").unwrap_or(DomainHint::Auto);

let a = tok.encode_ids("Gözlükçülerimizden".as_bytes(), tr);
let b = tok.encode_ids(b"def add(a, b): return a + b", py);`,
      ),
      { kind: "note", tone: "info", text: T(`Domain names: ${DOMAINS_LIST}`, `Alan adları: ${DOMAINS_LIST}`) },
    ],
  },
  {
    id: "hotloops",
    title: T("Allocation-free loops", "Tahsissiz döngüler"),
    blocks: [
      p(
        "In hot paths, reuse buffers with the `_into` variants. Both append to the vector you pass, so clear it between documents.",
        "Sıcak yollarda `_into` sürümleriyle tamponları yeniden kullan. İkisi de verdiğin vektörün sonuna ekler; belgeler arasında temizle.",
      ),
      code(
        "rust",
        `let mut ids: Vec<u32> = Vec::with_capacity(4096);
let mut bytes: Vec<u8> = Vec::with_capacity(16 * 1024);

for doc in documents {
    ids.clear();
    tok.encode_ids_into(doc.as_bytes(), DomainHint::Auto, &mut ids);

    bytes.clear();
    tok.decode_into(&ids, &mut bytes)?;
    debug_assert_eq!(bytes, doc.as_bytes());
}`,
      ),
    ],
  },
  {
    id: "batch",
    title: T("Batch encoding", "Toplu kodlama"),
    blocks: [
      p("`encode_batch_flat` encodes documents in parallel with Rayon and returns flat IDs plus offsets.", "`encode_batch_flat` belgeleri Rayon ile paralel kodlar; düz ID’leri ve ofsetleri döndürür."),
      code(
        "rust",
        `use quatron_core::{Doc, DomainHint};

let docs = [
    Doc::new("Merhaba Türkiye!".as_bytes()),
    Doc::new(b"Fast multilingual tokenization."),
    Doc::with_hint(b"def f(x): return x * 2", DomainHint::parse("python").unwrap()),
];
let (flat, offsets) = tok.encode_batch_flat(&docs);
for w in offsets.windows(2) {
    let ids = &flat[w[0] as usize..w[1] as usize];
    println!("{} tokens", ids.len());
}`,
      ),
    ],
  },
  {
    id: "vectors",
    title: T("20 causal channels", "20 nedensel kanal"),
    blocks: [
      p(
        "`encode_vectors` returns `Vectors`: `ids`, `start`/`end` byte offsets, `routes`, row-major `value` and `status` (`T × UNCH`, UNCH = 20) and the closed `units`.",
        "`encode_vectors`, `Vectors` döndürür: `ids`, `start`/`end` bayt ofsetleri, `routes`, satır öncelikli `value` ve `status` (`T × UNCH`, UNCH = 20) ve kapanan `units`.",
      ),
      code(
        "rust",
        `use quatron_core::{DomainHint, VectorOptions, CHANNELS, UNCH};

let v = tok.encode_vectors(
    "Gözlükçülerimizden aldık.".as_bytes(),
    DomainHint::Auto,
    VectorOptions { bos: true, eos: true },
);
for t in 0..v.len() {
    let value = &v.value[t * UNCH..(t + 1) * UNCH];
    let status = &v.status[t * UNCH..(t + 1) * UNCH];
    println!("{:>6} {} = {} ({})", v.ids[t], CHANNELS[0].name, value[0], status[0]);
}`,
      ),
      STATUS_TABLE,
    ],
  },
  {
    id: "stream",
    title: T("Streaming", "Akış (streaming)"),
    blocks: [
      p(
        "`Stream` accepts arbitrary byte chunks and can be checkpointed to bytes and restored later. The output matches one-shot encoding bit for bit.",
        "`Stream` istediğin boyutta bayt parçaları alır; bayt dizisi olarak kontrol noktası alınabilir ve sonra geri yüklenebilir. Çıktı tek seferlik kodlamayla bit bit aynıdır.",
      ),
      code(
        "rust",
        `use quatron_core::{DomainHint, Stream, StreamOptions};

let raw = "Merhaba dünya! Streaming works.".as_bytes();
let (a, b) = raw.split_at(raw.len() / 2);

let mut out = Vec::new();
let mut st = Stream::new(&tok, DomainHint::Auto, StreamOptions::default());
st.push_bytes(a, &mut out)?;
let ckpt: Vec<u8> = st.checkpoint();

let mut st2 = Stream::restore(&tok, &ckpt)?;
st2.push_bytes(b, &mut out)?;
st2.finish_document(&mut out)?;
assert_eq!(out, tok.encode_ids(raw, DomainHint::Auto));`,
      ),
    ],
  },
  {
    id: "shards",
    title: T("Training shards", "Eğitim parçaları"),
    blocks: [
      p("Create shards with the CLI (below), then sample batches from Rust.", "Parçaları CLI ile (aşağıda) oluştur, sonra Rust’tan toplu örnekler al."),
      code(
        "rust",
        `use quatron_core::ShardSampler;
use std::path::Path;

let sampler = ShardSampler::open(Path::new("shards/"))?;
let batch = sampler.sample(8, 2049, /*seed*/ 42, /*step*/ 0)?;
assert_eq!(batch.ids.len(), batch.batch * batch.seq_len);`,
      ),
    ],
  },
  {
    id: "cli",
    title: T("Command line", "Komut satırı"),
    blocks: [
      p("`quatron` covers vocabularies, encoding, inspection, corpus sharding and benchmarking.", "`quatron`; sözlük, kodlama, inceleme, derlem parçalama ve benchmark işlerini kapsar."),
      code(
        "bash",
        `cargo install quatron-cli

quatron build-unified --target 81920 --out vocab-81920.json
quatron encode  --vocab vocab-81920.json --ids-only sample.txt
quatron decode  --vocab vocab-81920.json 272 1040 321
quatron vectors --vocab vocab-81920.json --bos --eos sample.txt

quatron encode-corpus --vocab vocab-81920.json --input docs.jsonl \\
    --out shards/ --domain auto --docs-per-shard 512 --bos --resume
quatron verify shards/ --vocab vocab-81920.json --replay
quatron bench --target 81920 --domain auto --repeat 5`,
      ),
      {
        kind: "table",
        head: [T("Command", "Komut"), T("What it does", "Ne yapar")],
        rows: [
          ["build-unified", T("Write a 128-aligned unified vocabulary JSON", "128’e hizalı birleşik sözlük JSON’u yazar")],
          ["encode / decode", T("Text ↔ token IDs (file or stdin)", "Metin ↔ token ID (dosya ya da stdin)")],
          ["vectors", T("JSON with IDs, offsets, routes, units and 20-channel rows", "ID, ofset, rota, birim ve 20 kanal satırlı JSON")],
          ["stream", T("Chunked encoding with optional checkpoint/restore", "İsteğe bağlı kontrol noktalı parçalı kodlama")],
          ["encode-corpus", T("Parallel JSONL → KOKTEN2S shards + manifest", "Paralel JSONL → KOKTEN2S parçaları + manifest")],
          ["verify", T("Check headers, alignment, SHA-256 and (--replay) parity", "Başlık, hizalama, SHA-256 ve (--replay) eşliğini denetler")],
          ["bench", T("Startup, MB/s, decode, vectors, bytes/token, RSS", "Başlatma, MB/sn, decode, vektör, bayt/token, RSS")],
        ],
      },
    ],
  },
  {
    id: "api",
    title: T("API reference", "API başvurusu"),
    blocks: [
      {
        kind: "table",
        head: [T("Item", "Öğe"), T("Signature", "İmza")],
        rows: [
          ["QuatronTokenizer::from_builtin_target", "(u32) -> Result<Self>"],
          ["QuatronTokenizer::from_unified_file", "(&Path) -> Result<Self>"],
          ["encode_ids / encode_ids_into", "(&[u8], DomainHint) -> Vec<u32> / (&[u8], DomainHint, &mut Vec<u32>)"],
          ["encode_offsets", "(&[u8], DomainHint) -> Offsets"],
          ["encode_batch_flat", "(&[Doc]) -> (Vec<u32>, Vec<u64>)"],
          ["encode_vectors", "(&[u8], DomainHint, VectorOptions) -> Vectors"],
          ["decode / decode_into", "(&[u32]) -> Result<Vec<u8>> / (&[u32], &mut Vec<u8>) -> Result<()>"],
          ["Stream::new / restore", "(&tok, DomainHint, StreamOptions) / (&tok, &[u8]) -> Result<Stream>"],
          ["ShardSampler::open / sample", "(&Path) -> Result<Self> / (batch, seq_len, seed, step) -> Result<SampleBatch>"],
          ["constants", "TARGETS · ALIGN · UNCH · CHANNELS · BOS · EOS · VERSION"],
        ],
      },
      p("Generated reference documentation is published on docs.rs.", "Otomatik üretilen başvuru belgeleri docs.rs’te yayımlanır."),
    ],
  },
];
