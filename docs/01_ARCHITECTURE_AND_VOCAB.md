# Architecture, Unified Vocabulary & Routing

QuatronTokenizer merges three domain-specialized lossless engines behind one shared token ID space, one `O(1)` lookup table (`Vec<u32>`), and one `O(N)` causal router:

1. **`quatron-kokten` (`KoktenV2`):** Turkish morphological root/affix/clitic segmentation with 19 Universal Dependencies (UD) channels.
2. **`quatron-codex` (`CodexTokenizer`):** 22-language source code, shell, and LaTeX/Math lexer with single-digit arithmetic preservation (`123` → `1`, `2`, `3`) and 14 structural channels.
3. **`quatron-english` (`EnglishTokenizer`):** English root/affix-aware BPE (`en-seg-v1`) with irregular paradigm tables and 11 grammatical channels.

All three reduced engines share read-only tables behind a single `Arc<ReducedEngines>`, keeping loaded RSS around **~61.7 MB** (`~99.5 MB` peak during parallel encoding).

---

## 1. Unified Vocabulary Targets (`128`-Aligned)

| Target Size | Name | Notes |
|---:|---|---|
| **`65,536`** | `quatron-unified-65536` | Best for compact LLMs (`512 × 128`), lower embedding footprint (`59.65 MB` loaded RSS). |
| **`81,920`** *(default)* | `quatron-unified-81920` | Balanced coverage across TR + EN + Code/Math (`640 × 128`, `61.66 MB` loaded RSS). |
| **`97,920`** | `quatron-unified-97920` | Highest compression (`765 × 128`, `2.853` bytes/token on mixed corpus). |

Every target aligns strictly to multiples of **128** (`ALIGN = 128`) for GPU Tensor Cores and TPU MXUs. Unused tail slots (if any) are marked via `UnifiedVocab::reserved_mask()` so logits can be masked during generation.

---

## 2. Shared Control IDs (`[0, 16)`) & Byte Fallback (`[16, 272)`)

All three sub-engines share the exact same first `272` rows:

| ID Range | Physical Slot | Chat / Role Name | Purpose |
|---:|---|---|---|
| `0` | `<pad>` | `<pad>` | Padding |
| `1` | `<unk>` | `<unk>` | Unknown |
| `2` | `<s>` | `<s>` | `BOS` (Beginning of Sequence) |
| `3` | `</s>` | `</s>` | `EOS` (End of Sequence) |
| `4` | `<mask>` | `<mask>` | Masking |
| `5` | `<sep>` | `<sep>` | Separator |
| `6` | `<cls>` | `<cls>` | Classification |
| `7` | `<\|endoftext\|>` | `<\|endoftext\|>` | `EOT` (Document boundary) |
| `8` | `<extra_0>` | `<\|user\|>` | `CHAT_USER` role marker |
| `9` | `<extra_1>` | `<\|assistant\|>` | `CHAT_ASSISTANT` role marker |
| `10` | `<extra_2>` | `<\|system\|>` | `CHAT_SYSTEM` role marker |
| `11` | `<extra_3>` | `<fim_prefix>` | `FIM_PREFIX` (Fill-in-the-Middle) |
| `12` | `<extra_4>` | `<fim_middle>` | `FIM_MIDDLE` |
| `13` | `<extra_5>` | `<fim_suffix>` | `FIM_SUFFIX` |
| `14` | `<extra_6>` | `<fim_pad>` | `FIM_PAD` |
| `15` | `<extra_7>` | `<extra_7>` | Reserved extra control |
| `16..272` | `BYTE_BASE + byte` | Raw byte `0x00..0xFF` | **100% lossless byte fallback** |

> **Note:** Structural role IDs (`8..14`) should be injected programmatically by your chat formatter rather than parsed from raw user text, preventing prompt-injection role spoofing.

---

## 3. Guaranteed `<think>` & `</think>` Single-Token Boundaries

Right after `[0, 272)`, every unified vocabulary guarantees single-token rows for:
- `<think>` (`vocab.think_open_id()`)
- `</think>` (`vocab.think_close_id()`)

When decoding (`decode(ids)`), `decode([think_open_id]) == b"<think>"` and `decode([think_close_id]) == b"</think>"`, preserving 100% byte fidelity.

---

## 4. Causal Multi-Domain Router (`--domain auto`)

The `Router` operates in `O(1)` memory over streaming UTF-8 bytes without ever peeking at future bytes:
- **Code Fences:** Detects ```` ```lang ```` ... ```` ``` ```` blocks and routes inner spans to the corresponding `Codex` language (`python`, `rust`, `bash`, `powershell`, `c`, `cpp`, `js`, `ts`, `go`, `java`, `csharp`, `sql`, `dockerfile`, `json`, `yaml`, `toml`, `html`, `css`, `markdown`, `generic`).
- **LaTeX / Math:** Detects `$$...$$`, `$...$`, `\[...\]`, `\(...\)` and routes to `Route::Math` (keeping single-digit arithmetic tokens separated).
- **Natural Prose (`TR` vs `EN`):** Classifies prose spans word-by-word/window causally via Turkish diacritics (`ç, ğ, ı, İ, ö, ş, ü`), Turkish stop/morphology cues, and ASCII/English indicators.
- **Explicit Overrides:** Pass `domain="tr"`, `"en"`, `"math"`, `"python"`, `"rust"`, etc. to force a specific engine when the document domain is already known.
