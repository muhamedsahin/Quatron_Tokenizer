# 20 Causal Channels & FiLM Conditioning Guide

Every token `t` emitted by `encode_vectors` or `Stream::observe_token` produces a fixed-width row of **20 `uint8` values** and **20 `uint8` statuses** (`UNCH = 20`).

---

## 1. Status Codes (`0..4`)

All three underlying engines use the exact same 5 status values:

| Status Code | Name | Meaning | How to Use in a Neural Model (FiLM) |
|---:|---|---|---|
| `0` | `Known` | Channel value is resolved and valid at step `t` | Use **both** `value[c]` embedding **and** `status[c]` embedding |
| `1` | `Ambiguous` | Multiple valid linguistic parses exist | Use **only** `status[c]` embedding (ignore `value[c]`) |
| `2` | `Unknown` | Out-of-lexicon or unrecognized surface | Use **only** `status[c]` embedding (ignore `value[c]`) |
| `3` | `Inapplicable` | Channel does not apply to this token/domain | **Zero contribution** |
| `4` | `Pending` | Unit has not yet closed at byte `t` (wait until future token) | **Zero contribution** (never leak unresolved bytes!) |

Control tokens (`token_id < 16`, such as `PAD`, `BOS`, `EOS`, `CHAT_USER`, `CHAT_ASSISTANT`, `CHAT_SYSTEM`) should also contribute **zero** FiLM delta.

---

## 2. Channel Map (`0..19`)

### Core Channels (`0..5`, Shared Across All Domains)

| Channel | Name | Domain Applies To | Value Semantics |
|---:|---|---|---|
| `0` | `core.domain` | All | `0 = tr`, `1 = en`, `2 = code`, `3 = math` |
| `1` | `core.control` | All | `0 = content`, `1 = pad`, `2 = unk`, `3 = bos`, `4 = eos`, `5 = other_special`, `6 = think_open`, `7 = think_close` |
| `2` | `core.utf8` | Content | `0 = ascii`, `1 = utf8`, `2 = partial` *(multi-byte split)*, `3 = invalid` |
| `3` | `core.shape` | Content | `0 = other`, `1 = lower`, `2 = upper`, `3 = cap`, `4 = camel`, `5 = pascal`, `6 = snake`, `7 = screaming`, `8 = digit`, `9 = punct`, `10 = ws` |
| `4` | `core.sublang` | `code` / `math` | `Codex` language `u8` ID (`Inapplicable` for `tr` / `en`) |
| `5` | `core.piece_role` | Content | `0 = continuation`, `1 = unit_begin`, `2 = multi_unit` |

### Domain-Specific Projections (`6..19` = `dom.c0..c13`)

Because `dom.c0..c13` carry different meanings depending on `core.domain` (`0..3`), FiLM lookup tables should be indexed by **(domain, channel, value/status)**.

| Channel | Name | `tr` (`KoktenV2` UD) | `en` (`EnglishTokenizer`) | `code` / `math` (`CodexTokenizer`) |
|---:|---|---|---|---|
| `6` | `dom.c0` | `UPOS` | `LEXEME` | `region` (code/string/comment/math) |
| `7` | `dom.c1` | `CASE` | `POS` | `lex_kind` |
| `8` | `dom.c2` | `NUMBER` | `MORPH` | `lex_subkind` |
| `9` | `dom.c3` | `PERSON` | `NOMINAL` | `delim_depth` (bracket nesting) |
| `10` | `dom.c4` | `NUMBER_PSOR` | `PRONOMINAL` | `indent_depth` |
| `11` | `dom.c5` | `PERSON_PSOR` | `DEGREE` | `ident_shape` |
| `12` | `dom.c6` | `TENSE` | `VERBFORM` | `symbol_role` |
| `13` | `dom.c7` | `ASPECT` | `VP` | `event` |
| `14` | `dom.c8` | `MOOD` | `ORTH` | `closed_kind` |
| `15` | `dom.c9` | `EVIDENT` | `SHAPE` | `layout` |
| `16` | `dom.c10` | `POLARITY` | `Inapplicable` | `Inapplicable` |
| `17` | `dom.c11` | `VOICE` | `Inapplicable` | `Inapplicable` |
| `18` | `dom.c12` | `VERBFORM` | `Inapplicable` | `Inapplicable` |
| `19` | `dom.c13` | `DERIV` | `Inapplicable` | `Inapplicable` |

---

## 3. Strict Causality Guarantee (`available_at <= t`)

Morphological/lexical analysis can only mark structural tags as `Known` once a linguistic/lexical unit closes (for instance, `foo` followed by `+` vs `foo(` followed by `1, 2)`).
- Every closed unit records `unit_available_at <= t`, and the observer **never** mutates rows `0..t-1` retroactively.
- Identical token prefixes followed by arbitrary future continuations produce **bit-identical** channel rows across all shared prefix positions (`test_encode_vectors_and_causality`).

---

## 4. Using Channels in Zero-Init FiLM (Transformer Conditioning)

Recommended formulation for a compact Transformer (`d_model`, projection bottleneck `r = 32`):
1. Look up shared `(domain, channel, status)` and *(where `status == 0`)* `(domain, channel, value)` vectors of dimension `r`.
2. Mask out positions where `token_id < 16` or `status >= 3` (`Inapplicable`/`Pending`).
3. Sum valid channel vectors and divide by `sqrt(max(1, n_valid))` to obtain `z` of shape `(B, T, r)`.
4. Initialize per-block `W_film: r -> 2 * d_model` to **exact zeros** (while keeping the shared lookup tables small random `std=0.02`):
   - At step 0, `gamma = 0, beta = 0`, so `(1 + gamma) * RMSNorm(x) + beta` behaves identically to an unconditioned baseline.
   - See [examples/python_pytorch_film.py](../examples/python_pytorch_film.py) for a complete runnable reference module.
