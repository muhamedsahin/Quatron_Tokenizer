//! Söz varlığı: kaynak tablonun okunması ve kök yüzey değişkelerinin üretimi.
//!
//! Kaynak: google-research/turkish-morphology (Apache-2.0), `data/lexicon`.
//! `morphophonemics` alanındaki işaretler çözülür:
//!
//! * `~` p/t (ve açıkça işaretli k/ç) ünlüden önce yumuşar (`kitap~` → kitab-ı)
//! * ad sonundaki `k`/`ç` varsayılan olarak ğ/g/c olur, `K`/`Ç` korunur
//! * `?` önündeki ünlü düşer (`buru?n` → burn-um)
//! * `"` son ünsüz ikizleşir (`hak"` → hakk-ı)
//! * `{ } % [` yazılı a/u/o/â ince uyum tetikler (`sa{t` → saat-i)
//! * `^` su sınıfı (`su^` → su-yu, su-yun)
//! * `*…*` yabancı sözcüğün okunan son hecesi (`ABD*e*` → ABD'de)
//! * `E` de-/ye- gövdelerinde daralma (`dE` → di-yecek)
//!
//! Her kayıttan bir ya da birkaç **kök değişkesi** çıkar: yazılı yüzey, giriş
//! durumu, ses anahtarı ve sonraki eke yönelik kısıt (ör. `kitab` yalnız ünlüyle
//! başlayan ekten önce, `kitap` diğer durumlarda).

use crate::alphabet::{self as ab, fold};
use crate::grammar::*;
use crate::morph::{G_DAT, G_PROG, G_VOICE, NX_ANY, NX_NOT_V, NX_V, NX_Y};
use crate::phon::{self, Harmony, K_PN};
use smallvec::SmallVec;

/// Gömülü söz varlığı (Apache-2.0, kaynak: google-research/turkish-morphology).
pub const LEXICON_TSV: &str = include_str!("../data/lexicon/sozvarligi.txt");

/// Sözcük türü.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
#[repr(u8)]
pub enum Pos {
    Noun,
    Proper,
    Abbrev,
    Adj,
    Adv,
    Verb,
    Num,
    Pron,
    Det,
    Postp,
    Conj,
    Particle,
    Question,
    NegPred,
    Exist,
    Interj,
    Onom,
    Copula,
}

impl Pos {
    pub const COUNT: usize = 18;
    pub const ALL: [Pos; 18] = [
        Pos::Noun, Pos::Proper, Pos::Abbrev, Pos::Adj, Pos::Adv, Pos::Verb, Pos::Num, Pos::Pron, Pos::Det,
        Pos::Postp, Pos::Conj, Pos::Particle, Pos::Question, Pos::NegPred, Pos::Exist, Pos::Interj, Pos::Onom,
        Pos::Copula,
    ];
    #[inline]
    pub fn code(self) -> u8 {
        self as u8
    }
    pub fn tr(self) -> &'static str {
        match self {
            Pos::Noun => "ad",
            Pos::Proper => "özel_ad",
            Pos::Abbrev => "kısaltma",
            Pos::Adj => "sıfat",
            Pos::Adv => "belirteç",
            Pos::Verb => "fiil",
            Pos::Num => "sayı",
            Pos::Pron => "adıl",
            Pos::Det => "belirleyici",
            Pos::Postp => "edat",
            Pos::Conj => "bağlaç",
            Pos::Particle => "parçacık",
            Pos::Question => "soru_parçacığı",
            Pos::NegPred => "olumsuz_yüklem",
            Pos::Exist => "varlık",
            Pos::Interj => "ünlem",
            Pos::Onom => "yansıma",
            Pos::Copula => "ek_fiil",
        }
    }
    pub fn upos(self) -> &'static str {
        match self {
            Pos::Noun | Pos::Abbrev => "NOUN",
            Pos::Proper => "PROPN",
            Pos::Adj | Pos::Exist => "ADJ",
            Pos::Adv => "ADV",
            Pos::Verb => "VERB",
            Pos::Num => "NUM",
            Pos::Pron => "PRON",
            Pos::Det => "DET",
            Pos::Postp => "ADP",
            Pos::Conj => "CCONJ",
            Pos::Particle | Pos::Question => "PART",
            Pos::NegPred | Pos::Copula => "AUX",
            Pos::Interj | Pos::Onom => "INTJ",
        }
    }
}

/// Sözlük kaydı (görüntüleme ve iz sürme için).
#[derive(Clone, Debug)]
pub struct Entry {
    /// Kaynaktaki yazım (`root` alanı).
    pub lemma: String,
    pub tag: String,
    pub pos: Pos,
    /// Kaynak dosya indeksi (`Lexicon::files`) ve satır numarası. Yerleşik kayıtlarda u16::MAX.
    pub file: u16,
    pub line: u32,
}

pub const VF_PROPER: u8 = 1;
pub const VF_ABBR: u8 = 2;
pub const VF_NONSTD: u8 = 4;
pub const VF_COMPOUND: u8 = 8;
pub const VF_ALT: u8 = 16;
/// Sık kök önselinden ödül almış değişke (türetim doğrulaması yalnız bunlarda).
pub const VF_COMMON: u8 = 32;

/// Günümüzde opak girdi: türetim doğrulamasına kaynaklık etmez.
pub const VF_OPAQUE: u8 = 64;

/// Gömülü sık kök listesi.
pub const COMMON_ROOTS: &str = include_str!("../data/sik_kokler.txt");
/// Gömülü opak sözcük listesi.
pub const OPAQUE_WORDS: &str = include_str!("../data/opak.txt");

pub const POSC_NOMINAL: u8 = 0;
pub const POSC_VERBAL: u8 = 1;
pub const POSC_CLOSED: u8 = 2;

/// Kök değişkesi.
#[derive(Clone, Debug)]
pub struct Variant {
    pub entry: u32,
    pub codes: SmallVec<[u8; 24]>,
    pub state: u8,
    pub key: u8,
    pub vclass: u8,
    pub mask: u8,
    pub req: u8,
    pub forbid: u8,
    pub cost: i16,
    pub flags: u8,
    pub posc: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Lexicon {
    pub entries: Vec<Entry>,
    pub variants: Vec<Variant>,
    pub files: Vec<String>,
    /// Ayrıştırılamayıp atlanan satır sayısı (alfabe dışı vb.).
    pub skipped: usize,
    /// İşaret çözümü kökle uyuşmayan kayıt sayısı.
    pub mismatched: usize,
}

const TEMPORAL: &[&str] = &[
    "gün", "gece", "sabah", "akşam", "öğle", "yıl", "ay", "hafta", "sene", "saat", "dakika", "yaz",
    "kış", "bahar", "güz", "sonbahar", "ilkbahar", "şimdi", "önce", "sonra", "dün", "bugün", "yarın",
    "ertesi", "evvel", "öbür", "asır", "yüzyıl", "an", "süre", "geçen", "ilk", "son",
];

/// Ayrıştırılmış ses işareti bilgisi.
struct Morpho {
    letters: SmallVec<[u8; 24]>,
    front: SmallVec<[bool; 24]>,
    drop_idx: Option<usize>,
    voicing: bool,
    gemination: bool,
    su: bool,
    nosoft: bool,
    narrow_e: bool,
    reading: Option<SmallVec<[u8; 8]>>,
}

fn parse_morpho(m: &str) -> Option<Morpho> {
    let mut r = Morpho {
        letters: SmallVec::new(),
        front: SmallVec::new(),
        drop_idx: None,
        voicing: false,
        gemination: false,
        su: false,
        nosoft: false,
        narrow_e: false,
        reading: None,
    };
    let (main, reading) = match m.find('*') {
        Some(i) => {
            let rest = &m[i + 1..];
            let j = rest.find('*').unwrap_or(rest.len());
            (&m[..i], Some(&rest[..j]))
        }
        None => (m, None),
    };
    if let Some(rd) = reading {
        r.reading = Some(fold(rd)?.codes.into_iter().collect());
    }
    let chars: Vec<char> = main.chars().collect();
    let n = chars.len();
    for (i, &c) in chars.iter().enumerate() {
        let last = i + 1 == n || chars[i + 1..].iter().all(|&x| matches!(x, '~' | '"' | '^'));
        match c {
            '~' => r.voicing = true,
            '"' | '\u{201D}' => r.gemination = true,
            '^' => r.su = true,
            '?' => {
                if !r.letters.is_empty() {
                    r.drop_idx = Some(r.letters.len() - 1);
                }
            }
            '{' => {
                r.letters.push(ab::A);
                r.front.push(true);
            }
            '}' => {
                r.letters.push(ab::U);
                r.front.push(true);
            }
            '%' => {
                r.letters.push(ab::O);
                r.front.push(true);
            }
            '[' => {
                r.letters.push(ab::AH);
                r.front.push(true);
            }
            'K' if last => {
                r.letters.push(ab::K);
                r.front.push(false);
                r.nosoft = true;
            }
            'Ç' if last => {
                r.letters.push(ab::CC);
                r.front.push(false);
                r.nosoft = true;
            }
            'E' if last => {
                r.letters.push(ab::E);
                r.front.push(false);
                r.narrow_e = true;
            }
            _ => {
                let code = ab::code_of(c);
                if code == ab::NONE {
                    return None;
                }
                r.letters.push(code);
                r.front.push(false);
            }
        }
    }
    Some(r)
}

/// Uyum sınıfı (ince uyum işaretleri dahil).
fn harmony_of(letters: &[u8], front: &[bool]) -> Harmony {
    for i in (0..letters.len()).rev() {
        let c = letters[i];
        if ab::is_vowel(c) {
            let mut h = Harmony::of_vowel(c);
            if front[i] {
                h.back = false;
            }
            return h;
        }
    }
    Harmony::FRONT
}

/// k → ğ (n'den sonra g), p → b, t → d, ç → c.
fn soften(codes: &mut SmallVec<[u8; 24]>) -> bool {
    let n = codes.len();
    if n == 0 {
        return false;
    }
    let last = codes[n - 1];
    let prev = if n >= 2 { codes[n - 2] } else { 0 };
    let new = match last {
        ab::P => ab::B,
        ab::T => ab::D,
        ab::CC => ab::C,
        ab::K => {
            if prev == ab::N {
                ab::G
            } else {
                ab::GG
            }
        }
        _ => return false,
    };
    codes[n - 1] = new;
    true
}

/// Fiil gövdesinde şimdiki zaman daralması: son a/e → yüksek ünlü.
fn narrow_stem(codes: &[u8]) -> Option<SmallVec<[u8; 24]>> {
    let n = codes.len();
    let last = *codes.last()?;
    if last != ab::A && last != ab::E {
        return None;
    }
    // önceki ünlünün uyumu (tek heceli de/ye için kendisi)
    let h = codes[..n - 1]
        .iter()
        .rev()
        .find(|&&c| ab::is_vowel(c))
        .map(|&c| Harmony::of_vowel(c))
        .unwrap_or_else(|| Harmony::of_vowel(last));
    let mut v: SmallVec<[u8; 24]> = codes.iter().copied().collect();
    v[n - 1] = h.i();
    Some(v)
}

fn verb_class(tag: &str) -> u8 {
    // VB-[edilgen]-[geniş zaman]-[ettirgen]
    let parts: Vec<&str> = tag.split('-').collect();
    let pass = match parts.get(1).copied() {
        Some("HL") => phon::PASS_IL,
        Some("HN") => phon::PASS_IN,
        Some("ON") => phon::PASS_N,
        _ => phon::PASS_AUTO,
    };
    let aor = match parts.get(2).copied() {
        Some("HR") => phon::AOR_IR,
        Some("AR") => phon::AOR_AR,
        Some("OR") => phon::AOR_R,
        _ => phon::AOR_AUTO,
    };
    let caus = match parts.get(3).copied() {
        Some("DHR") => phon::CAUS_DIR,
        Some("T") => phon::CAUS_T,
        Some("HR") => phon::CAUS_IR,
        Some("AR") => phon::CAUS_AR,
        Some("HT") => phon::CAUS_IT,
        Some("NO") => phon::CAUS_NONE,
        _ => phon::CAUS_AUTO,
    };
    phon::vclass(aor, caus, pass)
}

/// Kayıt tipi → (Pos, giriş durumu, önsel maliyet, bayrak). None = atla.
fn classify(tag: &str, lemma_lc: &str) -> Option<(Pos, u8, i16, u8)> {
    let temporal = TEMPORAL.contains(&lemma_lc);
    let r = match tag {
        "NN" | "NN-TEMP" => (Pos::Noun, if temporal || tag == "NN-TEMP" { S_TEMP } else { S_NOUN }, 0, 0),
        "NN-ABBR" | "NN-ABBR-APOS" => (Pos::Abbrev, S_NOUN, 0, VF_ABBR),
        "NNP-ABBR" => (Pos::Abbrev, S_PROPER, 0, VF_ABBR | VF_PROPER),
        "NNP" => (Pos::Proper, S_PROPER, 0, VF_PROPER),
        "JJ" | "JJN" => (Pos::Adj, if temporal { S_TEMP } else { S_ADJ }, 5, 0),
        "RB" | "WRB" => (Pos::Adv, if temporal { S_TEMP } else { S_ADV }, 20, 0),
        "RB-TEMP" => (Pos::Adv, S_TEMP, 5, 0),
        "CD" => (Pos::Num, S_NUM, 0, 0),
        "CD-ORD" | "CD-DIST" => (Pos::Num, S_ADJ, 0, 0),
        "DT" => (Pos::Det, S_ADJ, 30, 0),
        "PDT" => (Pos::Det, S_FINAL, 30, 0),
        "WDT" | "WP" | "PRR" | "PRI" => (Pos::Pron, S_NOUN, 0, 0),
        "PRD" => (Pos::Pron, S_NOUN, if matches!(lemma_lc, "bur" | "or" | "şur") { 150 } else { 0 }, 0),
        "PRD-PNON" => (Pos::Pron, S_POSS, 0, 0),
        "PRD-PNPOSS" => (Pos::Pron, S_POSS3, 0, 0),
        "PRP" | "PRP-IRR" => (Pos::Pron, S_PRON_PERS, 0, 0),
        "PRP-CASE" | "PRP$" | "PFX" => return None,
        "IN" => (Pos::Postp, S_POSTP, 30, 0),
        "CC" => (Pos::Conj, S_FINAL, 20, 0),
        "RPC" | "EP" | "OP" => (Pos::Particle, S_FINAL, 20, 0),
        "RPQ" => (Pos::Question, S_Q, 0, 0),
        "RPNEG" => (Pos::NegPred, S_NEGPRED, 0, 0),
        "EX" => (Pos::Exist, S_ADJ, 0, 0),
        "UH" => (Pos::Interj, S_FINAL, 150, 0),
        "DUP" => (Pos::Onom, S_FINAL, 100, 0),
        t if t.starts_with("VB") => (Pos::Verb, S_VERB, 10, 0),
        _ => return None,
    };
    Some(r)
}

impl Lexicon {
    /// Gömülü söz varlığını yükler.
    pub fn load_default() -> Lexicon {
        let mut lx = Self::parse(LEXICON_TSV);
        lx.apply_common(COMMON_ROOTS);
        lx.apply_opaque(OPAQUE_WORDS);
        lx
    }

    /// Opak sözcük listesini uygular.
    pub fn apply_opaque(&mut self, list: &str) {
        let set: rustc_hash::FxHashSet<String> = list
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(ab::turkish_lowercase)
            .collect();
        for v in self.variants.iter_mut() {
            let e = &self.entries[v.entry as usize];
            if set.contains(&ab::turkish_lowercase(&e.lemma)) {
                v.flags |= VF_OPAQUE;
            }
        }
    }

    /// Sık kök önselini uygular: sıradaki konuma göre -60 … -20 (×100) ödül.
    pub fn apply_common(&mut self, list: &str) {
        let mut items: Vec<(String, Option<String>)> = Vec::new();
        let mut seen = rustc_hash::FxHashSet::default();
        for line in list.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split('\t');
            let lemma = parts.next().unwrap().trim().to_string();
            let pos = parts.next().map(|s| s.trim().to_string());
            if seen.insert((lemma.clone(), pos.clone())) {
                items.push((lemma, pos));
            }
        }
        let n = items.len().max(1) as i32;
        let mut by_lemma: rustc_hash::FxHashMap<String, Vec<(Option<String>, i16)>> = Default::default();
        for (r, (lemma, pos)) in items.into_iter().enumerate() {
            let bonus = -(60 - (40 * r as i32) / n) as i16;
            by_lemma.entry(lemma).or_default().push((pos, bonus));
        }
        for v in self.variants.iter_mut() {
            let e = &self.entries[v.entry as usize];
            if matches!(e.pos, Pos::Proper | Pos::Abbrev) {
                continue;
            }
            let lemma = ab::turkish_lowercase(&e.lemma);
            if let Some(list) = by_lemma.get(&lemma) {
                let mut best: Option<i16> = None;
                for (pos, bonus) in list {
                    let ok = match pos.as_deref() {
                        None => true,
                        Some("ad") => e.pos == Pos::Noun,
                        Some("fiil") => e.pos == Pos::Verb,
                        Some("sıfat") => matches!(e.pos, Pos::Adj | Pos::Exist),
                        Some("sayı") => e.pos == Pos::Num,
                        Some("adıl") => matches!(e.pos, Pos::Pron | Pos::Det),
                        Some("belirteç") => e.pos == Pos::Adv,
                        Some("bağlaç") => matches!(e.pos, Pos::Conj | Pos::Particle),
                        Some(_) => false,
                    };
                    if ok {
                        best = Some(best.map_or(*bonus, |b: i16| b.min(*bonus)));
                    }
                }
                if let Some(b) = best {
                    v.cost += b;
                    v.flags |= VF_COMMON;
                }
            }
        }
    }

    pub fn parse(tsv: &str) -> Lexicon {
        let mut lx = Lexicon::default();
        let mut file_idx: rustc_hash::FxHashMap<String, u16> = Default::default();
        for line in tsv.lines() {
            if line.starts_with('#') || line.starts_with("kaynak_dosya") || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 7 {
                lx.skipped += 1;
                continue;
            }
            let (file, lineno, tag, root, morph, _features, compound) =
                (cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6].trim());
            let fidx = match file_idx.get(file) {
                Some(&i) => i,
                None => {
                    let i = lx.files.len() as u16;
                    lx.files.push(file.to_string());
                    file_idx.insert(file.to_string(), i);
                    i
                }
            };
            let line_no: u32 = lineno.parse().unwrap_or(0);
            lx.add_row(tag, root, morph, compound == "TRUE", fidx, line_no);
        }
        lx.add_builtins();
        lx
    }

    fn push_entry(&mut self, lemma: &str, tag: &str, pos: Pos, file: u16, line: u32) -> u32 {
        let id = self.entries.len() as u32;
        self.entries.push(Entry { lemma: lemma.to_string(), tag: tag.to_string(), pos, file, line });
        id
    }

    #[allow(clippy::too_many_arguments)]
    fn push_variant(
        &mut self,
        entry: u32,
        codes: &[u8],
        state: u8,
        key: u8,
        vclass: u8,
        mask: u8,
        req: u8,
        forbid: u8,
        cost: i16,
        flags: u8,
    ) {
        if codes.is_empty() {
            return;
        }
        let posc = if is_verbal(state) {
            POSC_VERBAL
        } else if matches!(state, S_FINAL | S_Q | S_NEGPRED | S_COPSTEM) {
            POSC_CLOSED
        } else {
            POSC_NOMINAL
        };
        self.variants.push(Variant {
            entry,
            codes: codes.iter().copied().collect(),
            state,
            key,
            vclass,
            mask,
            req,
            forbid,
            cost,
            flags,
            posc,
        });
    }

    fn add_row(&mut self, tag: &str, root: &str, morph: &str, is_compound: bool, file: u16, line: u32) {
        let folded = match fold(root) {
            Some(f) => f,
            None => {
                self.skipped += 1;
                return;
            }
        };
        let root_codes: SmallVec<[u8; 24]> = folded.codes.iter().copied().collect();
        let lemma_lc = ab::to_string(&root_codes);
        let (pos, mut state, cost, vflags) = match classify(tag, &lemma_lc) {
            Some(x) => x,
            None => {
                self.skipped += 1;
                return;
            }
        };
        // zamir özel durumları
        let mut spec = phon::SPEC_NONE;
        match (tag, lemma_lc.as_str()) {
            ("PRP", "onlar") | ("PRP", "bizler") | ("PRP", "sizler") => return,
            ("PRD-PNON", "bunlar") | ("PRD-PNON", "onlar") | ("PRD-PNON", "şunlar") => return,
            ("PRP", "o") | ("DT", "o") | ("DT", "bu") | ("DT", "şu") => {
                state = S_PRON_N;
                spec = phon::SPEC_PRON;
            }
            ("PRP", "bendeniz") => state = S_NOUN,
            _ => {}
        }
        let entry = self.push_entry(root, tag, pos, file, line);

        let mo = if morph == "~" { None } else { parse_morpho(morph) };
        let (letters, front): (SmallVec<[u8; 24]>, SmallVec<[bool; 24]>) = match &mo {
            Some(m) => (m.letters.clone(), m.front.clone()),
            None => (root_codes.clone(), root_codes.iter().map(|_| false).collect()),
        };
        // düzeltme işaretine duyarsız karşılaştırma (hel[l ↔ helal)
        let norm = |c: u8| match c {
            ab::AH => ab::A,
            ab::IH => ab::I,
            ab::UH => ab::U,
            ab::EH => ab::E,
            ab::OH => ab::O,
            c => c,
        };
        let (letters, front) = if letters != root_codes
            && letters.len() == root_codes.len()
            && letters.iter().zip(root_codes.iter()).all(|(&a, &b)| norm(a) == norm(b))
        {
            (root_codes.clone(), front)
        } else {
            (letters, front)
        };
        // işaretlerden çıkan taban kökle uyuşmalı (birleşiklerde işaretsiz gövde)
        let consistent = letters == root_codes
            || (is_compound && root_codes.starts_with(&letters))
            || (is_compound && letters.len() <= root_codes.len());
        let (letters, front, mo) = if consistent || mo.as_ref().map(|m| m.reading.is_some()).unwrap_or(false) {
            (letters, front, mo)
        } else {
            self.mismatched += 1;
            (root_codes.clone(), root_codes.iter().map(|_| false).collect(), None)
        };

        let verb = pos == Pos::Verb;
        let vclass = if verb { verb_class(tag) } else { 0 };
        let proper_like = vflags & (VF_PROPER | VF_ABBR) != 0;

        // ses anahtarı
        let harm = harmony_of(&letters, &front);
        let mut key = phon::key_with_harmony(&letters, harm);
        if let Some(m) = &mo {
            if let Some(rd) = &m.reading {
                key = phon::key_of(rd);
            }
            if m.su {
                key |= phon::SPEC_SU;
            }
        }
        if spec != phon::SPEC_NONE {
            key = (key & !phon::K_SPEC) | spec;
            if spec == phon::SPEC_PRON {
                key |= K_PN;
            }
        }
        if state == S_POSS3 {
            key |= K_PN;
        }
        if state == S_PRON_PERS && matches!(lemma_lc.as_str(), "ben" | "biz") {
            key = (key & !phon::K_SPEC) | phon::SPEC_GENM;
        }

        // ---- birleşik ad: tam yüzey (3. kişi işaretli) + işaretsiz gövde ----
        if is_compound && letters.len() < root_codes.len() && !verb {
            let full_key = phon::key_of(&root_codes) | K_PN;
            self.push_variant(entry, &root_codes, S_POSS3, full_key, 0, NX_ANY, 0, 0, cost, vflags | VF_COMPOUND);
            let stem_key = phon::key_with_harmony(&letters, harm);
            self.emit_alternations(entry, &letters, mo.as_ref(), S_CMPD, stem_key, 0, cost, vflags | VF_COMPOUND, false, proper_like);
            return;
        }

        // ---- ben/sen: bana, sana ----
        if state == S_PRON_PERS && matches!(lemma_lc.as_str(), "ben" | "sen") {
            self.push_variant(entry, &root_codes, state, key, 0, NX_ANY, 0, G_DAT, cost, vflags);
            let mut alt = root_codes.clone();
            alt[1] = ab::A; // ben → ban, sen → san
            let akey = phon::key_of(&alt);
            self.push_variant(entry, &alt, state, akey, 0, NX_ANY, G_DAT, 0, cost, vflags | VF_ALT);
            return;
        }

        self.emit_alternations(entry, &letters, mo.as_ref(), state, key, vclass, cost, vflags, verb, proper_like);
    }

    /// Bir gövdenin değişkelerini üretir.
    #[allow(clippy::too_many_arguments)]
    fn emit_alternations(
        &mut self,
        entry: u32,
        letters: &[u8],
        mo: Option<&Morpho>,
        state: u8,
        key: u8,
        vclass: u8,
        cost: i16,
        vflags: u8,
        verb: bool,
        proper_like: bool,
    ) {
        let base: SmallVec<[u8; 24]> = letters.iter().copied().collect();
        let last = *base.last().unwrap_or(&0);
        let voicing = mo.map(|m| m.voicing).unwrap_or(false);
        let nosoft = mo.map(|m| m.nosoft).unwrap_or(false);
        let gem = mo.map(|m| m.gemination).unwrap_or(false);
        let drop_idx = mo.and_then(|m| m.drop_idx);
        let narrow_e = mo.map(|m| m.narrow_e).unwrap_or(false);
        let foreign = mo.map(|m| m.reading.is_some()).unwrap_or(false);

        // ünlüyle başlayan ekten önceki değişke
        let mut alt = base.clone();
        let mut changed = false;
        if let Some(d) = drop_idx {
            if d < alt.len() {
                alt.remove(d);
                changed = true;
            }
        }
        if !proper_like && !foreign {
            let soft_default = !verb && !nosoft && !gem && (last == ab::K || last == ab::CC);
            if (voicing && matches!(last, ab::P | ab::T | ab::K | ab::CC)) || soft_default {
                changed |= soften(&mut alt);
            }
        }
        if gem {
            if let Some(&l) = alt.last() {
                alt.push(l);
                changed = true;
            }
        }

        if changed {
            // fiilde ünlü düşmesi yalnız çatı eklerinden önce (çağır → çağrıl)
            let drop_only_voice = verb && drop_idx.is_some();
            let akey = key_with_alt(&alt, key);
            if drop_only_voice {
                self.push_variant(entry, &base, state, key, vclass, NX_ANY, 0, 0, cost, vflags);
                self.push_variant(entry, &alt, state, akey, vclass, NX_V, G_VOICE, 0, cost, vflags | VF_ALT);
            } else {
                self.push_variant(entry, &base, state, key, vclass, NX_NOT_V, 0, 0, cost, vflags);
                self.push_variant(entry, &alt, state, akey, vclass, NX_V, 0, 0, cost, vflags | VF_ALT);
            }
        } else {
            self.push_variant(entry, &base, state, key, vclass, NX_ANY, 0, 0, cost, vflags);
        }

        // fiil: şimdiki zaman daralması (bekle → bekli-yor, de → di-yor)
        if verb {
            if let Some(nar) = narrow_stem(&base) {
                let nkey = phon::key_of(&nar) | (key & phon::K_SPEC);
                self.push_variant(entry, &nar, state, nkey, vclass, NX_Y, G_PROG, 0, cost, vflags | VF_ALT);
                // de-/ye-: diyecek, yiyen ölçünlü; diğerlerinde (bekliyen) ölçün dışı
                let (pen, f) = if narrow_e { (0, 0) } else { (200, VF_NONSTD) };
                self.push_variant(entry, &nar, state, nkey, vclass, NX_Y, 0, G_PROG, cost + pen, vflags | VF_ALT | f);
            }
        }
    }

    /// Yerleşik ek kayıtlar: bağımsız ek-fiil `i-` ve sözlükte eksik sözlükselleşmiş fiiller.
    fn add_builtins(&mut self) {
        // i- (idi, imiş, ise, iken): ünsüz gibi davranır, y almaz
        let e = self.push_entry("i", "COP", Pos::Copula, u16::MAX, 0);
        let k = Harmony::FRONT.bits(); // ön-düz, ünsüz sonlu gibi
        self.push_variant(e, &[ab::I], S_COPSTEM, k, 0, NX_ANY, 0, 0, 0, 0);

        let present: rustc_hash::FxHashSet<(String, bool)> = self
            .entries
            .iter()
            .map(|e| (ab::turkish_lowercase(&e.lemma), e.pos == Pos::Verb))
            .collect();
        // sözlükselleşmiş fiil gövdeleri (anlamı ettirgen okumadan ayrışmış)
        for (lemma, tag) in [
            ("kapat", "VB-HL-HR-DHR"),
            ("anlat", "VB-HL-HR-DHR"),
            ("getir", "VB-HL-HR-T"),
            ("götür", "VB-HL-HR-T"),
            ("öğret", "VB-HL-HR-DHR"),
            ("göster", "VB-HL-HR-T"),
        ] {
            if present.contains(&(lemma.to_string(), true)) {
                continue;
            }
            let e = self.push_entry(lemma, tag, Pos::Verb, u16::MAX, 0);
            let codes = ab::encode_str(lemma).unwrap();
            let key = phon::key_of(&codes);
            let base: SmallVec<[u8; 24]> = codes.iter().copied().collect();
            let mut alt = base.clone();
            // öğret/kapat/anlat: t korunur (öğretir), voicing yok
            let _ = &mut alt;
            self.push_variant(e, &base, S_VERB, key, verb_class(tag), NX_ANY, 0, 0, 10, 0);
        }
    }

    pub fn entry(&self, i: u32) -> &Entry {
        &self.entries[i as usize]
    }

    pub fn source_of(&self, i: u32) -> String {
        let e = self.entry(i);
        if e.file == u16::MAX {
            "yerleşik".to_string()
        } else {
            format!("{}:{}", self.files[e.file as usize], e.line)
        }
    }
}

/// Değişke yüzeyine göre anahtarı yeniler (özel alanlar ve n korunur).
fn key_with_alt(alt: &[u8], key: u8) -> u8 {
    let keep = key & (phon::K_SPEC | K_PN | phon::K_BACK | phon::K_ROUND);
    let mut k = keep;
    if let Some(&l) = alt.last() {
        if ab::is_vowel(l) {
            k |= phon::K_VEND;
        } else if ab::is_voiceless(l) {
            k |= phon::K_VLESS;
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variants_of<'a>(lx: &'a Lexicon, lemma: &str) -> Vec<(String, u8, u8)> {
        lx.variants
            .iter()
            .filter(|v| ab::turkish_lowercase(&lx.entry(v.entry).lemma) == lemma)
            .map(|v| (ab::to_string(&v.codes), v.state, v.mask))
            .collect()
    }

    #[test]
    fn loads_and_alternates() {
        let lx = Lexicon::load_default();
        assert!(lx.entries.len() > 40000, "{}", lx.entries.len());
        let k = variants_of(&lx, "kitap");
        assert!(k.iter().any(|(s, _, m)| s == "kitab" && *m == NX_V), "{k:?}");
        assert!(k.iter().any(|(s, _, m)| s == "kitap" && *m == NX_NOT_V), "{k:?}");
        let b = variants_of(&lx, "burun");
        assert!(b.iter().any(|(s, _, _)| s == "burn"), "{b:?}");
        let h = variants_of(&lx, "hak");
        assert!(h.iter().any(|(s, _, _)| s == "hakk"), "{h:?}");
        let r = variants_of(&lx, "renk");
        assert!(r.iter().any(|(s, _, _)| s == "reng"), "{r:?}");
        let r = variants_of(&lx, "ret");
        assert!(r.iter().any(|(s, _, _)| s == "redd"), "{r:?}");
        let p = variants_of(&lx, "park");
        assert!(!p.iter().any(|(s, _, _)| s == "parğ"), "{p:?}");
        let b = variants_of(&lx, "bekle");
        assert!(b.iter().any(|(s, _, _)| s == "bekli"), "{b:?}");
        let o = variants_of(&lx, "oyna");
        assert!(o.iter().any(|(s, _, _)| s == "oynu"), "{o:?}");
        let z = variants_of(&lx, "zeytinyağı");
        assert!(z.iter().any(|(s, st, _)| s == "zeytinyağ" && *st == S_CMPD), "{z:?}");
        assert!(z.iter().any(|(s, st, _)| s == "zeytinyağı" && *st == S_POSS3), "{z:?}");
        let b = variants_of(&lx, "ben");
        assert!(b.iter().any(|(s, _, _)| s == "ban"), "{b:?}");
    }

    #[test]
    fn mismatch_rate_is_small() {
        let lx = Lexicon::load_default();
        // işaret çözümünün kökle uyuşmadığı kayıtlar küçük bir azınlık olmalı
        assert!(lx.mismatched < 500, "uyuşmayan: {}", lx.mismatched);
    }
}
