//! Biçimbilimsel çözümleyici (v2).
//!
//! v1'in arama yolu birebir korunur; çıktı ise **kompakt aday kayıtlarıdır**:
//! sıcak yolda hiçbir dizge ayrılmaz, kök ve ekler tamsayıyla taşınır, okunur
//! dizgeler yalnız [`Cand::render`] ile istenince üretilir.
//!
//! * [`Analyzer::word_bounds`] / [`Analyzer::unit_bounds`] — kodlayıcının
//!   kullandığı v1 `stable` sınırları (eski kimliklerle birebir).
//! * [`Analyzer::analyze_unit`] — aday listesi, olasılıklar, tamlık bayrağı ve
//!   yüzey bölütlemesiyle tutarlı seçim.

use crate::alphabet::{self as ab, fold, Folded};
use crate::grammar::{self, *};
use crate::lexicon::{Lexicon, Pos, VF_NONSTD};
use crate::morph::{self, Kind, NX_ANY};
use crate::numbers;
use crate::phon;
use crate::search::{self, Collect, Raw, Start, CAP_ALL, CAP_FIRST};
use crate::tables::Tables;
use serde::Serialize;
use smallvec::SmallVec;
use std::sync::OnceLock;

/// Tahmini (sözlükte olmayan) kök için temel maliyet.
pub const GUESS_COST: i32 = 400;
/// Tahminde ekin her harfi için kanıt ödülü.
pub const GUESS_EVIDENCE_PER_CHAR: i32 = 25;
/// Tahminde en uzun ek zinciri (harf).
pub const GUESS_MAX_SUFFIX: usize = 18;
/// Tahmin aramasının toplam adım bütçesi.
pub const GUESS_STEPS: u32 = 12_000;
/// Aday listesi için maliyet penceresi.
pub const CANDIDATE_MARGIN: i32 = 450;
pub const MAX_CANDIDATES: usize = 16;

/// Parça işlevi: `0..NUM_MORPHS` ek kimlikleri (0 = kök), ardından özel parçalar.
pub const P_ROOT: u8 = morph::ROOT;
pub const P_APOS: u8 = 250;
pub const P_UNKNOWN: u8 = 251;
pub const P_NUMBER: u8 = 252;
pub const P_SUFFIX_UNK: u8 = 253;

/// Yazı birimi türü (W tablosu).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[repr(u8)]
pub enum UnitKind {
    Word = 0,
    Number = 1,
    /// Sözcük + kesme + ek (`Ankara'ya`).
    AposWord = 2,
    /// Sayı + kesme + ek (`2024'te`).
    AposNumber = 3,
    Punct = 4,
    Symbol = 5,
    Url = 6,
    Email = 7,
    Mention = 8,
}

impl UnitKind {
    pub const COUNT: usize = 9;
    pub fn name(self) -> &'static str {
        match self {
            UnitKind::Word => "word",
            UnitKind::Number => "number",
            UnitKind::AposWord => "apos_word",
            UnitKind::AposNumber => "apos_number",
            UnitKind::Punct => "punct",
            UnitKind::Symbol => "symbol",
            UnitKind::Url => "url",
            UnitKind::Email => "email",
            UnitKind::Mention => "mention",
        }
    }
    /// Biçimbilimsel çözümleme gerektiren tür mü?
    #[inline]
    pub fn is_lexical(self) -> bool {
        matches!(self, UnitKind::Word | UnitKind::Number | UnitKind::AposWord | UnitKind::AposNumber)
    }
    pub fn from_code(c: u8) -> Option<UnitKind> {
        Some(match c {
            0 => UnitKind::Word,
            1 => UnitKind::Number,
            2 => UnitKind::AposWord,
            3 => UnitKind::AposNumber,
            4 => UnitKind::Punct,
            5 => UnitKind::Symbol,
            6 => UnitKind::Url,
            7 => UnitKind::Email,
            8 => UnitKind::Mention,
            _ => return None,
        })
    }
}

/// Bir yazı biriminin bileşenleri (birime göre bayt aralıkları).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitParts {
    pub kind: UnitKind,
    /// Taban sonu (kesmeli birimde kesmenin başı; diğerlerinde birim sonu).
    pub base_end: u32,
    /// Kesme sonu = ek başı (yalnız kesmeli birimlerde anlamlı).
    pub apos_end: u32,
    pub len: u32,
}

impl UnitParts {
    pub fn simple(kind: UnitKind, len: u32) -> Self {
        UnitParts { kind, base_end: len, apos_end: len, len }
    }
}

/// Aday parçası: birime göre bayt sonu ve işlev.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Seg {
    pub end: u32,
    pub morph: u8,
}

pub const NO_ENTRY: u32 = u32::MAX;

/// Aday bayrakları.
pub const CF_GUESSED: u16 = 1;
pub const CF_NONSTD: u16 = 2;
pub const CF_NUMBER: u16 = 4;
/// Alfabe dışı, çözümlenemeyen birim.
pub const CF_UNKNOWN: u16 = 8;
pub const CF_APOS: u16 = 16;
/// Yüzey kodlamasının (v1 `stable`) kullandığı yol.
pub const CF_SURFACE: u16 = 32;
/// Yüzey yolu aday penceresinde yoktu, sonradan eklendi.
pub const CF_SURFACE_INSERTED: u16 = 64;
/// Kesmeden sonraki ek dizisi çözümlenemedi.
pub const CF_SUFFIX_UNK: u16 = 128;

/// Kompakt aday.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Cand {
    /// Sözlük girdisi (yoksa [`NO_ENTRY`]).
    pub entry: u32,
    /// Kök değişkesi (yoksa `u32::MAX`).
    pub variant: u32,
    pub root_pos: Pos,
    pub vflags: u8,
    pub flags: u16,
    pub cost: i32,
    pub prob: f32,
    /// Parçalar; ilk parça kök/sayı/bilinmeyen, birleşimleri birimin tamamıdır.
    pub segs: SmallVec<[Seg; 8]>,
}

impl Cand {
    /// Kök sonrası işlev dizisi (kesme ve bilinmeyen ek hariç).
    pub fn morph_ids(&self) -> impl Iterator<Item = u8> + '_ {
        self.segs.iter().skip(1).map(|s| s.morph).filter(|&m| (m as usize) < morph::NUM_MORPHS && m != 0)
    }

    /// Sözcüğün son türü (UPOS kodu, bkz. [`crate::features`]).
    pub fn final_upos(&self) -> &'static str {
        let mut u = self.root_pos.upos();
        if self.flags & CF_UNKNOWN != 0 {
            return "X";
        }
        for m in self.morph_ids() {
            if let Some(x) = morph_out_upos(m) {
                u = x;
            }
        }
        u
    }

    /// Yüzey bölütlemesi (`göz+lük+çü`).
    pub fn segmentation(&self, unit: &str) -> String {
        let mut out = String::with_capacity(unit.len() + self.segs.len());
        let mut prev = 0usize;
        for (i, s) in self.segs.iter().enumerate() {
            if i > 0 {
                out.push('+');
            }
            out.push_str(&unit[prev..s.end as usize]);
            prev = s.end as usize;
        }
        out
    }

    /// Okunur zengin görünüm.
    pub fn render(&self, an: &Analyzer, unit: &str, offset: usize) -> Analysis {
        let mut pieces = Vec::with_capacity(self.segs.len());
        let mut prev = 0usize;
        for s in &self.segs {
            let kind = match s.morph {
                P_ROOT if self.flags & CF_GUESSED != 0 && self.segs.len() == 1 => PieceKind::Unknown,
                P_ROOT => PieceKind::Root,
                P_APOS => PieceKind::Apostrophe,
                P_NUMBER => PieceKind::Number,
                P_UNKNOWN | P_SUFFIX_UNK => PieceKind::Unknown,
                _ => PieceKind::Suffix,
            };
            pieces.push(Piece {
                text: unit[prev..s.end as usize].to_string(),
                start: offset + prev,
                end: offset + s.end as usize,
                kind,
                morph: morph_label(s.morph),
            });
            prev = s.end as usize;
        }
        let root_end = self.segs.first().map(|s| s.end as usize).unwrap_or(0);
        let root = if self.entry != NO_ENTRY {
            an.lex.entry(self.entry).lemma.clone()
        } else if self.flags & (CF_UNKNOWN | CF_NUMBER) != 0 {
            unit[..root_end].to_string()
        } else {
            ab::turkish_lowercase(&unit[..root_end])
        };
        Analysis {
            word: unit.to_string(),
            lemma: self.lemma(an, unit),
            root,
            root_pos: if self.flags & CF_UNKNOWN != 0 { "bilinmeyen" } else { self.root_pos.tr() },
            upos: self.final_upos(),
            morphs: self.morph_ids().map(|m| morph::info(m).name).collect(),
            pieces,
            cost: self.cost,
            prob: self.prob,
            guessed: self.flags & CF_GUESSED != 0,
            nonstandard: self.flags & CF_NONSTD != 0,
            source: if self.entry != NO_ENTRY { an.lex.source_of(self.entry) } else { String::new() },
        }
    }

    /// Son sözlükbirim (türetilmiş gövde; türetim yoksa kök).
    pub fn lemma(&self, an: &Analyzer, unit: &str) -> String {
        if self.flags & (CF_UNKNOWN | CF_NUMBER) != 0 {
            return unit[..self.segs[0].end as usize].to_string();
        }
        let mut lemma_end = 0usize;
        let mut last: Option<u8> = None;
        for s in self.segs.iter().skip(1) {
            if (s.morph as usize) < morph::NUM_MORPHS && matches!(morph::info(s.morph).kind, Kind::Derivation | Kind::Voice) {
                lemma_end = s.end as usize;
                last = Some(s.morph);
            }
        }
        if lemma_end == 0 {
            return if self.entry != NO_ENTRY {
                ab::turkish_lowercase(&an.lex.entry(self.entry).lemma)
            } else {
                ab::turkish_lowercase(&unit[..self.segs[0].end as usize])
            };
        }
        match fold(&unit[..lemma_end]) {
            Some(f) => {
                let mut codes: Vec<u8> = f.codes.to_vec();
                if let (Some(l), Some(c)) = (last, codes.last_mut()) {
                    if *c == ab::GG {
                        *c = ab::K;
                    } else if *c == ab::C && l == morph::NOUN_GAC {
                        *c = ab::CC;
                    }
                }
                ab::to_string(&codes)
            }
            None => ab::turkish_lowercase(&unit[..lemma_end]),
        }
    }
}

/// Bir yazı biriminin çözümlemesi.
#[derive(Clone, Debug, Serialize)]
pub struct UnitAnalysis {
    pub kind: UnitKind,
    pub cands: Vec<Cand>,
    /// Seçilen aday (bağlamsız profilde yüzey yolu).
    pub chosen: u16,
    /// Arama bütçesi/tampon sınırına takılmadan tamamlandı mı?
    pub complete: bool,
}

impl UnitAnalysis {
    pub fn best(&self) -> Option<&Cand> {
        self.cands.get(self.chosen as usize)
    }
    fn empty(kind: UnitKind) -> Self {
        UnitAnalysis { kind, cands: Vec::new(), chosen: 0, complete: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Hash)]
pub enum PieceKind {
    Root,
    Suffix,
    Apostrophe,
    Number,
    Unknown,
}

/// Okunur parça.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Piece {
    pub text: String,
    pub start: usize,
    pub end: usize,
    pub kind: PieceKind,
    pub morph: &'static str,
}

/// Okunur aday (v1 `Analysis` alanlarıyla uyumlu).
#[derive(Clone, Debug, Serialize)]
pub struct Analysis {
    pub word: String,
    pub root: String,
    pub root_pos: &'static str,
    pub lemma: String,
    pub upos: &'static str,
    pub morphs: Vec<&'static str>,
    pub pieces: Vec<Piece>,
    pub cost: i32,
    pub prob: f32,
    pub guessed: bool,
    pub nonstandard: bool,
    pub source: String,
}

impl Analysis {
    pub fn segmentation(&self) -> String {
        self.pieces.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join("+")
    }
}

pub fn morph_label(m: u8) -> &'static str {
    match m {
        P_APOS => "APOS",
        P_NUMBER => "ROOT",
        P_UNKNOWN => "ROOT",
        P_SUFFIX_UNK => "SUFFIX?",
        m if (m as usize) < morph::NUM_MORPHS => morph::info(m).name,
        _ => "?",
    }
}

/// Bir ekin çıkış türü (UPOS) — tür değiştiren eklerde.
pub fn morph_out_upos(m: u8) -> Option<&'static str> {
    use morph::*;
    Some(match m {
        AGENT_CI | NESS | DIM_CIK | DIM_CAGIZ | FELLOW_DAS | GROUP_IZ | TOOL_ACAK | NOUN_GI | NOUN_IM | NOUN_ICI
        | NOUN_GAC | NOUN_TI | KIN_GIL => "NOUN",
        WITH_LI | WITHOUT | SIM_MSI | SIM_MTRAK | REL_SAL | LANG_CA | DEG_CA | ORD | DIST | NOUN_GIN | NOUN_IK
        | DEVER_GAN => "ADJ",
        VERB_LA | BECOME | ACQUIRE => "VERB",
        INF_MAK | VN_MA | VN_IS => "NOUN",
        PT_AN | PT_FUT | PT_MIS | PT_AOR | PT_NEG_AOR | PT_ASI | NMLZ_DIK => "ADJ",
        CV_IP | CV_ARAK | CV_INCA | CV_MADAN | CV_ALI | CV_DIKCA | CV_MAKSIZIN | CV_A | CV_ASIYA | APPROX_CASI
        | TIME_LEYIN | TIME_LARI | COP_KEN => "ADV",
        REL_KI => "ADJ",
        _ => return None,
    })
}

/// Kökten çözümleyicisi: sözlük + derlenmiş tablolar.
pub struct Analyzer {
    pub lex: Lexicon,
    pub tables: Tables,
    entry_pos: Vec<Pos>,
    grammar_hash: OnceLock<String>,
}

static GLOBAL: OnceLock<Analyzer> = OnceLock::new();

impl Default for Analyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl Analyzer {
    /// Gömülü sözlükle kurar.
    pub fn new() -> Analyzer {
        let lex = Lexicon::load_default();
        let g = grammar::build();
        let tables = Tables::build(&lex, &g);
        let entry_pos = lex.entries.iter().map(|e| e.pos).collect();
        Analyzer { lex, tables, entry_pos, grammar_hash: OnceLock::new() }
    }

    /// Süreç boyu paylaşılan örnek.
    pub fn global() -> &'static Analyzer {
        GLOBAL.get_or_init(Analyzer::new)
    }

    /// Dilbilgisi tablolarının içerik özeti.
    pub fn grammar_hash(&self) -> &str {
        self.grammar_hash.get_or_init(|| self.tables.content_hash())
    }

    #[inline]
    pub fn caps_of(f: &Folded) -> u8 {
        (f.first_upper() as u8 * CAP_FIRST) | (f.all_upper() as u8 * CAP_ALL)
    }

    // ------------------------------------------------------------------
    // ham adaylar (v1 ile birebir)
    // ------------------------------------------------------------------

    /// Bir sözcüğün ham adayları (sözlük + gerekirse tahmin) ve tamlık bilgisi.
    pub fn raw_candidates(&self, f: &Folded, margin: i32, max: usize) -> (Vec<Raw>, bool) {
        let caps = Self::caps_of(f);
        let tk = search::topk(&self.tables, &f.codes, caps, margin, max);
        let complete = tk.complete();
        if tk.cands.is_empty() {
            return (self.guess(f, max), complete);
        }
        (tk.cands, complete)
    }

    /// Bağlamsız en iyi ham çözüm (GPU ile birebir aynı ilk aşama + tahmin).
    pub fn raw_best(&self, f: &Folded) -> Option<Raw> {
        let caps = Self::caps_of(f);
        search::best(&self.tables, &f.codes, caps).or_else(|| self.guess(f, 1).into_iter().next())
    }

    /// Sözlükte kökü bulunmayan sözcük için tahmin: bilinmeyen ad gövdesi + ek zinciri.
    pub fn guess(&self, f: &Folded, max: usize) -> Vec<Raw> {
        let w = &f.codes[..];
        let n = w.len();
        let mut res: Vec<Raw> = Vec::new();
        if n == 0 || n > search::MAX_WORD_CODES {
            return res;
        }
        res.push(Raw { variant: u32::MAX, root_end: n as u8, steps: Default::default(), cost: GUESS_COST });
        let state = if f.first_upper() { S_PROPER } else { S_NOUN };
        let mut budget = GUESS_STEPS;
        for p in (3.max(n.saturating_sub(GUESS_MAX_SUFFIX))..n).rev() {
            let stem = &w[..p];
            if !stem.iter().any(|&c| ab::is_vowel(c)) {
                continue;
            }
            let key = phon::key_of(stem);
            let mut cands = Vec::new();
            let st = Start { variant: u32::MAX, pos: p as u8, state, key, vclass: 0, mask: NX_ANY, req: 0, forbid: 0, cost: GUESS_COST };
            search::dfs(
                &self.tables,
                w,
                st,
                search::CONFIRM_NONE,
                &mut Collect::All { out: &mut cands, margin: 300, max: 8, best: i32::MAX, dropped: 0 },
                &mut budget,
            );
            for mut r in cands {
                let mut prev = r.root_end as usize;
                let mut ev = 0;
                for s in &r.steps {
                    let len = s.end as usize - prev;
                    if morph::info(s.morph).kind != Kind::Derivation {
                        ev += GUESS_EVIDENCE_PER_CHAR * len as i32 - 30;
                    } else {
                        ev -= 100;
                    }
                    prev = s.end as usize;
                }
                r.cost -= ev;
                res.push(r);
            }
        }
        res.sort_by_key(|r| r.cost);
        res.truncate(max.max(1));
        res
    }

    /// Kesmeden sonraki ek dizisinin ayrıştırılması (taban durum ve anahtarıyla).
    fn suffix_raws(&self, suffix: &[u8], state: u8, keys: &[u8]) -> Vec<Raw> {
        let mut out = Vec::new();
        let mut budget = search::MAX_STEPS;
        for &key in keys {
            let st = Start { variant: u32::MAX, pos: 0, state, key, vclass: 0, mask: NX_ANY, req: 0, forbid: 0, cost: 0 };
            search::dfs(
                &self.tables,
                suffix,
                st,
                search::CONFIRM_NONE,
                &mut Collect::All { out: &mut out, margin: 200, max: 8, best: i32::MAX, dropped: 0 },
                &mut budget,
            );
        }
        out.sort_by_key(|r| r.cost);
        out.dedup();
        out
    }

    /// Kesmeli birimde tabanın durum ve ses anahtarları (v1 sırası).
    fn apos_base_context(&self, base: &str, is_number: bool) -> (u8, Vec<u8>, Option<Folded>) {
        if is_number {
            return (S_NUM, vec![numbers::number_key(base)], None);
        }
        match fold(base) {
            Some(bf) => {
                let mut keys: Vec<u8> = Vec::new();
                if let Some(r) = self.tables.variants_exact(&bf.codes) {
                    for v in r {
                        let st = self.tables.v_state[v];
                        if !grammar::is_verbal(st) && self.tables.v_mask[v] != morph::NX_V {
                            let k = self.tables.v_key[v] & !phon::K_SPEC;
                            if !keys.contains(&k) {
                                keys.push(k);
                            }
                        }
                    }
                }
                if bf.all_upper() && bf.len() >= 2 {
                    for k in numbers::abbreviation_keys(&bf.codes) {
                        if !keys.contains(&k) {
                            keys.push(k);
                        }
                    }
                }
                let spell = phon::key_of(&bf.codes);
                if !keys.contains(&spell) {
                    keys.push(spell);
                }
                let state = if bf.first_upper() { S_PROPER } else { S_NOUN };
                (state, keys, Some(bf))
            }
            None => (S_PROPER, vec![phon::K_BACK], None),
        }
    }

    // ------------------------------------------------------------------
    // yüzey sınırları (kodlayıcı; v1 `stable` ile birebir)
    // ------------------------------------------------------------------

    /// Sözcüğün bağlamsız parça sınırları (bayt, son sınır dahil).
    pub fn word_bounds(&self, word: &str, out: &mut SmallVec<[u32; 8]>) {
        out.clear();
        if let Some(f) = fold(word) {
            if let Some(r) = self.raw_best(&f) {
                bounds_from_raw(&f, &r, word.len(), out);
                return;
            }
        }
        out.push(word.len() as u32);
    }

    /// Kesmeli birimin parça sınırları (birime göre bayt, son sınır dahil).
    pub fn unit_bounds(&self, unit: &str, parts: &UnitParts, out: &mut SmallVec<[u32; 8]>) {
        out.clear();
        let base = &unit[..parts.base_end as usize];
        let suffix = &unit[parts.apos_end as usize..];
        out.push(parts.base_end);
        out.push(parts.apos_end);
        let (state, keys, _) = self.apos_base_context(base, parts.kind == UnitKind::AposNumber);
        if let Some(sf) = fold(suffix) {
            let raws = self.suffix_raws(&sf.codes, state, &keys);
            if let Some(r) = raws.first() {
                for s in &r.steps {
                    out.push(parts.apos_end + sf.starts[s.end as usize]);
                }
                return;
            }
        }
        out.push(parts.len);
    }

    // ------------------------------------------------------------------
    // aday listeleri
    // ------------------------------------------------------------------

    fn cand_from_raw(&self, word_len: usize, f: &Folded, r: &Raw, base_off: u32) -> Cand {
        let t = &self.tables;
        let guessed = r.variant == u32::MAX;
        let (entry, root_pos, vflags) = if guessed {
            (NO_ENTRY, if f.first_upper() { Pos::Proper } else { Pos::Noun }, 0u8)
        } else {
            let v = r.variant as usize;
            let e = t.v_entry[v];
            (e, self.entry_pos[e as usize], t.v_flags[v])
        };
        let mut segs: SmallVec<[Seg; 8]> = SmallVec::new();
        if guessed && r.steps.is_empty() {
            segs.push(Seg { end: base_off + word_len as u32, morph: P_ROOT });
        } else {
            segs.push(Seg { end: base_off + f.starts[r.root_end as usize], morph: P_ROOT });
            for s in &r.steps {
                segs.push(Seg { end: base_off + f.starts[s.end as usize], morph: s.morph });
            }
        }
        let mut flags = 0u16;
        if guessed {
            flags |= CF_GUESSED;
        }
        if vflags & VF_NONSTD != 0 {
            flags |= CF_NONSTD;
        }
        Cand { entry, variant: r.variant, root_pos, vflags, flags, cost: r.cost, prob: 0.0, segs }
    }

    fn unknown_cand(len: u32) -> Cand {
        let mut segs = SmallVec::new();
        segs.push(Seg { end: len, morph: P_UNKNOWN });
        Cand { entry: NO_ENTRY, variant: u32::MAX, root_pos: Pos::Noun, vflags: 0, flags: CF_UNKNOWN | CF_GUESSED, cost: GUESS_COST * 2, prob: 1.0, segs }
    }

    fn number_cand(len: u32) -> Cand {
        let mut segs = SmallVec::new();
        segs.push(Seg { end: len, morph: P_NUMBER });
        Cand { entry: NO_ENTRY, variant: u32::MAX, root_pos: Pos::Num, vflags: 0, flags: CF_NUMBER, cost: 0, prob: 1.0, segs }
    }

    /// Bir sözcüğün bağlamsız adayları; seçim yüzey yoluyla tutarlıdır.
    pub fn analyze_word(&self, word: &str) -> UnitAnalysis {
        let Some(f) = fold(word) else {
            let mut ua = UnitAnalysis::empty(UnitKind::Word);
            ua.cands.push(Self::unknown_cand(word.len() as u32));
            return ua;
        };
        let (raws, complete) = self.raw_candidates(&f, CANDIDATE_MARGIN, MAX_CANDIDATES * 2);
        let mut cands: Vec<Cand> = Vec::with_capacity(raws.len());
        let mut raw_of: Vec<usize> = Vec::with_capacity(raws.len());
        for (ri, r) in raws.iter().enumerate() {
            let c = self.cand_from_raw(word.len(), &f, r, 0);
            if !cands.iter().any(|x| self.same_reading(word, x, &c)) {
                cands.push(c);
                raw_of.push(ri);
            }
        }
        cands.truncate(MAX_CANDIDATES);
        raw_of.truncate(MAX_CANDIDATES);
        // yüzey (kodlayıcı) yolu
        let mut chosen = 0usize;
        if let Some(best) = self.raw_best(&f) {
            match raw_of.iter().position(|&ri| raws[ri] == best) {
                Some(k) => {
                    chosen = k;
                    cands[k].flags |= CF_SURFACE;
                }
                None => {
                    let mut c = self.cand_from_raw(word.len(), &f, &best, 0);
                    c.flags |= CF_SURFACE | CF_SURFACE_INSERTED;
                    match cands.iter().position(|x| self.same_reading(word, x, &c)) {
                        Some(k) => {
                            chosen = k;
                            cands[k].flags |= CF_SURFACE;
                        }
                        None => {
                            let pos = cands.iter().position(|x| x.cost > c.cost).unwrap_or(cands.len());
                            cands.insert(pos, c);
                            chosen = pos;
                        }
                    }
                }
            }
        }
        softmax(&mut cands);
        UnitAnalysis { kind: UnitKind::Word, cands, chosen: chosen as u16, complete }
    }

    /// v1'in aday tekilleştirme anahtarı: (kök yazımı, kök türü, bölütleme, işlevler).
    fn same_reading(&self, word: &str, a: &Cand, b: &Cand) -> bool {
        if a.root_pos != b.root_pos || a.segs != b.segs {
            return false;
        }
        match (a.entry, b.entry) {
            (NO_ENTRY, NO_ENTRY) => true,
            (NO_ENTRY, _) | (_, NO_ENTRY) => {
                let root_end = a.segs[0].end as usize;
                let g = ab::turkish_lowercase(&word[..root_end]);
                let e = if a.entry == NO_ENTRY { b.entry } else { a.entry };
                self.lex.entry(e).lemma == g
            }
            (x, y) => x == y || self.lex.entry(x).lemma == self.lex.entry(y).lemma,
        }
    }

    /// Kesmeli birimin adayları (`Ankara'ya`, `2024'te`, `TBMM'ye`).
    pub fn analyze_apostrophe(&self, unit: &str, parts: &UnitParts) -> UnitAnalysis {
        let base = &unit[..parts.base_end as usize];
        let suffix = &unit[parts.apos_end as usize..];
        let is_num = parts.kind == UnitKind::AposNumber;
        let (state, keys, bf) = self.apos_base_context(base, is_num);
        // taban çözümü (yalnız kök)
        let base_c = if is_num {
            Self::number_cand(parts.base_end)
        } else {
            match &bf {
                Some(bf) => {
                    let (raws, _) = self.raw_candidates(bf, CANDIDATE_MARGIN, 4);
                    match raws.into_iter().find(|r| r.steps.is_empty()) {
                        Some(r) => self.cand_from_raw(base.len(), bf, &r, 0),
                        None => {
                            let mut c = Self::unknown_cand(parts.base_end);
                            c.segs[0].morph = P_ROOT;
                            c
                        }
                    }
                }
                None => Self::unknown_cand(parts.base_end),
            }
        };
        let mut cands = Vec::new();
        let mut complete = true;
        let join = |raw: Option<(&Folded, &Raw)>| -> Cand {
            let mut c = base_c.clone();
            c.flags |= CF_APOS;
            c.segs.push(Seg { end: parts.apos_end, morph: P_APOS });
            match raw {
                Some((sf, r)) => {
                    for s in &r.steps {
                        c.segs.push(Seg { end: parts.apos_end + sf.starts[s.end as usize], morph: s.morph });
                    }
                    c.cost += r.cost;
                }
                None => {
                    c.segs.push(Seg { end: parts.len, morph: P_SUFFIX_UNK });
                    c.cost += GUESS_COST;
                    c.flags |= CF_GUESSED | CF_SUFFIX_UNK;
                }
            }
            c
        };
        match fold(suffix) {
            Some(sf) => {
                let raws = self.suffix_raws(&sf.codes, state, &keys);
                if raws.len() > MAX_CANDIDATES {
                    complete = false;
                }
                for r in raws.iter().take(MAX_CANDIDATES) {
                    cands.push(join(Some((&sf, r))));
                }
                if cands.is_empty() {
                    cands.push(join(None));
                }
            }
            None => cands.push(join(None)),
        }
        cands[0].flags |= CF_SURFACE;
        softmax(&mut cands);
        UnitAnalysis { kind: parts.kind, cands, chosen: 0, complete }
    }

    /// Herhangi bir yazı birimini çözümler.
    pub fn analyze_unit(&self, unit: &str, parts: &UnitParts) -> UnitAnalysis {
        match parts.kind {
            UnitKind::Word => self.analyze_word(unit),
            UnitKind::AposWord | UnitKind::AposNumber => self.analyze_apostrophe(unit, parts),
            UnitKind::Number => {
                let mut ua = UnitAnalysis::empty(UnitKind::Number);
                let mut c = Self::number_cand(parts.len);
                c.flags |= CF_SURFACE;
                ua.cands.push(c);
                ua
            }
            k => UnitAnalysis::empty(k),
        }
    }

    // ------------------------------------------------------------------
    // üretim
    // ------------------------------------------------------------------

    /// Biçimbilimsel üretim: kök + ek işlevleri → yazılı yüzey(ler).
    pub fn generate(&self, lemma: &str, morphs: &[&str]) -> Vec<String> {
        let ids: Option<Vec<u8>> = morphs.iter().map(|m| morph::by_name(m)).collect();
        let Some(ids) = ids else { return Vec::new() };
        let Some(codes) = ab::encode_str(&ab::turkish_lowercase(lemma)) else { return Vec::new() };
        let t = &self.tables;
        let entries: Vec<u32> = match t.variants_exact(&codes) {
            Some(r) => r.map(|v| t.v_entry[v]).collect(),
            None => return Vec::new(),
        };
        let mut out: Vec<String> = Vec::new();
        for var in self.lex.variants.iter() {
            if !entries.contains(&var.entry) {
                continue;
            }
            let mut surf: Vec<u8> = var.codes.to_vec();
            self.gen_rec(&ids, 0, var.state, var.key, var.vclass, var.mask, var.req, var.forbid, &mut surf, &mut out);
        }
        out.sort();
        out.dedup();
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_rec(&self, ids: &[u8], k: usize, state: u8, key: u8, vcls: u8, mask: u8, req: u8, forbid: u8, surf: &mut Vec<u8>, out: &mut Vec<String>) {
        let t = &self.tables;
        if k == ids.len() {
            if t.st_final[state as usize] != NOT_FINAL && mask & morph::NX_E != 0 && req == 0 {
                out.push(ab::to_string(surf));
            }
            return;
        }
        let m = ids[k];
        let g = t.m_groups[m as usize];
        if (req != 0 && g & req == 0) || forbid & g != 0 {
            return;
        }
        let s = state as usize;
        for ti in t.st_off[s] as usize..t.st_off[s + 1] as usize {
            if t.tr_morph[ti] != m {
                continue;
            }
            let slot = t.slot(m, key, vcls);
            let a0 = t.slot_start[slot] as usize;
            for a in a0..a0 + t.slot_count[slot] as usize {
                if t.a_first[a] & mask == 0 {
                    continue;
                }
                let n0 = surf.len();
                surf.extend_from_slice(t.allo_surface(a));
                self.gen_rec(ids, k + 1, t.tr_to[ti], t.a_key[a], t.a_vclass[a], t.a_mask[a], t.a_req[a], t.a_forbid[a], surf, out);
                surf.truncate(n0);
            }
        }
    }
}

/// Ham çözümden bayt sınırları (son sınır dahil).
pub fn bounds_from_raw(f: &Folded, r: &Raw, word_len: usize, out: &mut SmallVec<[u32; 8]>) {
    if r.variant != u32::MAX || !r.steps.is_empty() {
        out.push(f.starts[r.root_end as usize]);
        for s in &r.steps {
            out.push(f.starts[s.end as usize]);
        }
    } else {
        out.push(word_len as u32);
    }
}

/// Maliyetlerden olasılık (sıcaklık 100 maliyet birimi = 1 nat).
pub fn softmax(v: &mut [Cand]) {
    if v.is_empty() {
        return;
    }
    let m = v.iter().map(|a| a.cost).min().unwrap() as f32;
    let mut z = 0.0f32;
    for a in v.iter_mut() {
        a.prob = (-(a.cost as f32 - m) / 100.0).exp();
        z += a.prob;
    }
    for a in v.iter_mut() {
        a.prob /= z;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn an() -> &'static Analyzer {
        Analyzer::global()
    }

    #[test]
    fn plan_example() {
        let w = "Gözlükçülerimizden";
        let ua = an().analyze_word(w);
        let a = ua.best().unwrap().render(an(), w, 0);
        assert_eq!(a.segmentation(), "Göz+lük+çü+ler+imiz+den");
        assert_eq!(a.root, "göz");
        assert_eq!(a.lemma, "gözlükçü");
        assert_eq!(a.morphs, vec!["NESS", "AGENT_CI", "PL", "P1PL", "ABL"]);
        assert_eq!(a.pieces[1].start, 4);
        assert!(ua.complete);
    }

    #[test]
    fn surface_choice_matches_bounds() {
        for w in ["kitabı", "evleri", "defterin", "geldiğinde", "lunatekten", "yazar", "gözlüğüm"] {
            let ua = an().analyze_word(w);
            let c = ua.best().unwrap();
            assert!(c.flags & CF_SURFACE != 0);
            let mut b = SmallVec::new();
            an().word_bounds(w, &mut b);
            let ends: SmallVec<[u32; 8]> = c.segs.iter().map(|s| s.end).collect();
            assert_eq!(ends, b, "{w}");
        }
    }

    #[test]
    fn ambiguity_kept() {
        let ua = an().analyze_word("kitabı");
        let ms: Vec<Vec<u8>> = ua.cands.iter().map(|c| c.morph_ids().collect()).collect();
        assert!(ms.contains(&vec![morph::ACC]));
        assert!(ms.contains(&vec![morph::P3SG]));
        let s: f32 = ua.cands.iter().map(|c| c.prob).sum();
        assert!((s - 1.0).abs() < 1e-4);
    }

    #[test]
    fn apostrophe_units() {
        let u = "Ankara’ya";
        let base_end = "Ankara".len() as u32;
        let parts = UnitParts { kind: UnitKind::AposWord, base_end, apos_end: base_end + 3, len: u.len() as u32 };
        let ua = an().analyze_apostrophe(u, &parts);
        let a = ua.best().unwrap().render(an(), u, 0);
        assert_eq!(a.segmentation(), "Ankara+’+ya");
        assert_eq!(a.morphs, vec!["DAT"]);
        let mut b = SmallVec::new();
        an().unit_bounds(u, &parts, &mut b);
        assert_eq!(b.as_slice(), &[6, 9, 11]);
    }

    #[test]
    fn guess_and_generate() {
        let ua = an().analyze_word("zömellerden");
        let c = ua.best().unwrap();
        assert!(c.flags & CF_GUESSED != 0);
        assert_eq!(c.segmentation("zömellerden"), "zömel+ler+den");
        assert_eq!(an().generate("kitap", &["PL", "P1SG", "ABL"]), vec!["kitaplarımdan"]);
        assert_eq!(an().generate("defter", &["GEN"]), an().generate("defter", &["P2SG"]));
    }
}
