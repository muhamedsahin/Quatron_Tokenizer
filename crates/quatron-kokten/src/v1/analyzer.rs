//! v1 çözümleyicisi (birebir; v2'nin ortak sözlük ve tablolarını kullanır).
//!
//! Kullanıcıya dönük çözümleyici.
//!
//! Bir sözcük için **kök** (başlangıç tabanı), **sözlükbirim** (son türetilmiş
//! gövde), ek işlevleri, ham bayt aralıkları ve kaynak sözlük kaydını üretir.
//! Bağlamsız aday listesi maliyete göre sıralıdır; bağlam sıralaması
//! [`crate::rank`] içindedir.

use crate::alphabet::{self as ab, fold, Folded};
use crate::grammar::{self, *};
use crate::lexicon::{Pos, VF_NONSTD};
use crate::morph::{self, Kind, NX_ANY};
use crate::numbers;
use crate::phon;
use crate::pretok::{self, SegKind, Segment};
use super::rank::{self, Profile};
use crate::search::{self, Collect, Raw, Start, CAP_ALL, CAP_FIRST};
use serde::Serialize;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Hash)]
pub enum PieceKind {
    /// Kök (taban) parçası.
    Root,
    /// Ek parçası.
    Suffix,
    /// Ek ayıran kesme.
    Apostrophe,
    /// Rakamlı sayı.
    Number,
    /// Çözümlenemeyen sözcük / sözlük dışı biçim.
    Unknown,
}

/// Yüzey parçası.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Piece {
    pub text: String,
    /// Ham metindeki bayt aralığı (sözcüğe ya da verilen metne göre).
    pub start: usize,
    pub end: usize,
    pub kind: PieceKind,
    /// İşlev adı: kök için `ROOT`, ekler için `PL`, `P3SG`, `LOC` …
    pub morph: &'static str,
}

/// Tek bir çözüm.
#[derive(Clone, Debug, Serialize)]
pub struct Analysis {
    /// Sözcüğün ham yazımı.
    pub word: String,
    /// En küçük taban (sözlükteki yazım).
    pub root: String,
    /// Tabanın sözcük türü.
    pub root_pos: &'static str,
    /// Son sözlükbirim (türetilmiş gövde; türetim yoksa kök).
    pub lemma: String,
    /// Sözcüğün son türü (UPOS).
    pub upos: &'static str,
    /// Kökün sağındaki işlevler, sırasıyla.
    pub morphs: Vec<&'static str>,
    /// Yüzey parçaları (birleşimi sözcüğün ham yazımıdır).
    pub pieces: Vec<Piece>,
    /// Bağlamsız maliyet (küçük = olası).
    pub cost: i32,
    /// Aday listesi içinde olasılık (softmax).
    pub prob: f32,
    /// Kök sözlükte değil, tahmin edildi.
    pub guessed: bool,
    /// Ölçün dışı yazım içeriyor (ör. bekliyen).
    pub nonstandard: bool,
    /// Kök kaydının kaynağı (`dosya:satır`).
    pub source: String,
    /// Kök değişkesi bayrakları (birleşik ad, özel ad …).
    #[serde(skip)]
    pub flags: u8,
    #[serde(skip)]
    pub raw: Raw,
}

impl Analysis {
    /// `göz+lük+çü+ler+imiz+den` biçimi.
    pub fn segmentation(&self) -> String {
        self.pieces.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join("+")
    }
    /// `göz(ROOT)+lük(NESS)+…` biçimi.
    pub fn gloss(&self) -> String {
        self.pieces.iter().map(|p| format!("{}:{}", p.text, p.morph)).collect::<Vec<_>>().join(" + ")
    }
    /// Sözcük içi sınırlar (kod noktası konumu, baş ve son hariç).
    pub fn boundaries_cp(&self) -> Vec<usize> {
        let mut v = Vec::new();
        let mut cp = 0usize;
        for p in &self.pieces[..self.pieces.len().saturating_sub(1)] {
            cp += p.text.chars().count();
            v.push(cp);
        }
        v
    }
    /// Kökten sonraki ilk ek işlevi dizisi virgülle.
    pub fn morph_string(&self) -> String {
        self.morphs.join(",")
    }
}

/// Bir metindeki çözümlenmiş birim (sözcük, sayı+ek …).
#[derive(Clone, Debug, Serialize)]
pub struct UnitAnalysis {
    pub text: String,
    pub start: usize,
    pub end: usize,
    /// Bağlam sıralamasından sonra seçilen aday indeksi.
    pub chosen: usize,
    pub candidates: Vec<Analysis>,
}

impl UnitAnalysis {
    pub fn best(&self) -> Option<&Analysis> {
        self.candidates.get(self.chosen)
    }
}

/// Bir sözcük birimi (ön bölütlemeden).
#[derive(Clone, Copy, Debug)]
pub struct Unit {
    pub base: Segment,
    pub apos: Option<Segment>,
    pub suffix: Option<Segment>,
}

impl Unit {
    pub fn start(&self) -> usize {
        self.base.start as usize
    }
    pub fn end(&self) -> usize {
        self.suffix.map(|s| s.end).unwrap_or(self.base.end) as usize
    }
}

/// Bölütleri sözcük birimlerine toplar (taban + kesme + ek).
pub fn units(segs: &[Segment]) -> Vec<(usize, Unit)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < segs.len() {
        let s = segs[i];
        if matches!(s.kind, SegKind::Word | SegKind::Number) {
            if i + 2 < segs.len() && segs[i + 1].kind == SegKind::Apostrophe && segs[i + 2].kind == SegKind::Suffix {
                out.push((i, Unit { base: s, apos: Some(segs[i + 1]), suffix: Some(segs[i + 2]) }));
                i += 3;
                continue;
            }
            out.push((i, Unit { base: s, apos: None, suffix: None }));
        }
        i += 1;
    }
    out
}

/// Kökten çözümleyicisi (v1 API'si). Sözlük ve tablolar v2 çözümleyicisiyle ortaktır
/// (`lex`, `tables` alanlarına `Deref` ile erişilir).
pub struct Analyzer {
    inner: &'static crate::analyzer::Analyzer,
}

impl std::ops::Deref for Analyzer {
    type Target = crate::analyzer::Analyzer;
    fn deref(&self) -> &Self::Target {
        self.inner
    }
}

static GLOBAL: OnceLock<Analyzer> = OnceLock::new();

impl Default for Analyzer {
    fn default() -> Self {
        Self::new()
    }
}

/// Bir ekin çıkış türü (UPOS) — tür değiştiren eklerde.
fn morph_out_upos(m: u8) -> Option<&'static str> {
    use morph::*;
    Some(match m {
        AGENT_CI | NESS | DIM_CIK | DIM_CAGIZ | FELLOW_DAS | GROUP_IZ | TOOL_ACAK | NOUN_GI | NOUN_IM
        | NOUN_ICI | NOUN_GAC | NOUN_TI | KIN_GIL => "NOUN",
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

impl Analyzer {
    /// Gömülü sözlükle kurar (~80 ms).
    pub fn new() -> Analyzer {
        Analyzer { inner: crate::analyzer::Analyzer::global() }
    }

    /// v2 çözümleyicisi.
    pub fn v2(&self) -> &'static crate::analyzer::Analyzer {
        self.inner
    }

    /// Süreç boyu paylaşılan örnek.
    pub fn global() -> &'static Analyzer {
        GLOBAL.get_or_init(Analyzer::new)
    }

    /// Büyük harf bayrakları.
    #[inline]
    pub fn caps_of(f: &Folded) -> u8 {
        (f.first_upper() as u8 * CAP_FIRST) | (f.all_upper() as u8 * CAP_ALL)
    }

    // ------------------------------------------------------------------
    // ham adaylar
    // ------------------------------------------------------------------

    /// Bir sözcüğün ham adayları (sözlük + gerekirse tahmin).
    pub fn raw_candidates(&self, f: &Folded, margin: i32, max: usize) -> Vec<Raw> {
        let caps = Self::caps_of(f);
        let mut v = search::all(&self.tables, &f.codes, caps, margin, max);
        if v.is_empty() {
            v = self.guess(f, max);
        }
        v
    }

    /// Bağlamsız en iyi ham çözüm (GPU ile birebir aynı ilk aşama + tahmin).
    pub fn raw_best(&self, f: &Folded) -> Option<Raw> {
        let caps = Self::caps_of(f);
        search::best(&self.tables, &f.codes, caps).or_else(|| self.guess(f, 1).into_iter().next())
    }

    /// Sözlükte kökü bulunmayan sözcük için tahmin: bilinmeyen ad gövdesi + ek zinciri.
    ///
    /// Ekler, yalnız harf benzerliğiyle değil, sonlu durumlu dizilim ve ses
    /// uyumuyla birlikte doğrulanınca ayrılır. Her ek kanıt ödülü alır; gövde
    /// en az üç harf ve bir ünlü içermelidir.
    pub fn guess(&self, f: &Folded, max: usize) -> Vec<Raw> {
        let w = &f.codes[..];
        let n = w.len();
        let mut res: Vec<Raw> = Vec::new();
        if n == 0 || n > 250 {
            return res;
        }
        // bütün sözcük tek kök
        res.push(Raw { variant: u32::MAX, root_end: n as u8, steps: Default::default(), cost: GUESS_COST });
        let state = if f.first_upper() { S_PROPER } else { S_NOUN };
        // Ek zinciri en çok GUESS_MAX_SUFFIX harf olabilir; adım bütçesi sınırlıdır.
        let mut budget = GUESS_STEPS;
        for p in (3.max(n.saturating_sub(GUESS_MAX_SUFFIX))..n).rev() {
            let stem = &w[..p];
            if !stem.iter().any(|&c| ab::is_vowel(c)) {
                continue;
            }
            let key = phon::key_of(stem);
            let mut cands = Vec::new();
            let st = Start {
                variant: u32::MAX,
                pos: p as u8,
                state,
                key,
                vclass: 0,
                mask: NX_ANY,
                req: 0,
                forbid: 0,
                cost: GUESS_COST,
            };
            search::dfs(&self.tables, w, st, search::CONFIRM_NONE, &mut Collect::All { out: &mut cands, margin: 300, max: 8, best: i32::MAX, dropped: 0 }, &mut budget);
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

    // ------------------------------------------------------------------
    // zengin çözüm
    // ------------------------------------------------------------------

    /// Ham çözümden zengin kayıt. `word` sözcüğün ham yazımı, `offset` ham metindeki başlangıcı.
    pub fn to_analysis(&self, word: &str, f: &Folded, raw: &Raw, offset: usize) -> Analysis {
        let t = &self.tables;
        let (root, root_pos, source, mut nonstandard, guessed, vflags) = if raw.variant == u32::MAX {
            let s = &word[f.byte_range(0, raw.root_end as usize).0..f.byte_range(0, raw.root_end as usize).1];
            (ab::turkish_lowercase(s), if f.first_upper() { Pos::Proper } else { Pos::Noun }, String::new(), false, true, 0)
        } else {
            let v = raw.variant as usize;
            let e = t.v_entry[v];
            let ent = self.lex.entry(e);
            (ent.lemma.clone(), ent.pos, self.lex.source_of(e), t.v_flags[v] & VF_NONSTD != 0, false, t.v_flags[v])
        };
        let mut pieces = Vec::with_capacity(raw.steps.len() + 1);
        let (a, b) = f.byte_range(0, raw.root_end as usize);
        pieces.push(Piece {
            text: word[a..b].to_string(),
            start: offset + a,
            end: offset + b,
            kind: if guessed && raw.steps.is_empty() { PieceKind::Unknown } else { PieceKind::Root },
            morph: "ROOT",
        });
        let mut prev = raw.root_end as usize;
        let mut morphs = Vec::with_capacity(raw.steps.len());
        let mut upos = root_pos.upos();
        let mut lemma_end = 0usize;
        let mut lemma_last: Option<u8> = None;
        for s in &raw.steps {
            let (a, b) = f.byte_range(prev, s.end as usize);
            let mi = morph::info(s.morph);
            pieces.push(Piece { text: word[a..b].to_string(), start: offset + a, end: offset + b, kind: PieceKind::Suffix, morph: mi.name });
            morphs.push(mi.name);
            if let Some(u) = morph_out_upos(s.morph) {
                upos = u;
            }
            if matches!(mi.kind, Kind::Derivation | Kind::Voice) {
                lemma_end = s.end as usize;
                lemma_last = Some(s.morph);
            }
            prev = s.end as usize;
        }
        // nonstandard yüzey cezası taşıyan ek var mı?
        if raw.cost > 0 && raw.steps.iter().any(|s| s.morph == morph::REL_KI) {
            // -kü yalnız sınırlı tabanlarda; bilgi amaçlı
        }
        let lemma = if lemma_end == 0 {
            ab::turkish_lowercase(&root)
        } else {
            let mut codes: Vec<u8> = f.codes[..lemma_end].to_vec();
            // ek sonu yumuşamasını geri al (gözlüğ → gözlük)
            if let (Some(_), Some(last)) = (lemma_last, codes.last_mut()) {
                if *last == ab::GG {
                    *last = ab::K;
                } else if *last == ab::C && lemma_last == Some(morph::NOUN_GAC) {
                    *last = ab::CC;
                }
            }
            ab::to_string(&codes)
        };
        nonstandard |= false;
        Analysis {
            word: word.to_string(),
            root,
            root_pos: root_pos.tr(),
            lemma,
            upos,
            morphs,
            pieces,
            cost: raw.cost,
            prob: 0.0,
            guessed,
            nonstandard,
            source,
            flags: vflags,
            raw: raw.clone(),
        }
    }

    /// Bir sözcüğün tüm bağlamsız adayları (maliyete göre sıralı, olasılıklı).
    pub fn analyze(&self, word: &str) -> Vec<Analysis> {
        self.analyze_at(word, 0)
    }

    pub fn analyze_at(&self, word: &str, offset: usize) -> Vec<Analysis> {
        match fold(word) {
            Some(f) => {
                let raws = self.raw_candidates(&f, CANDIDATE_MARGIN, MAX_CANDIDATES * 2);
                let mut v: Vec<Analysis> = raws.iter().map(|r| self.to_analysis(word, &f, r, offset)).collect();
                dedup_analyses(&mut v);
                v.truncate(MAX_CANDIDATES);
                softmax(&mut v);
                v
            }
            None => vec![unknown_analysis(word, offset)],
        }
    }

    /// En olası bağlamsız çözüm.
    pub fn best(&self, word: &str) -> Analysis {
        match fold(word) {
            Some(f) => match self.raw_best(&f) {
                Some(r) => {
                    let mut a = self.to_analysis(word, &f, &r, 0);
                    a.prob = 1.0;
                    a
                }
                None => unknown_analysis(word, 0),
            },
            None => unknown_analysis(word, 0),
        }
    }

    /// Kesmeli birim: `Ankara'ya`, `3'te`, `TBMM'ye`.
    pub fn analyze_apostrophe(&self, text: &str, u: &Unit) -> Vec<Analysis> {
        let base = u.base.text(text);
        let apos = u.apos.unwrap();
        let suf = u.suffix.unwrap();
        let suffix = suf.text(text);
        let off = u.base.start as usize;
        // taban çözümü
        let (base_an, state, keys): (Analysis, u8, Vec<u8>) = if u.base.kind == SegKind::Number {
            let a = number_analysis(base, off);
            (a, S_NUM, vec![numbers::number_key(base)])
        } else {
            match fold(base) {
                Some(bf) => {
                    let mut keys: Vec<u8> = Vec::new();
                    // sözlükteki değişkelerin anahtarları (yabancı okunuş dahil)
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
                    let ba = self
                        .raw_candidates(&bf, CANDIDATE_MARGIN, 4)
                        .into_iter()
                        .find(|r| r.steps.is_empty())
                        .map(|r| self.to_analysis(base, &bf, &r, off))
                        .unwrap_or_else(|| {
                            let mut a = unknown_analysis(base, off);
                            a.pieces[0].kind = PieceKind::Root;
                            a
                        });
                    let state = if bf.first_upper() { S_PROPER } else { S_NOUN };
                    (ba, state, keys)
                }
                None => (unknown_analysis(base, off), S_PROPER, vec![phon::K_BACK]),
            }
        };
        let sf = match fold(suffix) {
            Some(sf) => sf,
            None => return vec![join_apostrophe(&base_an, text, apos, suf, None, None)],
        };
        let raws = self.suffix_raws(&sf.codes, state, &keys);
        let mut out: Vec<Analysis> = Vec::new();
        for r in raws.iter().take(MAX_CANDIDATES) {
            out.push(join_apostrophe(&base_an, text, apos, suf, Some(&sf), Some(r)));
        }
        if out.is_empty() {
            out.push(join_apostrophe(&base_an, text, apos, suf, None, None));
        }
        softmax(&mut out);
        out
    }

    /// Bir metni çözümler: her sözcük birimi için adaylar ve bağlamla seçilen aday.
    pub fn analyze_text(&self, text: &str, profile: Profile) -> Vec<UnitAnalysis> {
        let segs = pretok::segment(text);
        let us = units(&segs);
        let mut res: Vec<UnitAnalysis> = Vec::with_capacity(us.len());
        for (_, u) in &us {
            let start = u.start();
            let end = u.end();
            let cands = if u.apos.is_some() {
                self.analyze_apostrophe(text, u)
            } else if u.base.kind == SegKind::Number {
                vec![number_analysis(u.base.text(text), start)]
            } else {
                self.analyze_at(u.base.text(text), start)
            };
            res.push(UnitAnalysis { text: text[start..end].to_string(), start, end, chosen: 0, candidates: cands });
        }
        rank::rerank(text, &segs, &mut res, profile);
        res
    }

    /// Metnin yüzey parçaları (seçilen çözümlere göre), boşluk ve noktalama dahil.
    /// Parçaların birleşimi metnin kendisidir.
    pub fn segment_text(&self, text: &str, profile: Profile) -> Vec<Piece> {
        let ua = self.analyze_text(text, profile);
        let mut out = Vec::new();
        let mut pos = 0usize;
        let segs = pretok::segment(text);
        let mut si = 0usize;
        for u in &ua {
            // aradaki bölütler (boşluk, noktalama …)
            while si < segs.len() && (segs[si].start as usize) < u.start {
                let s = segs[si];
                if s.start as usize >= pos {
                    out.push(Piece {
                        text: s.text(text).to_string(),
                        start: s.start as usize,
                        end: s.end as usize,
                        kind: PieceKind::Unknown,
                        morph: seg_label(s.kind),
                    });
                }
                si += 1;
            }
            if let Some(b) = u.best() {
                out.extend(b.pieces.iter().cloned());
            }
            pos = u.end;
            while si < segs.len() && (segs[si].start as usize) < u.end {
                si += 1;
            }
        }
        while si < segs.len() {
            let s = segs[si];
            out.push(Piece { text: s.text(text).to_string(), start: s.start as usize, end: s.end as usize, kind: PieceKind::Unknown, morph: seg_label(s.kind) });
            si += 1;
        }
        out
    }
}

impl Analyzer {
    /// Biçimbilimsel üretim: kök + ek işlevleri → yazılı yüzey(ler).
    ///
    /// `generate("kitap", &["PL", "P1SG", "ABL"])` → `["kitaplarımdan"]`.
    /// Ses uyumu, ünsüz benzeşmesi, kök değişkeleri ve bağlantı sesleri
    /// çözümlemede kullanılan tabloların aynısıyla uygulanır; bu nedenle her
    /// üretilen biçim çözümleyiciyle geri çözülebilir.
    pub fn generate(&self, lemma: &str, morphs: &[&str]) -> Vec<String> {
        let ids: Option<Vec<u8>> = morphs.iter().map(|m| morph::by_name(m)).collect();
        let Some(ids) = ids else { return Vec::new() };
        let Some(codes) = ab::encode_str(&ab::turkish_lowercase(lemma)) else { return Vec::new() };
        let t = &self.tables;
        // aynı sözlük girdisinin tüm değişkeleri
        let entries: Vec<u32> = match t.variants_exact(&codes) {
            Some(r) => r.map(|v| t.v_entry[v]).collect(),
            None => return Vec::new(),
        };
        let mut out: Vec<String> = Vec::new();
        for (vi, var) in self.lex.variants.iter().enumerate() {
            if !entries.contains(&var.entry) {
                continue;
            }
            let _ = vi;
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

pub fn seg_label(k: SegKind) -> &'static str {
    match k {
        SegKind::Word => "WORD",
        SegKind::Suffix => "SUFFIX",
        SegKind::Apostrophe => "APOS",
        SegKind::Number => "NUM",
        SegKind::Space => "SPACE",
        SegKind::Whitespace => "WS",
        SegKind::Punct => "PUNCT",
        SegKind::Url => "URL",
        SegKind::Email => "EMAIL",
        SegKind::Mention => "MENTION",
        SegKind::Symbol => "SYM",
    }
}

fn unknown_analysis(word: &str, offset: usize) -> Analysis {
    Analysis {
        word: word.to_string(),
        root: word.to_string(),
        root_pos: "bilinmeyen",
        lemma: word.to_string(),
        upos: "X",
        morphs: vec![],
        pieces: vec![Piece { text: word.to_string(), start: offset, end: offset + word.len(), kind: PieceKind::Unknown, morph: "ROOT" }],
        cost: GUESS_COST * 2,
        prob: 1.0,
        guessed: true,
        nonstandard: false,
        source: String::new(),
        flags: 0,
        raw: Raw { variant: u32::MAX, root_end: 0, steps: Default::default(), cost: GUESS_COST * 2 },
    }
}

fn number_analysis(num: &str, offset: usize) -> Analysis {
    Analysis {
        word: num.to_string(),
        root: num.to_string(),
        root_pos: "sayı",
        lemma: num.to_string(),
        upos: "NUM",
        morphs: vec![],
        pieces: vec![Piece { text: num.to_string(), start: offset, end: offset + num.len(), kind: PieceKind::Number, morph: "ROOT" }],
        cost: 0,
        prob: 1.0,
        guessed: false,
        nonstandard: false,
        source: format!("okunuş:{}", numbers::last_word_of_number(num)),
        flags: 0,
        raw: Raw { variant: u32::MAX, root_end: 0, steps: Default::default(), cost: 0 },
    }
}

fn join_apostrophe(base: &Analysis, text: &str, apos: Segment, suf: Segment, sf: Option<&Folded>, raw: Option<&Raw>) -> Analysis {
    let mut a = base.clone();
    let full_start = base.pieces.first().map(|p| p.start).unwrap_or(apos.start as usize);
    a.word = text[full_start..suf.end as usize].to_string();
    a.pieces.push(Piece {
        text: apos.text(text).to_string(),
        start: apos.start as usize,
        end: apos.end as usize,
        kind: PieceKind::Apostrophe,
        morph: "APOS",
    });
    let suffix = suf.text(text);
    match (sf, raw) {
        (Some(f), Some(r)) => {
            let mut prev = 0usize;
            for s in &r.steps {
                let (x, y) = f.byte_range(prev, s.end as usize);
                let name = morph::info(s.morph).name;
                a.pieces.push(Piece {
                    text: suffix[x..y].to_string(),
                    start: suf.start as usize + x,
                    end: suf.start as usize + y,
                    kind: PieceKind::Suffix,
                    morph: name,
                });
                a.morphs.push(name);
                if let Some(u) = morph_out_upos(s.morph) {
                    a.upos = u;
                }
                prev = s.end as usize;
            }
            a.cost += r.cost;
        }
        _ => {
            a.pieces.push(Piece {
                text: suffix.to_string(),
                start: suf.start as usize,
                end: suf.end as usize,
                kind: PieceKind::Unknown,
                morph: "SUFFIX?",
            });
            a.cost += GUESS_COST;
            a.guessed = true;
        }
    }
    a
}

/// Aynı yüzey bölümleme + işlev dizisi + kök türü olan adayları birleştirir.
fn dedup_analyses(v: &mut Vec<Analysis>) {
    let mut seen = rustc_hash::FxHashSet::default();
    v.retain(|a| seen.insert((a.root.clone(), a.root_pos, a.segmentation(), a.morph_string())));
}

/// Maliyetlerden olasılık (sıcaklık 100 maliyet birimi = 1 nat).
pub fn softmax(v: &mut [Analysis]) {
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
        let a = an().best("Gözlükçülerimizden");
        assert_eq!(a.segmentation(), "Göz+lük+çü+ler+imiz+den");
        assert_eq!(a.root, "göz");
        assert_eq!(a.lemma, "gözlükçü");
        assert_eq!(a.morphs, vec!["NESS", "AGENT_CI", "PL", "P1PL", "ABL"]);
        assert_eq!(a.pieces[1].start, 4); // "Göz" 4 bayt
    }

    #[test]
    fn lemma_unsoftens() {
        let a = an().best("gözlüğüm");
        assert_eq!(a.lemma, "gözlük");
        assert_eq!(a.segmentation(), "göz+lüğ+üm");
    }

    #[test]
    fn apostrophe_units() {
        let text = "Ankara’ya, TBMM'ye ve 2024'te 6'ya";
        let ua = an().analyze_text(text, Profile::Document);
        let segs: Vec<String> = ua.iter().map(|u| u.best().unwrap().segmentation()).collect();
        assert_eq!(segs[0], "Ankara+’+ya");
        assert_eq!(segs[1], "TBMM+'+ye");
        assert_eq!(segs[3], "2024+'+te");
        assert_eq!(segs[4], "6+'+ya");
        assert_eq!(ua[0].best().unwrap().morphs, vec!["DAT"]);
    }

    #[test]
    fn unknown_word_guess() {
        let a = an().best("lunatekten");
        assert!(a.guessed);
        assert_eq!(a.segmentation(), "lunatek+ten");
    }

    #[test]
    fn segment_text_is_lossless() {
        let text = "Evlerimizden   çıktık… 3'te “Kitabı” aldım 🧑‍💻!";
        let pieces = an().segment_text(text, Profile::Causal);
        let joined: String = pieces.iter().map(|p| p.text.as_str()).collect();
        assert_eq!(joined, text);
    }
}
