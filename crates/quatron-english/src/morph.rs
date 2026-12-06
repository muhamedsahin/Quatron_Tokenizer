//! Çekim ve türetim çözümlemesi (`en-morph-v1`).
//!
//! **Sert BPE sınırları** yalnız güvenilir çekim çözümlemelerinden gelir: `-s/-es/-ies`,
//! `-ed/-ied` (ikizleme ve `e` ile), `-ing` (`e` düşmesi, ikizleme, `ie → y`) ve el yapımı sıfat
//! listesindeki `-er/-est`. Yeniden kurulan lemma kök sözlüğünde (el yapımı açık sınıf + sözlüğe
//! gömülü derlem kökleri) olmalı, en az bir ünlü içermeli ve muafiyet listesinde olmamalıdır.
//! Sınır kökü görünür tutar:
//!
//! | yüzey | bölüm | lemma |
//! |---|---|---|
//! | `playing` | `play·ing` | play |
//! | `making` | `mak·ing` | make (`E_DROP`) |
//! | `running` | `run·ning` | run (`DOUBLED`) |
//! | `stopped` | `stop·ped` | stop (`DOUBLED`) |
//! | `liked` | `like·d` | like (`E_DROP`: e görünür) |
//! | `studied` | `stud·ied` | study (`Y_TO_I`) |
//! | `boxes` | `box·es` | box |
//! | `bigger` | `big·ger` | big |
//!
//! Düzensiz biçimler (`went`, `children`) sınır almaz: kök yüzeyde ayrı değildir.
//! Türetim (`re·play`, `kind·ness`) yalnız çözümleme ve görüntülemede kullanılır; BPE'yi bölmez.

use crate::lexicon::{cls, lexicon};
use crate::registry::morph as mf;

pub const MORPH_RULES: &str = "en-morph-v2: s/es(+e form wins only if direct base)/ies, ed/ied and ing share order: bare stem first (+e if CVC), then doubling, then +e; ie->y; er/est(adj list); lemma>=3 (2 if hand lexicon), vowel, exceptions; deriv-v4(analysis only): roots are hand-lexicon words or corpus stems >=4 letters; prefix accepted if rest (>=4 after 2-letter prefix) or its derivational root is such a root, blocked if prefix+1 letter is a base unless productive prefix + hand verb; suffixes ness/iness>y/ment/ful/iful>y/less/able(+e)/ly/ily>y(hand adj root)/ity/ize/ization>ize/ation(+e)/ship/hood/ism/ist/er(+e)(hand verb root)";

/// En uzun çözümlenen sözcük gövdesi (bayt).
pub const MAX_WORD: usize = 48;

/// Çekim eki.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Suffix {
    S,
    Ed,
    Ing,
    Er,
    Est,
}

/// Çekim çözümlemesi.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Infl {
    pub lemma: String,
    pub suffix: Suffix,
    /// `E_DROP` / `DOUBLED` / `Y_TO_I` bayrakları.
    pub flags: u8,
    /// Gövde içi sınır (kök | ek).
    pub cut: usize,
}

#[inline]
fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn has_vowel(s: &[u8]) -> bool {
    s.iter().any(|&b| is_vowel(b))
}

/// Son iki harf aynı ünsüz mü (`nn`, `pp`)?
fn doubled(s: &[u8]) -> bool {
    let n = s.len();
    n >= 3 && s[n - 1] == s[n - 2] && !is_vowel(s[n - 1]) && !matches!(s[n - 1], b'w' | b'x')
}

/// Ünsüz-ünlü-ünsüz sonu (`hop`, `cod`): `e` ile biten lemma adayı tercih edilir.
pub(crate) fn cvc(s: &[u8]) -> bool {
    let n = s.len();
    n >= 3 && !is_vowel(s[n - 1]) && !matches!(s[n - 1], b'w' | b'x' | b'y') && is_vowel(s[n - 2]) && !is_vowel(s[n - 3])
}

/// Kök denetimi: lemma açık sınıfta (el yapımı) ya da `extra` derlem kökü; kapalı sınıf değil.
pub struct StemCheck<'a> {
    pub extra: &'a dyn Fn(&[u8]) -> bool,
}

/// Kök denetiminde kabul edilen türetim önekleri (`replay` = `re` + `play`).
const STEM_PREFIXES: &[&str] = &["under", "over", "dis", "mis", "out", "pre", "un", "re"];

impl StemCheck<'_> {
    /// Kök mü? Doğrudan ya da bilinen önek + kök (`re·play`, `un·lock`).
    pub fn ok(&self, lemma: &[u8]) -> bool {
        self.base(lemma) || STEM_PREFIXES.iter().any(|p| lemma.strip_prefix(p.as_bytes()).is_some_and(|r| r.len() >= 3 && self.base(r)))
    }
    fn base(&self, lemma: &[u8]) -> bool {
        if lemma.len() < 2 || !has_vowel(lemma) {
            return false;
        }
        let Ok(s) = std::str::from_utf8(lemma) else { return false };
        let lx = lexicon();
        if lx.class_of(s) != 0 {
            return true;
        }
        lemma.len() >= 3 && !lx.is_function_word(s) && (self.extra)(lemma)
    }
    /// Türetim kökü: el sözlüğünde ya da en az 4 harflik derlem kökü. Büyük derlem listesinde
    /// `est`, `mit`, `unt` gibi gürültü kökleri bulunur; `inter·est`, `sub·mit`, `co·unt·er` olmamalı.
    fn strong(&self, lemma: &[u8]) -> bool {
        let hand = std::str::from_utf8(lemma).is_ok_and(|s| lexicon().class_of(s) != 0);
        hand || (lemma.len() >= 4 && self.base(lemma))
    }
    /// [`Self::ok`]'un türetim karşılığı: güçlü kök ya da bilinen önek + güçlü kök (`unhappy`).
    fn strong_ok(&self, lemma: &[u8]) -> bool {
        self.strong(lemma) || STEM_PREFIXES.iter().any(|p| lemma.strip_prefix(p.as_bytes()).is_some_and(|r| r.len() >= 3 && self.strong(r)))
    }
    fn verb(&self, lemma: &[u8]) -> bool {
        std::str::from_utf8(lemma).map(|s| lexicon().class_of(s) & cls::V != 0).unwrap_or(false)
    }
    fn adj(&self, lemma: &[u8]) -> bool {
        std::str::from_utf8(lemma).map(|s| lexicon().class_of(s) & cls::A != 0).unwrap_or(false)
    }
}

fn mk(lemma: &[u8], suffix: Suffix, flags: u8, cut: usize) -> Option<Infl> {
    Some(Infl { lemma: String::from_utf8_lossy(lemma).into_owned(), suffix, flags, cut })
}

/// Küçük harfli ASCII gövdenin çekim çözümlemesi (yoksa `None`).
pub fn inflect(w: &[u8], st: &StemCheck<'_>) -> Option<Infl> {
    let n = w.len();
    if !(4..=MAX_WORD).contains(&n) || !w.iter().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let lx = lexicon();
    let s = std::str::from_utf8(w).ok()?;
    if lx.no_inflect.contains(s)
        || lx.is_function_word(s)
        || lx.irr_verb.contains_key(s)
        || lx.irr_noun.contains_key(s)
        || lx.irr_degree.contains_key(s)
    {
        return None;
    }
    let ok = |l: &[u8]| st.ok(l);
    let mut buf = Vec::with_capacity(n + 2);
    let mut with = |a: &[u8], b: &[u8]| -> Vec<u8> {
        buf.clear();
        buf.extend_from_slice(a);
        buf.extend_from_slice(b);
        buf.clone()
    };
    if let Some(stem) = w.strip_suffix(b"ing") {
        // ie → y: dying, lying
        if stem.last() == Some(&b'y') && stem.len() >= 2 {
            let l = with(&stem[..stem.len() - 1], b"ie");
            if ok(&l) && !ok(stem) {
                return mk(&l, Suffix::Ing, mf::Y_TO_I, stem.len());
            }
        }
        let e = with(stem, b"e");
        if ok(stem) {
            if cvc(stem) && ok(&e) {
                return mk(&e, Suffix::Ing, mf::E_DROP, stem.len());
            }
            return mk(stem, Suffix::Ing, 0, stem.len());
        }
        // çift ünsüz e'li biçimden önce: `programm·ing` → `program` (`programme` değil)
        if doubled(stem) && ok(&stem[..stem.len() - 1]) {
            return mk(&stem[..stem.len() - 1], Suffix::Ing, mf::DOUBLED, stem.len() - 1);
        }
        if ok(&e) && !stem.ends_with(b"e") {
            return mk(&e, Suffix::Ing, mf::E_DROP, stem.len());
        }
        return None;
    }
    if let Some(stem) = w.strip_suffix(b"ed") {
        if let Some(r) = w.strip_suffix(b"ied") {
            let l = with(r, b"y");
            if n >= 5 && ok(&l) {
                return mk(&l, Suffix::Ed, mf::Y_TO_I, r.len());
            }
        }
        // `-ing` ile aynı sıra: düz gövde önce; ünsüz-ünlü-ünsüz sonunda e'li lemma (`hop·ed` → `hope`).
        // Böylece seyrek e'li biçimler (`calle`, `re`+`ache`) sık gövdeyi (`call`, `reach`) gölgelemez.
        let e = &w[..n - 1];
        if ok(stem) {
            if cvc(stem) && ok(e) {
                return mk(e, Suffix::Ed, mf::E_DROP, n - 1);
            }
            return mk(stem, Suffix::Ed, 0, stem.len());
        }
        // çift ünsüz e'li biçimden önce: `stepp·ed` → `step` (`steppe` değil)
        if doubled(stem) && ok(&stem[..stem.len() - 1]) {
            return mk(&stem[..stem.len() - 1], Suffix::Ed, mf::DOUBLED, stem.len() - 1);
        }
        if ok(e) {
            return mk(e, Suffix::Ed, mf::E_DROP, n - 1);
        }
        return None;
    }
    if w.ends_with(b"est") || w.ends_with(b"er") {
        let (suf, k) = if w.ends_with(b"est") { (Suffix::Est, 3) } else { (Suffix::Er, 2) };
        let stem = &w[..n - k];
        // y → i: happier, happiest
        if stem.last() == Some(&b'i') {
            let l = with(&stem[..stem.len() - 1], b"y");
            if st.adj(&l) {
                return mk(&l, suf, mf::Y_TO_I, stem.len() - 1);
            }
        }
        let e = &w[..n - k + 1];
        if e.last() == Some(&b'e') && st.adj(e) {
            return mk(e, suf, mf::E_DROP, n - k + 1);
        }
        if st.adj(stem) {
            return mk(stem, suf, 0, stem.len());
        }
        if doubled(stem) && st.adj(&stem[..stem.len() - 1]) {
            return mk(&stem[..stem.len() - 1], suf, mf::DOUBLED, stem.len() - 1);
        }
        return None;
    }
    if w.ends_with(b"s") && !w.ends_with(b"ss") && !w.ends_with(b"us") && !w.ends_with(b"is") {
        if let Some(r) = w.strip_suffix(b"ies") {
            let l = with(r, b"y");
            if n >= 5 && ok(&l) && !ok(&w[..n - 1]) {
                return mk(&l, Suffix::S, mf::Y_TO_I, r.len());
            }
        }
        if let Some(r) = w.strip_suffix(b"es") {
            let sib = r.ends_with(b"s")
                || r.ends_with(b"x")
                || r.ends_with(b"z")
                || r.ends_with(b"ch")
                || r.ends_with(b"sh")
                || r.ends_with(b"o");
            // e'li biçim yalnız doğrudan kökse öncelikli (`horse·s`); önek birleşimi (`re`+`ache`) sayılmaz
            if sib && ok(r) && !st.base(&w[..n - 1]) {
                return mk(r, Suffix::S, 0, r.len());
            }
        }
        let l = &w[..n - 1];
        if ok(l) {
            return mk(l, Suffix::S, 0, n - 1);
        }
    }
    None
}

/// Türetim önekleri (yalnız çözümleme/görüntüleme).
const PREFIXES: &[&str] = &[
    "counter", "under", "inter", "over", "anti", "auto", "post", "semi", "dis", "mis", "non", "out", "pre", "sub", "un", "re", "de", "co",
];
/// Türetim sonekleri: `(ek, lemma için geri eklenecek)`.
const SUFFIXES: &[(&str, &str)] = &[
    ("ness", ""),
    ("iness", "y"),
    ("ment", ""),
    ("ful", ""),
    ("iful", "y"),
    ("less", ""),
    ("able", ""),
    ("able", "e"),
    ("ly", ""),
    ("ily", "y"),
    ("ity", ""),
    ("ize", ""),
    ("ization", "ize"),
    ("ation", "e"),
    ("ation", ""),
    ("ship", ""),
    ("hood", ""),
    ("ism", ""),
    ("ist", ""),
    ("er", ""),
    ("er", "e"),
];

/// Kısa ve çok anlamlı türetim ekleri için el sözlüğü kapısı. Büyük derlem kök listesinde `numb`,
/// `moth`, `prop`, `rep` gibi kökler bulunur; `number`, `mother`, `proper`, `reply` bölünmemeli.
/// * `-er`: kök el sözlüğünde fiil (`work·er`, `play·er`, `writ·er`).
/// * `-ly` / `-ily`: kök el sözlüğünde sıfat (`quick·ly`, `happ·ily`).
fn deriv_gate(suf: &str, root: &[u8]) -> bool {
    let lx = lexicon();
    let class = |w: &[u8]| std::str::from_utf8(w).map(|s| lx.class_of(s)).unwrap_or(0);
    match suf {
        "er" => class(root) & cls::V != 0,
        "ly" | "ily" => class(root) & cls::A != 0,
        _ => true,
    }
}

/// Türetim çözümlemesi: `(önek uzunluğu, kök sonu)` — gövde içi bayt konumları.
/// `re·play·ing` için `prefix = 2`; `kind·ness` için `suffix_at = Some(4)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Deriv {
    pub prefix: usize,
    pub suffix_at: Option<usize>,
}

/// Lemma (çekim eki atılmış gövde) üzerinde türetim arar.
pub fn derive(lemma: &[u8], st: &StemCheck<'_>) -> Deriv {
    let mut d = Deriv::default();
    if lemma.len() < 5 || !lemma.iter().all(|b| b.is_ascii_lowercase()) {
        return d;
    }
    // sonek: tüm lemma üzerinde (kök önekli olabilir: `unhapp·iness` → `unhappy`)
    let mut sfx: Option<(usize, Vec<u8>)> = None;
    for &(suf, back) in SUFFIXES {
        if let Some(r) = lemma.strip_suffix(suf.as_bytes()) {
            if r.len() < 3 {
                continue;
            }
            let mut root = r.to_vec();
            root.extend_from_slice(back.as_bytes());
            if st.strong_ok(&root) && deriv_gate(suf, &root) {
                sfx = Some((r.len(), root));
                break;
            }
        }
    }
    // önek: kalan gövde ya da onun türetim kökü taban olmalı (`un·happiness` ← `happy`)
    for p in PREFIXES {
        let n = p.len();
        if let Some(rest) = lemma.strip_prefix(p.as_bytes()) {
            // iki harfli önekler (`re`, `un`, `co`, `de`) en az 4 harflik gövde ister (`co·ver` değil)
            if rest.len() < if n == 2 { 4 } else { 3 } {
                continue;
            }
            // önek + bir harf kendisi kökse (`rep`, `des`, `det`) sözcük önekli sayılmaz: `report`,
            // `design`, `detail`. İstisna: üretken önek + el sözlüğü fiili (`re·play`, `mis·read`).
            let productive = STEM_PREFIXES.contains(p) && st.verb(rest);
            if st.base(&lemma[..n + 1]) && !productive {
                continue;
            }
            let via_root = sfx.as_ref().is_some_and(|(at, root)| *at > n + 2 && root.len() > n + 2 && st.strong(&root[n..]));
            if st.strong(rest) || via_root {
                d.prefix = n;
                break;
            }
        }
    }
    d.suffix_at = sfx.map(|(at, _)| at).filter(|&at| at > d.prefix);
    d
}

/// Sözcük parçası için BPE sınırı: gövde (`body`, önek sonrası) içindeki kök|ek konumu.
/// Yalnız ASCII harfli, [`MAX_WORD`] baytı aşmayan gövdeler; büyük/küçük harf duyarsız.
pub fn boundary(body: &[u8], st: &StemCheck<'_>) -> Option<usize> {
    let n = body.len();
    if !(4..=MAX_WORD).contains(&n) {
        return None;
    }
    let mut low = [0u8; MAX_WORD];
    for (i, &b) in body.iter().enumerate() {
        if !b.is_ascii_alphabetic() {
            return None;
        }
        low[i] = b.to_ascii_lowercase();
    }
    let r = inflect(&low[..n], st)?;
    (r.cut > 0 && r.cut < n).then_some(r.cut)
}

/// Görüntüleme: `re · play · ing` biçiminde morfem dizisi.
pub fn morphemes(word: &str, st: &StemCheck<'_>) -> Vec<String> {
    let low = word.to_ascii_lowercase();
    let w = low.as_bytes();
    let (stem_end, tail) = match inflect(w, st) {
        Some(r) => (r.cut, &word[r.cut..]),
        None => (w.len(), ""),
    };
    let stem_low = match inflect(w, st) {
        Some(r) => r.lemma,
        None => low.clone(),
    };
    let d = derive(stem_low.as_bytes(), st);
    let mut out = Vec::new();
    let mut at = 0;
    if d.prefix > 0 && d.prefix < stem_end {
        out.push(word[..d.prefix].to_string());
        at = d.prefix;
    }
    match d.suffix_at {
        Some(s) if s > at && s < stem_end => {
            out.push(word[at..s].to_string());
            out.push(word[s..stem_end].to_string());
        }
        _ => out.push(word[at..stem_end].to_string()),
    }
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st() -> StemCheck<'static> {
        static EXTRA: fn(&[u8]) -> bool = |l: &[u8]| matches!(l, b"debug" | b"tokenize" | b"str");
        StemCheck { extra: &EXTRA }
    }

    fn cut(w: &str) -> Option<String> {
        let s = st();
        boundary(w.as_bytes(), &s).map(|c| format!("{}·{}", &w[..c], &w[c..]))
    }

    #[test]
    fn inflection_boundaries_keep_root_visible() {
        let cases = [
            ("playing", "play·ing"),
            ("making", "mak·ing"),
            ("running", "run·ning"),
            ("stopped", "stop·ped"),
            ("liked", "like·d"),
            ("studied", "stud·ied"),
            ("cities", "cit·ies"),
            ("boxes", "box·es"),
            ("goes", "go·es"),
            ("going", "go·ing"),
            ("records", "record·s"),
            ("bigger", "big·ger"),
            ("largest", "large·st"),
            ("happier", "happ·ier"),
            ("Working", "Work·ing"),
            ("PLAYED", "PLAY·ED"),
            ("debugging", "debug·ging"),
            ("dying", "dy·ing"),
            ("hoped", "hope·d"),
            ("shopping", "shop·ping"),
            ("replaying", "replay·ing"),
            ("filled", "fill·ed"),
        ];
        for (w, want) in cases {
            assert_eq!(cut(w).as_deref(), Some(want), "{w}");
        }
        for w in [
            "news", "string", "evening", "thing", "bed", "need", "this", "always", "status", "class", "went", "children", "being", "does",
            "never", "computer", "user",
        ] {
            assert_eq!(cut(w), None, "{w} ekli değil");
        }
    }

    #[test]
    fn lemmas_and_flags() {
        let s = st();
        let r = inflect(b"hoping", &s).unwrap();
        assert_eq!((r.lemma.as_str(), r.flags), ("hope", mf::E_DROP));
        let r = inflect(b"studies", &s).unwrap();
        assert_eq!((r.lemma.as_str(), r.suffix), ("study", Suffix::S));
        let r = inflect(b"stopped", &s).unwrap();
        assert_eq!((r.lemma.as_str(), r.flags), ("stop", mf::DOUBLED));
    }

    #[test]
    fn derivation_display() {
        let s = st();
        assert_eq!(morphemes("replaying", &s), ["re", "play", "ing"]);
        assert_eq!(morphemes("kindness", &s), ["kind", "ness"]);
        assert_eq!(morphemes("workers", &s), ["work", "er", "s"]);
        assert_eq!(morphemes("dog", &s), ["dog"]);
    }
}
