//! Ek (biçimbirim) envanteri ve yüzey gerçekleştirme.
//!
//! Her ek bir soyut şema ile tanımlanır (`(y)AcAK`, `DAn`, `lIK` …). Şema dili:
//!
//! | simge | anlam |
//! |---|---|
//! | `A` | iki yönlü ünlü: a / e |
//! | `I` | dört yönlü ünlü: ı / i / u / ü |
//! | `D` | d / t (sert ünsüzden sonra t) |
//! | `C` | c / ç |
//! | `G` | g / k |
//! | `K` | ek sonu k: ünlüyle başlayan ekten önce ğ olur (yumuşama) |
//! | `J` | ek sonu ç: ünlüyle başlayan ekten önce c olur |
//! | `(y)` `(n)` `(s)` `(ş)` | yalnız ünlüyle biten gövdeden sonra görülen bağlantı sesi |
//! | `(I)` | yalnız ünsüzle biten gövdeden sonra görülen ünlü |
//!
//! Plan dosyalarındaki politikalar uygulanır: bağlantı sesi sağdaki ekin
//! yüzeyindedir (`araba+yı`, `ev+i+nde`), şimdiki zamanda olumsuzluk `m`
//! (`bak+m+ıyor`), ek sonu yumuşaması ekin kendi parçasındadır
//! (`yaz+acağ+ım`, `gel+diğ+im`).

use crate::alphabet::{self as ab};
use crate::phon::{self, Harmony, K_BACK, K_PN, K_ROUND, K_SPEC, K_VEND, K_VLESS};
use smallvec::SmallVec;

/// Sonraki parçanın ilk sesi için izin bitleri.
pub const NX_V: u8 = 1; // ünlü
pub const NX_Y: u8 = 2; // y
pub const NX_C: u8 = 4; // diğer ünsüz
pub const NX_E: u8 = 8; // sözcük sonu
pub const NX_ANY: u8 = 15;
pub const NX_NOT_V: u8 = NX_Y | NX_C | NX_E;

/// Ek grupları (bit maskesi).
pub const G_PROG: u8 = 1;
pub const G_DAT: u8 = 2;
pub const G_VOICE: u8 = 4;

/// Ek türü.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Kök yer tutucusu.
    Root,
    /// Ad çekimi (sayı, iyelik, durum, ilgi).
    Nominal,
    /// Ek-fiil ve kişi.
    Predicate,
    /// Çatı.
    Voice,
    /// Fiil çekimi (olumsuzluk, yeterlik, zaman/kip, emir).
    Verbal,
    /// Fiilimsi (eylem adı, sıfat-fiil, zarf-fiil).
    NonFinite,
    /// Yapım (türetim).
    Derivation,
}

/// Ek-özel gerçekleştirme kuralı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Şablonlardan düz gerçekleştirme.
    Plain,
    /// Geniş zaman sınıfına göre (Ar/Ir/r).
    Aorist,
    /// Ettirgen sınıfına göre (DIr/t/Ir/Ar/It).
    Causative,
    /// Edilgen sınıfına göre (Il/In/n).
    Passive,
    /// Olumsuzluk: `mA`, şimdiki zamandan önce `m`.
    Negative,
    /// Addan fiil -lA: şimdiki zamandan önce daralmış `lI`.
    VerbLa,
    /// -ki / sınırlı -kü.
    Ki,
}

/// Bir ekin sabit bilgileri.
#[derive(Clone, Copy, Debug)]
pub struct MorphInfo {
    pub name: &'static str,
    pub kind: Kind,
    /// Varsayılan şablonlar.
    pub tpl: &'static [&'static str],
    /// Zamir n'si etkinken (K_PN) kullanılacak şablonlar (boşsa varsayılan).
    pub tpl_pn: &'static [&'static str],
    /// `su` sınıfı şablonları.
    pub tpl_su: &'static [&'static str],
    /// `ben/biz` tamlayan şablonları.
    pub tpl_genm: &'static [&'static str],
    /// `o/bu/şu` şablonları.
    pub tpl_pron: &'static [&'static str],
    pub rule: Rule,
    /// Grup üyeliği.
    pub groups: u8,
    /// Sonuç bir fiil gövdesi mi (çatı, yeterlik, -lA, -lAş …)?
    pub verb_out: bool,
    /// Sonrasında zamir n'si etkinleşir mi (P3SG, P3PL, -ki …)?
    pub sets_pn: bool,
    /// Kısa Türkçe açıklama.
    pub desc: &'static str,
}

const E: &[&str] = &[];

const fn m(name: &'static str, kind: Kind, tpl: &'static [&'static str], desc: &'static str) -> MorphInfo {
    MorphInfo {
        name,
        kind,
        tpl,
        tpl_pn: E,
        tpl_su: E,
        tpl_genm: E,
        tpl_pron: E,
        rule: Rule::Plain,
        groups: 0,
        verb_out: false,
        sets_pn: false,
        desc,
    }
}

const fn pn(mut x: MorphInfo, t: &'static [&'static str]) -> MorphInfo {
    x.tpl_pn = t;
    x
}
const fn su(mut x: MorphInfo, t: &'static [&'static str]) -> MorphInfo {
    x.tpl_su = t;
    x
}
const fn genm(mut x: MorphInfo, t: &'static [&'static str]) -> MorphInfo {
    x.tpl_genm = t;
    x
}
const fn pron(mut x: MorphInfo, t: &'static [&'static str]) -> MorphInfo {
    x.tpl_pron = t;
    x
}
const fn rule(mut x: MorphInfo, r: Rule) -> MorphInfo {
    x.rule = r;
    x
}
const fn grp(mut x: MorphInfo, g: u8) -> MorphInfo {
    x.groups = g;
    x
}
const fn vout(mut x: MorphInfo) -> MorphInfo {
    x.verb_out = true;
    x
}
const fn setpn(mut x: MorphInfo) -> MorphInfo {
    x.sets_pn = true;
    x
}

macro_rules! morphs {
    ($( $id:ident = $val:expr ),* $(,)?) => {
        $( pub const $id: u8 = $val; )*
    };
}

morphs! {
    ROOT = 0,
    PL = 1, P1SG = 2, P2SG = 3, P3SG = 4, P1PL = 5, P2PL = 6, P3PL = 7,
    ACC = 8, DAT = 9, LOC = 10, ABL = 11, GEN = 12, INS = 13, EQU = 14,
    REL_KI = 15, KIN_GIL = 16, CMPD = 17,
    COP_PAST = 18, COP_EVID = 19, COP_COND = 20, COP_KEN = 21, COP_DIR = 22,
    AGR1SG_A = 23, AGR2SG_A = 24, AGR1PL_A = 25, AGR2PL_A = 26, AGR3PL = 27,
    AGR1SG_B = 28, AGR2SG_B = 29, AGR1PL_B = 30, AGR2PL_B = 31, OPT1PL = 32, NEG_AOR1SG = 33,
    PASS = 34, REFL = 35, RECIP = 36, CAUS = 37,
    NEG = 38, ABLE = 39, INABIL = 40, HASTE = 41, CONT_DUR = 42, CONT_KAL = 43, CONT_GEL = 44, NEAR = 45,
    PAST = 46, EVID = 47, PROG = 48, PROG_MAKTA = 49, FUT = 50, AOR = 51, AOR_NEG = 52,
    NEC = 53, COND = 54, OPT = 55, IMP2PL = 56, IMP3SG = 57, IMP3PL = 58,
    INF_MAK = 59, VN_MA = 60, VN_IS = 61, PT_AN = 62, NMLZ_DIK = 63, PT_FUT = 64, PT_MIS = 65,
    PT_AOR = 66, PT_NEG_AOR = 67,
    CV_IP = 68, CV_ARAK = 69, CV_INCA = 70, CV_MADAN = 71, CV_ALI = 72, CV_DIKCA = 73,
    CV_MAKSIZIN = 74, CV_A = 75, CV_ASIYA = 76, PT_ASI = 77, APPROX_CASI = 78,
    AGENT_CI = 79, WITH_LI = 80, WITHOUT = 81, NESS = 82, DIM_CIK = 83, DIM_CAGIZ = 84,
    LANG_CA = 85, DEG_CA = 86, SIM_MSI = 87, SIM_MTRAK = 88, FELLOW_DAS = 89, REL_SAL = 90,
    VERB_LA = 91, BECOME = 92, ACQUIRE = 93, TIME_LEYIN = 94, TIME_LARI = 95,
    ORD = 96, DIST = 97, GROUP_IZ = 98, TOOL_ACAK = 99,
    NOUN_GI = 100, NOUN_GIN = 101, NOUN_IK = 102, NOUN_IM = 103, NOUN_ICI = 104,
    NOUN_GAC = 105, NOUN_TI = 106, DEVER_GAN = 107,
}

/// Toplam ek sayısı (ROOT dahil).
pub const NUM_MORPHS: usize = 108;

use Kind::*;

/// Ek tablosu; indeks = ek kimliği.
pub static MORPHS: [MorphInfo; NUM_MORPHS] = [
    m("ROOT", Root, E, "kök"),
    pron(m("PL", Nominal, &["lAr"], "çokluk"), &["nlAr"]),
    su(m("P1SG", Nominal, &["(I)m"], "1. tekil iyelik"), &["yIm"]),
    su(m("P2SG", Nominal, &["(I)n"], "2. tekil iyelik"), &["yIn"]),
    setpn(su(m("P3SG", Nominal, &["(s)I"], "3. tekil iyelik"), &["yI"])),
    su(m("P1PL", Nominal, &["(I)mIz"], "1. çoğul iyelik"), &["yImIz"]),
    su(m("P2PL", Nominal, &["(I)nIz"], "2. çoğul iyelik"), &["yInIz"]),
    setpn(m("P3PL", Nominal, &["lArI"], "3. çoğul iyelik")),
    pn(m("ACC", Nominal, &["(y)I"], "belirtme durumu"), &["nI"]),
    grp(pn(m("DAT", Nominal, &["(y)A"], "yönelme durumu"), &["nA"]), G_DAT),
    pn(m("LOC", Nominal, &["DA"], "bulunma durumu"), &["nDA"]),
    pn(m("ABL", Nominal, &["DAn"], "ayrılma durumu"), &["nDAn"]),
    genm(su(m("GEN", Nominal, &["(n)In"], "tamlayan durumu"), &["yIn"]), &["Im"]),
    m("INS", Nominal, &["(y)lA"], "vasıta durumu"),
    pn(m("EQU", Nominal, &["CA"], "eşitlik"), &["nCA"]),
    setpn(rule(m("REL_KI", Nominal, &["ki"], "ilgi -ki"), Rule::Ki)),
    m("KIN_GIL", Derivation, &["gil"], "aile/çevre -gil"),
    setpn(m("CMPD", Nominal, &["(s)I"], "birleşik ad işareti")),
    m("COP_PAST", Predicate, &["(y)DI"], "hikâye ek-fiili"),
    m("COP_EVID", Predicate, &["(y)mIş"], "rivayet ek-fiili"),
    m("COP_COND", Predicate, &["(y)sA"], "şart ek-fiili"),
    m("COP_KEN", Predicate, &["(y)ken"], "zarf-fiil ek-fiili -ken"),
    m("COP_DIR", Predicate, &["DIr"], "bildirme -DIr"),
    m("AGR1SG_A", Predicate, &["(y)Im"], "1. tekil kişi (zamir kökenli)"),
    m("AGR2SG_A", Predicate, &["sIn"], "2. tekil kişi (zamir kökenli)"),
    m("AGR1PL_A", Predicate, &["(y)Iz"], "1. çoğul kişi (zamir kökenli)"),
    m("AGR2PL_A", Predicate, &["sInIz"], "2. çoğul kişi (zamir kökenli)"),
    m("AGR3PL", Predicate, &["lAr"], "3. çoğul kişi"),
    m("AGR1SG_B", Predicate, &["m"], "1. tekil kişi (iyelik kökenli)"),
    m("AGR2SG_B", Predicate, &["n"], "2. tekil kişi (iyelik kökenli)"),
    m("AGR1PL_B", Predicate, &["k"], "1. çoğul kişi (iyelik kökenli)"),
    m("AGR2PL_B", Predicate, &["nIz"], "2. çoğul kişi (iyelik kökenli)"),
    m("OPT1PL", Predicate, &["lIm"], "istek 1. çoğul"),
    m("NEG_AOR1SG", Predicate, &["m"], "olumsuz geniş zaman 1. tekil"),
    grp(vout(rule(m("PASS", Voice, E, "edilgen"), Rule::Passive)), G_VOICE),
    grp(vout(m("REFL", Voice, &["(I)n"], "dönüşlü")), G_VOICE),
    grp(vout(m("RECIP", Voice, &["(I)ş"], "işteş")), G_VOICE),
    vout(rule(m("CAUS", Voice, E, "ettirgen"), Rule::Causative)),
    vout(rule(m("NEG", Verbal, &["mA"], "olumsuzluk"), Rule::Negative)),
    vout(m("ABLE", Verbal, &["(y)Abil"], "yeterlik")),
    vout(m("INABIL", Verbal, &["(y)A"], "yetersizlik")),
    vout(m("HASTE", Verbal, &["(y)Iver"], "tezlik")),
    vout(m("CONT_DUR", Verbal, &["(y)Adur"], "sürerlik -Adur")),
    vout(m("CONT_KAL", Verbal, &["(y)Akal"], "sürerlik -Akal")),
    vout(m("CONT_GEL", Verbal, &["(y)Agel"], "sürerlik -Agel")),
    vout(m("NEAR", Verbal, &["(y)Ayaz"], "yaklaşma")),
    m("PAST", Verbal, &["DI"], "görülen geçmiş"),
    m("EVID", Verbal, &["mIş"], "öğrenilen geçmiş"),
    grp(m("PROG", Verbal, &["(I)yor"], "şimdiki zaman"), G_PROG),
    m("PROG_MAKTA", Verbal, &["mAktA"], "şimdiki zaman -mAktA"),
    m("FUT", Verbal, &["(y)AcAK"], "gelecek zaman"),
    rule(m("AOR", Verbal, E, "geniş zaman"), Rule::Aorist),
    m("AOR_NEG", Verbal, &["z"], "olumsuz geniş zaman"),
    m("NEC", Verbal, &["mAlI"], "gereklilik"),
    m("COND", Verbal, &["sA"], "dilek-şart"),
    m("OPT", Verbal, &["(y)A"], "istek"),
    m("IMP2PL", Verbal, &["(y)In", "(y)InIz"], "emir 2. çoğul"),
    m("IMP3SG", Verbal, &["sIn"], "emir 3. tekil"),
    m("IMP3PL", Verbal, &["sInlAr"], "emir 3. çoğul"),
    m("INF_MAK", NonFinite, &["mAK"], "mastar"),
    m("VN_MA", NonFinite, &["mA"], "eylem adı -mA"),
    m("VN_IS", NonFinite, &["(y)Iş"], "eylem adı -Iş"),
    m("PT_AN", NonFinite, &["(y)An"], "sıfat-fiil -An"),
    m("NMLZ_DIK", NonFinite, &["DIK"], "sıfat-fiil/adlaştırma -DIk"),
    m("PT_FUT", NonFinite, &["(y)AcAK"], "gelecek sıfat-fiili"),
    m("PT_MIS", NonFinite, &["mIş"], "sıfat-fiil -mIş"),
    rule(m("PT_AOR", NonFinite, E, "geniş zaman sıfat-fiili"), Rule::Aorist),
    m("PT_NEG_AOR", NonFinite, &["z"], "olumsuz geniş zaman sıfat-fiili"),
    m("CV_IP", NonFinite, &["(y)Ip"], "zarf-fiil -Ip"),
    m("CV_ARAK", NonFinite, &["(y)ArAk"], "zarf-fiil -ArAk"),
    m("CV_INCA", NonFinite, &["(y)IncA"], "zarf-fiil -IncA"),
    m("CV_MADAN", NonFinite, &["mAdAn"], "zarf-fiil -mAdAn"),
    m("CV_ALI", NonFinite, &["(y)AlI"], "zarf-fiil -AlI"),
    m("CV_DIKCA", NonFinite, &["DIkçA"], "zarf-fiil -DIkçA"),
    m("CV_MAKSIZIN", NonFinite, &["mAksIzIn"], "zarf-fiil -mAksIzIn"),
    m("CV_A", NonFinite, &["(y)A"], "zarf-fiil -A"),
    m("CV_ASIYA", NonFinite, &["(y)AsIyA"], "zarf-fiil -AsIyA"),
    m("PT_ASI", NonFinite, &["(y)AsI"], "sıfat-fiil -AsI"),
    m("APPROX_CASI", NonFinite, &["CAsInA"], "benzerlik -CAsInA"),
    m("AGENT_CI", Derivation, &["CI"], "addan ad -CI"),
    m("WITH_LI", Derivation, &["lI"], "addan sıfat -lI"),
    m("WITHOUT", Derivation, &["sIz"], "addan sıfat -sIz"),
    m("NESS", Derivation, &["lIK"], "addan ad -lIk"),
    m("DIM_CIK", Derivation, &["CIK"], "küçültme -CIk"),
    m("DIM_CAGIZ", Derivation, &["cAğIz"], "küçültme -cAğIz"),
    m("LANG_CA", Derivation, &["CA"], "dil adı -CA"),
    m("DEG_CA", Derivation, &["CA"], "derece -CA"),
    m("SIM_MSI", Derivation, &["(I)msI"], "benzerlik -(I)msI"),
    m("SIM_MTRAK", Derivation, &["(I)mtırak"], "benzerlik -mtırak"),
    m("FELLOW_DAS", Derivation, &["DAş"], "ortaklık -DAş"),
    m("REL_SAL", Derivation, &["sAl"], "ilgi -sAl"),
    vout(rule(m("VERB_LA", Derivation, E, "addan fiil -lA"), Rule::VerbLa)),
    vout(m("BECOME", Derivation, &["lAş"], "addan fiil -lAş")),
    vout(m("ACQUIRE", Derivation, &["lAn"], "addan fiil -lAn")),
    m("TIME_LEYIN", Derivation, &["leyin"], "zaman -leyin"),
    m("TIME_LARI", Derivation, &["lArI"], "zaman -lArI"),
    m("ORD", Derivation, &["(I)ncI"], "sıra sayısı"),
    m("DIST", Derivation, &["(ş)Ar"], "üleştirme sayısı"),
    m("GROUP_IZ", Derivation, &["(I)z"], "topluluk -(I)z"),
    m("TOOL_ACAK", Derivation, &["(y)AcAK"], "alet adı -AcAk"),
    m("NOUN_GI", Derivation, &["GI"], "fiilden ad -GI"),
    m("NOUN_GIN", Derivation, &["GIn"], "fiilden sıfat -GIn"),
    m("NOUN_IK", Derivation, &["(I)K"], "fiilden sıfat -(I)k"),
    m("NOUN_IM", Derivation, &["(I)m"], "fiilden ad -(I)m"),
    m("NOUN_ICI", Derivation, &["(y)IcI"], "fiilden ad -(y)IcI"),
    m("NOUN_GAC", Derivation, &["GAJ"], "fiilden ad -GAç"),
    m("NOUN_TI", Derivation, &["tI"], "fiilden ad -tI"),
    m("DEVER_GAN", Derivation, &["GAn"], "fiilden sıfat -GAn"),
];

#[inline]
pub fn info(id: u8) -> &'static MorphInfo {
    &MORPHS[id as usize]
}

pub fn by_name(name: &str) -> Option<u8> {
    MORPHS.iter().position(|m| m.name == name).map(|i| i as u8)
}

/// Gerçekleşmiş bir ek yüzeyi (henüz tabloya yerleşmemiş).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allo {
    pub surface: SmallVec<[u8; 10]>,
    /// Sonraki parçaya izin verilen ilk ses sınıfları.
    pub next_mask: u8,
    /// Sonraki ek bu gruptan olmalı (0 = serbest).
    pub req: u8,
    /// Sonraki ek bu gruptan olamaz.
    pub forbid: u8,
    /// Ölçün dışı / az rastlanan yüzey cezası (×100).
    pub penalty: i16,
}

/// Bir kodun "ilk ses" sınıfı (NX_V / NX_Y / NX_C).
#[inline(always)]
pub fn first_class(c: u8) -> u8 {
    if ab::is_vowel(c) {
        NX_V
    } else if c == ab::Y {
        NX_Y
    } else {
        NX_C
    }
}

/// Şablon yorumlayıcı.
///
/// `key` önceki gövdenin ses anahtarıdır. Dönüş: bir ya da (yumuşamalı ek
/// sonunda) iki yüzey.
pub fn realize_template(tpl: &str, key: u8) -> SmallVec<[Allo; 2]> {
    let mut out: SmallVec<[u8; 10]> = SmallVec::new();
    let mut harm = Harmony::from_key(key);
    let mut prev_vowel = key & K_VEND != 0;
    let mut prev_vless = key & K_VLESS != 0;
    let mut soft: Option<(u8, u8)> = None; // (sert, yumuşak)

    let chars: Vec<char> = tpl.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let (emit, optional_ok): (Option<u8>, bool) = if c == '(' {
            // isteğe bağlı parça: (y) (n) (s) (ş) (I)
            let inner = chars[i + 1];
            i += 2; // ')' atlanır aşağıda
            debug_assert_eq!(chars[i], ')');
            let include = if inner == 'I' { !prev_vowel } else { prev_vowel };
            if include {
                let code = match inner {
                    'I' => harm.i(),
                    other => ab::code_of(other),
                };
                (Some(code), true)
            } else {
                (None, true)
            }
        } else {
            let code = match c {
                'A' => harm.a(),
                'I' => harm.i(),
                'D' => {
                    if prev_vless {
                        ab::T
                    } else {
                        ab::D
                    }
                }
                'C' => {
                    if prev_vless {
                        ab::CC
                    } else {
                        ab::C
                    }
                }
                'G' => {
                    if prev_vless {
                        ab::K
                    } else {
                        ab::G
                    }
                }
                'K' => {
                    soft = Some((ab::K, ab::GG));
                    ab::K
                }
                'J' => {
                    soft = Some((ab::CC, ab::C));
                    ab::CC
                }
                other => ab::code_of(other),
            };
            (Some(code), false)
        };
        let _ = optional_ok;
        if let Some(code) = emit {
            debug_assert!(code != ab::NONE, "şablon karakteri tanınmadı: {tpl}");
            out.push(code);
            if ab::is_vowel(code) {
                harm = Harmony::of_vowel(code);
                prev_vowel = true;
                prev_vless = false;
            } else {
                prev_vowel = false;
                prev_vless = ab::is_voiceless(code);
            }
        }
        i += 1;
    }

    let mut res = SmallVec::new();
    match soft {
        None => res.push(Allo { surface: out, next_mask: NX_ANY, req: 0, forbid: 0, penalty: 0 }),
        Some((_hard, softc)) => {
            let mut s = out.clone();
            *s.last_mut().unwrap() = softc;
            res.push(Allo { surface: out, next_mask: NX_NOT_V, req: 0, forbid: 0, penalty: 0 });
            res.push(Allo { surface: s, next_mask: NX_V, req: 0, forbid: 0, penalty: 0 });
        }
    }
    res
}

/// Bir ekin verilen bağlamdaki tüm yüzeyleri.
///
/// `cls` ek-özel sınıf alanıdır (geniş zaman/ettirgen/edilgen sınıfı).
pub fn realize(id: u8, key: u8, cls: u8) -> SmallVec<[Allo; 4]> {
    let mi = info(id);
    let mut res: SmallVec<[Allo; 4]> = SmallVec::new();
    let vend = key & K_VEND != 0;
    let spec = key & K_SPEC;
    let push_tpls = |tpls: &[&str], res: &mut SmallVec<[Allo; 4]>| {
        for t in tpls {
            for a in realize_template(t, key) {
                if !res.contains(&a) {
                    res.push(a);
                }
            }
        }
    };
    match mi.rule {
        Rule::Plain => {
            let tpls: &[&str] = if spec == phon::SPEC_PRON && !mi.tpl_pron.is_empty() {
                mi.tpl_pron
            } else if spec == phon::SPEC_SU && !mi.tpl_su.is_empty() {
                mi.tpl_su
            } else if spec == phon::SPEC_GENM && !mi.tpl_genm.is_empty() {
                mi.tpl_genm
            } else if key & K_PN != 0 && !mi.tpl_pn.is_empty() {
                mi.tpl_pn
            } else {
                mi.tpl
            };
            push_tpls(tpls, &mut res);
        }
        Rule::Aorist => {
            let t = if vend {
                "r"
            } else {
                match cls {
                    phon::AOR_AR => "Ar",
                    phon::AOR_R => "r",
                    _ => "Ir",
                }
            };
            push_tpls(&[t], &mut res);
        }
        Rule::Causative => {
            let t: Option<&str> = match cls {
                phon::CAUS_NONE => None,
                phon::CAUS_DIR => Some("DIr"),
                phon::CAUS_T => Some("t"),
                phon::CAUS_IR => Some("Ir"),
                phon::CAUS_AR => Some("Ar"),
                phon::CAUS_IT => Some("It"),
                _ => Some(if vend { "t" } else { "DIr" }),
            };
            if let Some(t) = t {
                // ünlüyle biten gövdede yalnız t mümkündür
                let t = if vend && t != "t" { "t" } else { t };
                push_tpls(&[t], &mut res);
            }
        }
        Rule::Passive => {
            let t = if vend {
                "n"
            } else {
                match cls {
                    phon::PASS_IN => "In",
                    phon::PASS_N => "n",
                    _ => "Il",
                }
            };
            // n tek başına ünsüzden sonra gelemez
            let t = if !vend && t == "n" { "In" } else { t };
            push_tpls(&[t], &mut res);
        }
        Rule::Negative => {
            for mut a in realize_template("mA", key) {
                a.forbid = G_PROG;
                res.push(a);
            }
            for mut a in realize_template("m", key) {
                a.req = G_PROG;
                res.push(a);
            }
        }
        Rule::VerbLa => {
            for mut a in realize_template("lA", key) {
                a.forbid = G_PROG;
                res.push(a);
            }
            for mut a in realize_template("lI", key) {
                a.req = G_PROG;
                res.push(a);
            }
        }
        Rule::Ki => {
            push_tpls(&["ki"], &mut res);
            // dünkü, bugünkü, öbürkü: ön yuvarlak ünlüden sonra sınırlı -kü
            if key & K_ROUND != 0 && key & K_BACK == 0 {
                for mut a in realize_template("kü", key) {
                    a.penalty = 40;
                    res.push(a);
                }
            }
        }
    }
    res
}

/// Ek-özel sınıf seçici: (kaydırma, maske). Sınıfsız eklerde maske 0.
#[inline]
pub fn class_selector(id: u8) -> (u8, u8) {
    match info(id).rule {
        Rule::Aorist => (0, 3),
        Rule::Causative => (2, 7),
        Rule::Passive => (5, 3),
        _ => (0, 0),
    }
}

/// Bir yüzeyden sonra oluşan ses anahtarı.
///
/// Ünlüsüz yüzeylerde (m, n, k, t, r, z …) uyum önceki anahtardan devralınır.
pub fn key_after(prev_key: u8, id: u8, surface: &[u8]) -> u8 {
    let mut k;
    if surface.iter().any(|&c| ab::is_vowel(c)) {
        k = phon::key_of(surface);
    } else {
        k = prev_key & (K_BACK | K_ROUND);
        if let Some(&last) = surface.last() {
            if ab::is_voiceless(last) {
                k |= K_VLESS;
            }
        }
    }
    if info(id).sets_pn {
        k |= K_PN;
    }
    k
}

/// Fiil yapan bir yüzeyden sonra oluşan fiil sınıfı (somut, AUTO değil).
pub fn vclass_after(id: u8, surface: &[u8]) -> u8 {
    if !info(id).verb_out {
        return 0;
    }
    let last = *surface.last().unwrap_or(&ab::A);
    let vend = ab::is_vowel(last);
    let aor = if vend { phon::AOR_R } else { phon::AOR_IR };
    let caus = if vend || last == ab::R || last == ab::L { phon::CAUS_T } else { phon::CAUS_DIR };
    let pass = if vend {
        phon::PASS_N
    } else if last == ab::L {
        phon::PASS_IN
    } else {
        phon::PASS_IL
    };
    phon::vclass(aor, caus, pass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::{encode_str, to_string};

    fn surf(id: u8, stem: &str) -> Vec<String> {
        let codes = encode_str(stem).unwrap();
        let key = phon::key_of(&codes);
        realize(id, key, 0).iter().map(|a| to_string(&a.surface)).collect()
    }

    #[test]
    fn plain_harmony() {
        assert_eq!(surf(PL, "göl"), vec!["ler"]);
        assert_eq!(surf(PL, "dal"), vec!["lar"]);
        assert_eq!(surf(LOC, "taş"), vec!["ta"]);
        assert_eq!(surf(LOC, "süt"), vec!["te"]);
        assert_eq!(surf(ABL, "köy"), vec!["den"]);
        assert_eq!(surf(ACC, "kapı"), vec!["yı"]);
        assert_eq!(surf(ACC, "yol"), vec!["u"]);
        assert_eq!(surf(P3SG, "köprü"), vec!["sü"]);
        assert_eq!(surf(GEN, "kapı"), vec!["nın"]);
        assert_eq!(surf(AGENT_CI, "balık"), vec!["çı"]);
        assert_eq!(surf(PROG, "gel"), vec!["iyor"]);
        assert_eq!(surf(PROG, "oku"), vec!["yor"]);
        assert_eq!(surf(FUT, "ara"), vec!["yacak", "yacağ"]);
        assert_eq!(surf(NMLZ_DIK, "gel"), vec!["dik", "diğ"]);
        assert_eq!(surf(DIST, "iki"), vec!["şer"]);
        assert_eq!(surf(ORD, "iki"), vec!["nci"]);
        assert_eq!(surf(ORD, "dörd"), vec!["üncü"]);
        assert_eq!(surf(IMP2PL, "bekle"), vec!["yin", "yiniz"]);
        assert_eq!(surf(CV_DIKCA, "bak"), vec!["tıkça"]);
    }

    #[test]
    fn pronominal_n() {
        let codes = encode_str("kapısı").unwrap();
        let key = phon::key_of(&codes) | K_PN;
        let s: Vec<String> = realize(LOC, key, 0).iter().map(|a| to_string(&a.surface)).collect();
        assert_eq!(s, vec!["nda"]);
        let s: Vec<String> = realize(INS, key, 0).iter().map(|a| to_string(&a.surface)).collect();
        assert_eq!(s, vec!["yla"]);
    }

    #[test]
    fn negative_m_policy() {
        let s = surf(NEG, "bak");
        assert_eq!(s, vec!["ma", "m"]);
    }

    #[test]
    fn aorist_classes() {
        let codes = encode_str("yaz").unwrap();
        let key = phon::key_of(&codes);
        let s: Vec<String> = realize(AOR, key, phon::AOR_AR).iter().map(|a| to_string(&a.surface)).collect();
        assert_eq!(s, vec!["ar"]);
        let s: Vec<String> = realize(AOR, key, phon::AOR_IR).iter().map(|a| to_string(&a.surface)).collect();
        assert_eq!(s, vec!["ır"]);
    }
}
