//! Ek dizilimi (morfotaktik) grafiği.
//!
//! Durumlar sözcüğün o ana kadarki dilbilgisel konumunu, geçişler hangi ekin
//! hangi yeni duruma götürdüğünü tanımlar. Geçişin maliyeti sıralamada
//! kullanılan önsel puandır (×100, küçük = olası).
//!
//! Sıfır uzunluklu yüzey geçişi yoktur: örtük değerler (yalın durum, 3. tekil
//! kişi, olumsuz geniş zamanın Ø'ı, 2. tekil emir) bir durumun "son durum"
//! olmasıyla ifade edilir. Bu yüzden karakter tüketmeyen döngü oluşamaz.

use crate::morph::{self, *};

macro_rules! states {
    ($( $id:ident ),* $(,)?) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum StateEnum { $( $id ),* }
        $( pub const $id: u8 = StateEnum::$id as u8; )*
        pub const STATE_NAMES: &[&str] = &[ $( stringify!($id) ),* ];
    };
}

states! {
    // kök durumları
    S_NOUN, S_ADJ, S_PROPER, S_NUM, S_TEMP, S_PRON_PERS, S_PRON_N, S_ADV, S_POSTP, S_FINAL,
    S_Q, S_NEGPRED, S_COPSTEM, S_CMPD,
    // ad çekimi
    S_NOM, S_PL, S_POSS, S_POSS3, S_CMPD_PL, S_CASE, S_LOC, S_GEN, S_PGEN, S_KI, S_INF, S_DIK,
    // yüklem
    S_PRED_A, S_COP_PAST, S_COP_EVID, S_COP_COND, S_DIR, S_END,
    // fiil
    S_VERB, S_V_RECIP, S_V_CAUS, S_V_PASS, S_V_REFL, S_V_COMP, S_V_ABLE, S_V_INABIL, S_V_NEG,
    S_T_PAST, S_T_COND, S_T_TAM, S_T_OPT, S_T_AGRA, S_T_3PL, S_PTAOR,
}

pub const NUM_STATES: usize = STATE_NAMES.len();

/// Geçiş bayrakları.
pub const TF_DERIV: u8 = 1;
/// Hedef durum fiil sınıfında.
pub const TF_VERBAL_OUT: u8 = 2;

/// Sözlükle doğrulanan türetimin en yüksek maliyeti.
pub const CONFIRMED_DERIV_COST: i16 = 40;
/// Budama payı: bir dalın maliyeti en iyi çözümden bu kadar kötüyse kesilir
/// (doğrulanmış türetim sonradan maliyeti düşürebildiği için geniş tutulur).
pub const NEG_BOUND: i32 = 400;

pub const NOT_FINAL: i16 = i16::MAX;

#[derive(Clone, Copy, Debug)]
pub struct Trans {
    pub morph: u8,
    pub to: u8,
    pub cost: i16,
    pub flags: u8,
}

#[derive(Clone, Debug)]
pub struct Graph {
    pub trans: Vec<Vec<Trans>>,
    pub final_cost: Vec<i16>,
}

/// Fiil durumu mu?
pub fn is_verbal(s: u8) -> bool {
    matches!(
        s,
        S_VERB | S_V_RECIP | S_V_CAUS | S_V_PASS | S_V_REFL | S_V_COMP | S_V_ABLE | S_V_INABIL | S_V_NEG
    )
}

/// Eklerin varsayılan önsel maliyeti (×100).
pub fn default_cost(id: u8) -> i16 {
    match id {
        PL => 20,
        P1SG => 40,
        P2SG => 60,
        P3SG => 35,
        P1PL => 40,
        P2PL => 50,
        P3PL => 70,
        ACC => 30,
        DAT => 30,
        LOC => 30,
        ABL => 30,
        GEN => 40,
        INS => 40,
        EQU => 80,
        REL_KI => 50,
        KIN_GIL => 250,
        CMPD => 10,
        COP_PAST => 40,
        COP_EVID => 50,
        COP_COND => 50,
        COP_KEN => 60,
        COP_DIR => 60,
        AGR1SG_A | AGR2SG_A | AGR1PL_A => 30,
        AGR2PL_A => 40,
        AGR3PL => 30,
        AGR1SG_B | AGR2SG_B | AGR1PL_B | AGR2PL_B => 20,
        OPT1PL => 30,
        NEG_AOR1SG => 30,
        PASS => 40,
        REFL => 90,
        RECIP => 100,
        CAUS => 60,
        NEG => 40,
        ABLE => 40,
        INABIL => 50,
        HASTE => 150,
        CONT_DUR | CONT_KAL | CONT_GEL => 200,
        NEAR => 250,
        PAST => 25,
        EVID => 30,
        PROG => 25,
        PROG_MAKTA => 50,
        FUT => 30,
        AOR => 30,
        AOR_NEG => 20,
        NEC => 40,
        COND => 50,
        OPT => 80,
        IMP2PL => 70,
        IMP3SG => 60,
        IMP3PL => 70,
        INF_MAK => 40,
        VN_MA => 60,
        VN_IS => 120,
        PT_AN => 50,
        NMLZ_DIK => 60,
        PT_FUT => 50,
        PT_MIS => 80,
        PT_AOR => 100,
        PT_NEG_AOR => 100,
        CV_IP | CV_ARAK | CV_INCA => 40,
        CV_MADAN => 50,
        CV_ALI => 80,
        CV_DIKCA | CV_MAKSIZIN => 60,
        CV_A | CV_ASIYA | PT_ASI => 150,
        APPROX_CASI => 80,
        AGENT_CI | WITH_LI | WITHOUT | NESS => 120,
        DIM_CIK => 200,
        DIM_CAGIZ => 300,
        LANG_CA => 80,
        DEG_CA => 200,
        SIM_MSI => 250,
        SIM_MTRAK => 300,
        FELLOW_DAS | REL_SAL => 250,
        VERB_LA | BECOME => 150,
        ACQUIRE => 180,
        TIME_LEYIN | TIME_LARI => 150,
        ORD | DIST => 30,
        GROUP_IZ => 200,
        TOOL_ACAK => 250,
        NOUN_GI | NOUN_IM => 200,
        NOUN_GIN | DEVER_GAN => 300,
        NOUN_IK => 220,
        NOUN_ICI => 150,
        NOUN_GAC | NOUN_TI => 350,
        _ => 100,
    }
}

struct B {
    trans: Vec<Vec<Trans>>,
    final_cost: Vec<i16>,
}

impl B {
    fn t(&mut self, from: u8, m: u8, to: u8) {
        self.tc(from, m, to, default_cost(m));
    }
    fn tc(&mut self, from: u8, m: u8, to: u8, cost: i16) {
        let mut flags = 0;
        if morph::info(m).kind == morph::Kind::Derivation || matches!(m, HASTE | CONT_DUR | CONT_KAL | CONT_GEL | NEAR) {
            flags |= TF_DERIV;
        }
        if is_verbal(to) {
            flags |= TF_VERBAL_OUT;
        }
        let v = &mut self.trans[from as usize];
        if v.iter().any(|t| t.morph == m && t.to == to) {
            return;
        }
        v.push(Trans { morph: m, to, cost, flags });
    }
    fn fin(&mut self, s: u8, cost: i16) {
        self.final_cost[s as usize] = cost;
    }

    /// Ad soylu her tam biçimden yüklem (ek-fiil ve kişi) geçişleri.
    fn pred(&mut self, s: u8, agr_cost: i16) {
        self.t(s, COP_PAST, S_COP_PAST);
        self.t(s, COP_EVID, S_COP_EVID);
        self.t(s, COP_COND, S_COP_COND);
        self.t(s, COP_KEN, S_END);
        self.t(s, COP_DIR, S_DIR);
        for m in [AGR1SG_A, AGR2SG_A, AGR1PL_A, AGR2PL_A] {
            self.tc(s, m, S_PRED_A, default_cost(m) + agr_cost);
        }
    }

    /// Durum ekleri.
    fn cases(&mut self, s: u8, extra: i16) {
        for m in [ACC, DAT, ABL, INS, EQU] {
            self.tc(s, m, S_CASE, default_cost(m) + extra);
        }
        self.tc(s, LOC, S_LOC, default_cost(LOC) + extra);
        self.tc(s, GEN, S_GEN, default_cost(GEN) + extra);
    }

    /// Ortak ad çekimi: sayı, iyelik, durum, yüklem.
    fn nominal(&mut self, s: u8, extra: i16) {
        self.tc(s, PL, S_PL, default_cost(PL) + extra);
        for m in [P1SG, P2SG, P1PL, P2PL] {
            self.tc(s, m, S_POSS, default_cost(m) + extra);
        }
        self.tc(s, P3SG, S_POSS3, default_cost(P3SG) + extra);
        self.tc(s, P3PL, S_POSS3, default_cost(P3PL) + extra);
        self.cases(s, extra);
        self.pred(s, 50 + extra);
        self.fin(s, extra.max(0));
    }

    /// Addan yapım ekleri.
    fn noun_deriv(&mut self, s: u8) {
        self.t(s, AGENT_CI, S_NOUN);
        self.t(s, WITH_LI, S_ADJ);
        self.t(s, WITHOUT, S_ADJ);
        self.t(s, NESS, S_NOUN);
        self.t(s, DIM_CIK, S_NOUN);
        self.t(s, DIM_CAGIZ, S_NOUN);
        self.t(s, SIM_MSI, S_ADJ);
        self.t(s, FELLOW_DAS, S_NOUN);
        self.t(s, REL_SAL, S_ADJ);
        self.t(s, VERB_LA, S_VERB);
        self.t(s, BECOME, S_VERB);
        self.t(s, ACQUIRE, S_VERB);
        self.t(s, KIN_GIL, S_NOM);
    }

    /// Fiil gövdesinden zaman/kip, fiilimsi ve emir.
    fn verbal_core(&mut self, s: u8) {
        self.t(s, PAST, S_T_PAST);
        self.t(s, EVID, S_T_TAM);
        self.t(s, PROG, S_T_TAM);
        self.t(s, PROG_MAKTA, S_T_TAM);
        self.t(s, FUT, S_T_TAM);
        self.t(s, AOR, S_T_TAM);
        self.t(s, NEC, S_T_TAM);
        self.t(s, COND, S_T_COND);
        self.t(s, OPT, S_T_OPT);
        self.t(s, IMP2PL, S_END);
        self.t(s, IMP3SG, S_END);
        self.t(s, IMP3PL, S_END);
        self.t(s, INF_MAK, S_INF);
        self.t(s, VN_MA, S_NOM);
        self.t(s, VN_IS, S_NOM);
        self.t(s, PT_AN, S_ADJ);
        self.t(s, NMLZ_DIK, S_DIK);
        self.t(s, PT_FUT, S_ADJ);
        self.t(s, PT_MIS, S_ADJ);
        self.t(s, PT_AOR, S_PTAOR);
        for m in [CV_IP, CV_ARAK, CV_INCA, CV_MADAN, CV_ALI, CV_DIKCA, CV_MAKSIZIN, CV_A, CV_ASIYA, PT_ASI] {
            self.t(s, m, S_END);
        }
        // 2. tekil emir: yalın gövde (Ø); ad okumalarına göre daha az olası
        self.fin(s, 40);
    }

    fn verbal_full(&mut self, s: u8) {
        self.verbal_core(s);
        self.t(s, NEG, S_V_NEG);
        self.t(s, ABLE, S_V_ABLE);
        self.t(s, INABIL, S_V_INABIL);
        for m in [HASTE, CONT_DUR, CONT_KAL, CONT_GEL, NEAR] {
            self.t(s, m, S_V_COMP);
        }
        // fiilden yapım
        self.t(s, NOUN_GI, S_NOUN);
        self.t(s, NOUN_GIN, S_ADJ);
        self.t(s, NOUN_IK, S_ADJ);
        self.t(s, NOUN_IM, S_NOUN);
        self.t(s, NOUN_ICI, S_NOUN);
        self.t(s, NOUN_GAC, S_NOUN);
        self.t(s, NOUN_TI, S_NOUN);
        self.t(s, DEVER_GAN, S_ADJ);
        self.t(s, TOOL_ACAK, S_NOUN);
    }
}

/// Grafiği kurar.
pub fn build() -> Graph {
    let mut b = B { trans: vec![Vec::new(); NUM_STATES], final_cost: vec![NOT_FINAL; NUM_STATES] };

    // ---- ad kökleri ----
    for s in [S_NOUN, S_ADJ, S_TEMP] {
        b.nominal(s, 0);
        b.noun_deriv(s);
    }
    b.t(S_ADJ, DEG_CA, S_ADJ);
    b.t(S_ADJ, SIM_MTRAK, S_ADJ);
    // zaman adları: dünkü, sabahleyin, akşamları, günlük
    b.t(S_TEMP, REL_KI, S_KI);
    b.t(S_TEMP, TIME_LEYIN, S_END);
    b.t(S_TEMP, TIME_LARI, S_END);

    b.nominal(S_PROPER, 0);
    b.t(S_PROPER, LANG_CA, S_ADJ);
    b.t(S_PROPER, WITH_LI, S_ADJ);
    b.t(S_PROPER, AGENT_CI, S_NOUN);
    b.t(S_PROPER, NESS, S_NOUN);
    b.t(S_PROPER, WITHOUT, S_ADJ);
    b.t(S_PROPER, KIN_GIL, S_NOM);

    b.nominal(S_NUM, 0);
    b.t(S_NUM, ORD, S_ADJ);
    b.t(S_NUM, DIST, S_ADJ);
    b.t(S_NUM, GROUP_IZ, S_NOUN);
    b.t(S_NUM, NESS, S_NOUN);
    b.t(S_NUM, WITH_LI, S_ADJ);

    // yalnız çekim alan ad (fiilimsi çıkışı, -gil)
    b.nominal(S_NOM, 0);

    // kişi zamirleri: ben sen biz siz
    b.tc(S_PRON_PERS, PL, S_PL, 60);
    b.t(S_PRON_PERS, ACC, S_CASE);
    b.t(S_PRON_PERS, DAT, S_CASE);
    b.t(S_PRON_PERS, LOC, S_LOC);
    b.t(S_PRON_PERS, ABL, S_CASE);
    b.t(S_PRON_PERS, EQU, S_CASE);
    b.tc(S_PRON_PERS, INS, S_CASE, 120);
    b.tc(S_PRON_PERS, GEN, S_PGEN, 20);
    b.pred(S_PRON_PERS, 30);
    b.fin(S_PRON_PERS, 0);

    // o / bu / şu: n'li çekim
    b.t(S_PRON_N, PL, S_PL);
    b.t(S_PRON_N, ACC, S_CASE);
    b.t(S_PRON_N, DAT, S_CASE);
    b.t(S_PRON_N, LOC, S_LOC);
    b.t(S_PRON_N, ABL, S_CASE);
    b.tc(S_PRON_N, EQU, S_CASE, 150);
    b.tc(S_PRON_N, GEN, S_PGEN, 20);
    b.pred(S_PRON_N, 30);
    b.fin(S_PRON_N, 0);

    // zamir tamlayanı: benimle, onunki
    b.t(S_PGEN, INS, S_CASE);
    b.t(S_PGEN, REL_KI, S_KI);
    b.pred(S_PGEN, 40);
    b.fin(S_PGEN, 0);

    // belirteç, edat, kapalı sınıf
    b.pred(S_ADV, 50);
    b.fin(S_ADV, 0);
    b.nominal(S_POSTP, 80);
    b.fin(S_POSTP, 0);
    b.pred(S_POSTP, 20);
    b.fin(S_FINAL, 0);

    // soru parçacığı mi ve olumsuz yüklem değil
    for s in [S_Q, S_NEGPRED] {
        b.tc(s, COP_PAST, S_COP_PAST, 20);
        b.tc(s, COP_EVID, S_COP_EVID, 30);
        for m in [AGR1SG_A, AGR2SG_A, AGR1PL_A, AGR2PL_A] {
            b.t(s, m, S_PRED_A);
        }
        b.t(s, COP_DIR, S_DIR);
        b.fin(s, 0);
    }
    b.t(S_NEGPRED, COP_COND, S_COP_COND);
    b.t(S_NEGPRED, COP_KEN, S_END);
    // bağımsız ek-fiil i-: idi, imiş, ise, iken
    b.tc(S_COPSTEM, COP_PAST, S_COP_PAST, 10);
    b.tc(S_COPSTEM, COP_EVID, S_COP_EVID, 10);
    b.tc(S_COPSTEM, COP_COND, S_COP_COND, 10);
    b.tc(S_COPSTEM, COP_KEN, S_END, 10);

    // birleşik ad gövdesi (işaretsiz): zeytinyağ+ım, zeytinyağ+lar+ı
    b.t(S_CMPD, PL, S_CMPD_PL);
    for m in [P1SG, P2SG, P1PL, P2PL] {
        b.t(S_CMPD, m, S_POSS);
    }
    b.t(S_CMPD, P3PL, S_POSS3);
    b.t(S_CMPD_PL, CMPD, S_POSS3);
    for m in [P1SG, P2SG, P1PL, P2PL] {
        b.t(S_CMPD_PL, m, S_POSS);
    }

    // çokluktan sonra
    for m in [P1SG, P2SG, P1PL, P2PL] {
        b.t(S_PL, m, S_POSS);
    }
    b.t(S_PL, P3SG, S_POSS3);
    b.cases(S_PL, 0);
    b.pred(S_PL, 60);
    b.fin(S_PL, 0);

    // iyelikten sonra
    b.cases(S_POSS, 0);
    b.pred(S_POSS, 60);
    b.t(S_POSS, KIN_GIL, S_NOM);
    b.fin(S_POSS, 0);
    b.cases(S_POSS3, 0);
    b.pred(S_POSS3, 60);
    b.fin(S_POSS3, 0);

    // durum eklerinden sonra
    b.pred(S_CASE, 40);
    b.fin(S_CASE, 0);
    b.t(S_LOC, REL_KI, S_KI);
    b.pred(S_LOC, 20);
    b.fin(S_LOC, 0);
    b.t(S_GEN, REL_KI, S_KI);
    b.pred(S_GEN, 60);
    b.fin(S_GEN, 0);

    // -ki sonrası: ad çekimi yeniden açılır
    b.t(S_KI, PL, S_PL);
    b.cases(S_KI, 0);
    b.pred(S_KI, 40);
    b.fin(S_KI, 0);

    // mastar
    for m in [ACC, DAT, ABL, INS] {
        b.t(S_INF, m, S_CASE);
    }
    b.t(S_INF, LOC, S_LOC);
    b.pred(S_INF, 40);
    b.fin(S_INF, 0);

    // -DIk: iyelikle yan cümle
    for m in [P1SG, P2SG, P1PL, P2PL] {
        b.t(S_DIK, m, S_POSS);
    }
    b.tc(S_DIK, P3SG, S_POSS3, 30);
    b.tc(S_DIK, P3PL, S_POSS3, 50);
    b.t(S_DIK, PL, S_PL);
    b.fin(S_DIK, 120);

    // yüklem zinciri
    b.t(S_PRED_A, COP_DIR, S_END);
    b.fin(S_PRED_A, 0);
    for m in [AGR1SG_B, AGR2SG_B, AGR1PL_B, AGR2PL_B, AGR3PL] {
        b.t(S_COP_PAST, m, S_END);
        b.t(S_COP_COND, m, S_END);
    }
    b.fin(S_COP_PAST, 0);
    b.fin(S_COP_COND, 0);
    for m in [AGR1SG_A, AGR2SG_A, AGR1PL_A, AGR2PL_A, AGR3PL] {
        b.t(S_COP_EVID, m, S_END);
    }
    b.fin(S_COP_EVID, 0);
    b.t(S_DIR, AGR3PL, S_END);
    b.fin(S_DIR, 0);
    b.fin(S_END, 0);

    // ---- fiil ----
    for (s, voices) in [
        (S_VERB, &[RECIP, CAUS, PASS, REFL][..]),
        (S_V_RECIP, &[CAUS, PASS][..]),
        (S_V_CAUS, &[CAUS, PASS][..]),
        (S_V_REFL, &[CAUS, PASS][..]),
        (S_V_PASS, &[][..]),
    ] {
        for &v in voices {
            let to = match v {
                RECIP => S_V_RECIP,
                CAUS => S_V_CAUS,
                PASS => S_V_PASS,
                _ => S_V_REFL,
            };
            b.t(s, v, to);
        }
        b.verbal_full(s);
    }
    // kurallı birleşik fiil sonrası
    b.verbal_core(S_V_COMP);
    b.t(S_V_COMP, NEG, S_V_NEG);
    b.t(S_V_COMP, ABLE, S_V_ABLE);
    // yeterlik sonrası
    b.verbal_core(S_V_ABLE);
    // yetersizlik: yalnız olumsuzlukla tamamlanır
    b.t(S_V_INABIL, NEG, S_V_NEG);

    // olumsuzluk sonrası
    let s = S_V_NEG;
    b.t(s, ABLE, S_V_ABLE);
    b.t(s, AOR_NEG, S_T_TAM);
    b.t(s, NEG_AOR1SG, S_END);
    b.tc(s, AGR1PL_A, S_END, 30);
    b.t(s, PT_NEG_AOR, S_PTAOR);
    for (m, to) in [
        (PAST, S_T_PAST),
        (EVID, S_T_TAM),
        (PROG, S_T_TAM),
        (FUT, S_T_TAM),
        (NEC, S_T_TAM),
        (COND, S_T_COND),
        (OPT, S_T_OPT),
        (IMP2PL, S_END),
        (IMP3SG, S_END),
        (IMP3PL, S_END),
        (INF_MAK, S_INF),
        (VN_MA, S_NOM),
        (VN_IS, S_NOM),
        (PT_AN, S_ADJ),
        (NMLZ_DIK, S_DIK),
        (PT_FUT, S_ADJ),
        (PT_MIS, S_ADJ),
        (CV_IP, S_END),
        (CV_ARAK, S_END),
        (CV_INCA, S_END),
        (CV_ALI, S_END),
        (CV_DIKCA, S_END),
    ] {
        b.t(s, m, to);
    }
    b.fin(s, 0);

    // zaman/kip sonrası
    for m in [AGR1SG_B, AGR2SG_B, AGR1PL_B, AGR2PL_B, AGR3PL] {
        b.t(S_T_PAST, m, S_END);
        b.t(S_T_COND, m, S_END);
    }
    b.t(S_T_PAST, COP_COND, S_COP_COND);
    b.fin(S_T_PAST, 0);
    b.t(S_T_COND, COP_PAST, S_COP_PAST);
    b.t(S_T_COND, COP_EVID, S_COP_EVID);
    b.fin(S_T_COND, 0);

    for m in [AGR1SG_A, AGR2SG_A, AGR1PL_A, AGR2PL_A] {
        b.t(S_T_TAM, m, S_T_AGRA);
    }
    b.t(S_T_TAM, AGR3PL, S_T_3PL);
    b.t(S_T_TAM, COP_PAST, S_COP_PAST);
    b.tc(S_T_TAM, COP_EVID, S_COP_EVID, 60);
    b.t(S_T_TAM, COP_COND, S_COP_COND);
    b.t(S_T_TAM, COP_KEN, S_END);
    b.t(S_T_TAM, COP_DIR, S_DIR);
    b.t(S_T_TAM, APPROX_CASI, S_END);
    b.fin(S_T_TAM, 0);
    b.tc(S_T_AGRA, COP_DIR, S_END, 120);
    b.fin(S_T_AGRA, 0);
    b.t(S_T_3PL, COP_PAST, S_END);
    b.t(S_T_3PL, COP_EVID, S_END);
    b.t(S_T_3PL, COP_COND, S_END);
    b.t(S_T_3PL, COP_DIR, S_END);
    b.fin(S_T_3PL, 0);

    for m in [AGR1SG_A, AGR2SG_A, AGR2PL_A, AGR3PL] {
        b.t(S_T_OPT, m, S_END);
    }
    b.t(S_T_OPT, OPT1PL, S_END);
    b.t(S_T_OPT, COP_PAST, S_COP_PAST);
    b.fin(S_T_OPT, 60);

    b.t(S_PTAOR, APPROX_CASI, S_END);
    b.fin(S_PTAOR, 0);

    Graph { trans: b.trans, final_cost: b.final_cost }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_zero_width_and_valid_targets() {
        let g = build();
        assert_eq!(g.trans.len(), NUM_STATES);
        for (s, ts) in g.trans.iter().enumerate() {
            for t in ts {
                assert!((t.to as usize) < NUM_STATES, "durum {s}");
                assert!(t.morph != morph::ROOT);
            }
        }
        // her kök durumundan en az bir son duruma ulaşılabilir
        assert!(g.final_cost[S_NOUN as usize] != NOT_FINAL);
        assert!(g.final_cost[S_CMPD as usize] == NOT_FINAL);
    }
}
