//! Edit sonrası artımlı güncelleme (`incremental_edit`).
//!
//! Belge kodlanırken her `every` baytta seyrek bir checkpoint saklanır: lexer'ın konumdan ve
//! kimlik tabanından bağımsız anahtarı ([`Lexer::sync_key`]), konum, kimlik tabanı ve o ana kadar
//! verilen token sayısı. Bir düzenlemede:
//!
//! 1. Düzenleme başlangıcından önceki son checkpoint'ten yeniden başlanır (önceki tokenlar
//!    kanıtlanmış olarak aynen kalır: lexer önek fonksiyonudur ve verilen kimlik geri alınmaz).
//! 2. Yeni metin beslenirken, düzenleme sonundan sonraki eski checkpoint konumlarında (yeni
//!    koordinata taşınmış) eşitlik denenir: lexer anahtarı **ve** bekleyen parça baytları aynı
//!    olmalıdır (aynı profil, aynı kanonik blok sınırı, tam lexical/BPE durumu). Hash değil, tam
//!    durum eşitliği kullanılır.
//! 3. Eşitlenirse eski kuyruk tokenları ve checkpoint'leri yeniden tabanlanarak (bayt, kimlik,
//!    token kaydırması) eklenir; eşitlenmezse dosya sonuna kadar taranır (ör. açık tırnak: O(N)).
//!
//! Sonuç her zaman yeni metnin soğuk tam kodlamasıyla bit düzeyinde aynıdır.

use crate::encoder::Tokenizer;
use crate::lang::Lang;
use crate::lexer::Lexer;
use crate::registry::Status;
use crate::segment::{IdsSink, PieceSink};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Varsayılan checkpoint aralığı (bayt).
pub const DEFAULT_CHECKPOINT_EVERY: usize = 4096;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Ck {
    pos: u64,
    key: Lexer,
    uid_base: u64,
    emitted: usize,
}

/// Bir düzenlemenin maliyet ve yeniden kullanım ölçüleri.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct EditStats {
    /// Yeniden başlanan checkpoint (bayt; eski ve yeni koordinatta aynı).
    pub restart_byte: u64,
    /// Eşitlenen konum (yeni koordinat); `None` = dosya sonuna kadar tarandı.
    pub resync_byte: Option<u64>,
    /// Gerçekten yeniden taranan bayt.
    pub rescanned_bytes: u64,
    /// Baştan aynen kalan token sayısı.
    pub reused_prefix_tokens: usize,
    /// Eski kuyruktan yeniden tabanlanarak kullanılan token sayısı.
    pub reused_suffix_tokens: usize,
    /// Yeniden üretilen token sayısı.
    pub new_tokens: usize,
    /// Eski ve yeni dizinin ilk farklı token dizini.
    pub first_changed_token: usize,
    pub checkpoints: usize,
    pub micros: f64,
}

/// Artımlı güncellenen belge.
#[derive(Clone)]
pub struct IncrementalDoc {
    tok: Tokenizer,
    lang: Lang,
    lang_st: Status,
    every: u64,
    text: Vec<u8>,
    ids: Vec<u32>,
    cks: Vec<Ck>,
}

/// Eski çalışmadan kalan eşitleme adayları (düzenleme sonrası checkpoint'ler, taşınarak kullanılır).
struct Old {
    cks: Vec<Ck>,
    delta: i64,
    /// Eski metnin düzenleme çevresi penceresi `[win0, win0 + win.len())` (bekleyen bayt eşitliği).
    win0: usize,
    win: Vec<u8>,
    /// Eski düzenleme sonu (eski koordinat).
    end: usize,
}

/// `run` sonucu.
struct RunOut {
    /// Yeniden başlama noktasından itibaren üretilen yeni kimlikler (yeniden kullanılan kuyruk hariç).
    ids: Vec<u32>,
    cks: Vec<Ck>,
    /// Eşitleme: (yeni bayt konumu, eşitlenen eski checkpoint'in eski token sayısı).
    sync: Option<(u64, usize)>,
    scanned_to: u64,
}

impl IncrementalDoc {
    pub fn new(tok: &Tokenizer, lang: Lang, lang_st: Status, text: &[u8]) -> IncrementalDoc {
        Self::with_interval(tok, lang, lang_st, text, DEFAULT_CHECKPOINT_EVERY)
    }

    pub fn with_interval(tok: &Tokenizer, lang: Lang, lang_st: Status, text: &[u8], every: usize) -> IncrementalDoc {
        let mut d = IncrementalDoc { tok: tok.clone(), lang, lang_st, every: every.max(1) as u64, text: text.to_vec(), ids: Vec::new(), cks: Vec::new() };
        let lx = Lexer::new(lang, lang_st, tok.config().lex);
        let c0 = Ck { pos: 0, key: lx.sync_key(), uid_base: lx.next_uid(), emitted: 0 };
        let r = d.run(lx, 0, vec![c0], None);
        d.ids = r.ids;
        d.cks = r.cks;
        d
    }

    pub fn text(&self) -> &[u8] {
        &self.text
    }
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn lang(&self) -> Lang {
        self.lang
    }
    pub fn lang_st(&self) -> Status {
        self.lang_st
    }
    pub fn checkpoints(&self) -> usize {
        self.cks.len()
    }
    /// Token başlangıç baytları (`len + 1` sınır).
    pub fn offsets(&self) -> Vec<u64> {
        let v = self.tok.vocab();
        let mut o = Vec::with_capacity(self.ids.len() + 1);
        let mut at = 0u64;
        o.push(0);
        for &id in &self.ids {
            at += v.surface_len(id) as u64;
            o.push(at);
        }
        o
    }

    /// `text[start..end]` aralığını `new` ile değiştirir ve kimlikleri artımlı günceller.
    ///
    /// Metin ve kimlikler yerinde güncellenir (`splice`: düzenleme sonrası kuyruk bir kez kayar);
    /// checkpoint anahtarları kopyalanmaz, taşınır ve yeniden tabanlanır.
    pub fn edit(&mut self, start: usize, end: usize, new: &[u8]) -> EditStats {
        assert!(start <= end && end <= self.text.len(), "geçersiz düzenleme aralığı {start}..{end} (uzunluk {})", self.text.len());
        let t0 = Instant::now();
        let delta = new.len() as i64 - (end - start) as i64;
        let ri = self.cks.partition_point(|c| c.pos <= start as u64) - 1;
        let first = self.cks.partition_point(|c| c.pos < end as u64);
        let restart = self.cks[ri].clone();
        // eski metin penceresi: bekleyen parça en çok 2·block + 32 bayt (Faz 1 değişmezi)
        let w = 2 * self.tok.config().lex.block as usize + 64;
        let win0 = start.saturating_sub(w);
        let win = self.text[win0..(end + w).min(self.text.len())].to_vec();
        self.text.splice(start..end, new.iter().copied());
        let mut prefix = std::mem::take(&mut self.cks);
        let tail = prefix.split_off(first);
        if ri < prefix.len() {
            prefix.truncate(ri + 1);
        } else {
            prefix.push(restart.clone());
        }
        let lx = Lexer::from_sync_key(&restart.key, restart.pos, restart.uid_base);
        let old = Old { cks: tail, delta, win0, win, end };
        let r = self.run(lx, restart.emitted, prefix, Some(old));
        let new_tokens = r.ids.len();
        let (reused_suffix, resync) = match r.sync {
            Some((pos, c_emitted)) => {
                let reused = self.ids.len() - c_emitted;
                self.ids.splice(restart.emitted..c_emitted, r.ids.iter().copied());
                (reused, Some(pos))
            }
            None => {
                self.ids.truncate(restart.emitted);
                self.ids.extend_from_slice(&r.ids);
                (0, None)
            }
        };
        self.cks = r.cks;
        // ilk farklı token: yeniden başlamadan sonraki yeni bölgede (eski dizi artık yok;
        // yeni bölge eski diziyle aynı önekle başlıyorsa bu önek de yeniden kullanılmış sayılır)
        EditStats {
            restart_byte: restart.pos,
            resync_byte: resync,
            rescanned_bytes: r.scanned_to - restart.pos,
            reused_prefix_tokens: restart.emitted,
            reused_suffix_tokens: reused_suffix,
            new_tokens,
            first_changed_token: restart.emitted,
            checkpoints: self.cks.len(),
            micros: t0.elapsed().as_secs_f64() * 1e6,
        }
    }

    /// `lx` konumundan metin sonuna kadar besler (`base_tokens`: yeniden başlamadan önceki token
    /// sayısı). Eski checkpoint konumlarında (yeni koordinata taşınmış) tam durum eşitliği dener.
    fn run(&self, mut lx: Lexer, base_tokens: usize, mut cks: Vec<Ck>, old: Option<Old>) -> RunOut {
        let text = &self.text[..];
        let n = text.len() as u64;
        let v = self.tok.vocab();
        let seg = self.tok.config().seg;
        let mut scratch = Vec::new();
        let mut ids: Vec<u32> = Vec::new();
        let mut pos = lx.pos();
        let mut old = old;
        let mut ci = 0usize;
        let cand_pos = |o: &Old, i: usize| (o.cks[i].pos as i64 + o.delta) as u64;
        loop {
            let next_ck = (pos / self.every + 1) * self.every;
            let next_cand = old.as_ref().and_then(|o| {
                while ci < o.cks.len() && cand_pos(o, ci) < pos {
                    ci += 1;
                }
                (ci < o.cks.len()).then(|| cand_pos(o, ci))
            });
            let target = next_ck.min(next_cand.unwrap_or(u64::MAX)).min(n);
            if target > pos {
                let mut sink = IdsSink(&mut ids);
                let mut ps = PieceSink { vocab: v, cfg: seg, src: text, base: 0, sink: &mut sink, scratch: std::mem::take(&mut scratch) };
                lx.feed_all(&text[pos as usize..target as usize], &mut ps);
                scratch = ps.scratch;
                pos = target;
            }
            if next_cand == Some(pos) {
                let o = old.as_mut().unwrap();
                if Self::synced(&lx, &o.cks[ci], text, pos, o) {
                    let c_emitted = o.cks[ci].emitted;
                    let tdelta = (base_tokens + ids.len()) as i64 - c_emitted as i64;
                    let udelta = lx.next_uid().wrapping_sub(o.cks[ci].uid_base);
                    let delta = o.delta;
                    cks.extend(o.cks.drain(ci..).map(|mut oc| {
                        oc.pos = (oc.pos as i64 + delta) as u64;
                        oc.uid_base = oc.uid_base.wrapping_add(udelta);
                        oc.emitted = (oc.emitted as i64 + tdelta) as usize;
                        oc
                    }));
                    return RunOut { ids, cks, sync: Some((pos, c_emitted)), scanned_to: pos };
                }
                ci += 1;
            }
            if pos == next_ck {
                cks.push(Ck { pos, key: lx.sync_key(), uid_base: lx.next_uid(), emitted: base_tokens + ids.len() });
            }
            if pos >= n {
                let mut sink = IdsSink(&mut ids);
                let mut ps = PieceSink { vocab: v, cfg: seg, src: text, base: 0, sink: &mut sink, scratch };
                lx.finish(&mut ps);
                return RunOut { ids, cks, sync: None, scanned_to: n };
            }
        }
    }

    /// Tam durum eşitliği: lexer anahtarı ve bekleyen parça baytları (eski konumdaki baytlar
    /// düzenleme sonrasındaysa kuyruk aynıdır; değilse eski pencereden karşılaştırılır).
    fn synced(lx: &Lexer, c: &Ck, text: &[u8], pos: u64, o: &Old) -> bool {
        if lx.sync_key() != c.key {
            return false;
        }
        let pend = (pos - lx.pending_start()) as usize;
        let (a, b) = (pos as usize, c.pos as usize);
        if a < pend || b < pend {
            return false;
        }
        if b - pend >= o.end {
            return true; // bekleyen baytlar tamamen değişmeyen kuyrukta
        }
        if b - pend < o.win0 || b > o.win0 + o.win.len() {
            return false; // pencere dışı: muhafazakâr
        }
        text[a - pend..a] == o.win[b - pend - o.win0..b - o.win0]
    }
}

/// Checkpoint anlık görüntüsü (önbellek yan dosyası): profil, aralık ve kanonik anahtarlar.
#[derive(Serialize, Deserialize)]
struct Snapshot {
    profile: String,
    plan: String,
    lang: Lang,
    lang_st: Status,
    every: u64,
    text_len: u64,
    n_ids: u64,
    cks: Vec<Ck>,
}

/// Anlık görüntü biçimi.
pub const SNAPSHOT_PROFILE: &str = "codex-edit-snapshot-v1";

impl IncrementalDoc {
    /// Checkpoint anlık görüntüsü (JSON). Metin ve kimlikler ayrıca saklanır.
    pub fn snapshot(&self) -> Vec<u8> {
        let s = Snapshot {
            profile: SNAPSHOT_PROFILE.into(),
            plan: self.tok.plan_hash(),
            lang: self.lang,
            lang_st: self.lang_st,
            every: self.every,
            text_len: self.text.len() as u64,
            n_ids: self.ids.len() as u64,
            cks: self.cks.clone(),
        };
        serde_json::to_vec(&s).expect("anlık görüntü serileşir")
    }

    /// Metin, kimlikler ve anlık görüntüden belgeyi kurar. Doğrulama: profil, plan özeti, dil,
    /// uzunluklar, checkpoint sırası/sınırları ve kimliklerin metni kayıpsız çözmesi.
    pub fn from_parts(tok: &Tokenizer, text: Vec<u8>, ids: Vec<u32>, snapshot: &[u8]) -> Result<IncrementalDoc, String> {
        let s: Snapshot = serde_json::from_slice(snapshot).map_err(|e| format!("anlık görüntü okunamadı: {e}"))?;
        if s.profile != SNAPSHOT_PROFILE {
            return Err(format!("anlık görüntü profili {} beklenmiyor", s.profile));
        }
        if s.plan != tok.plan_hash() {
            return Err("anlık görüntü başka bir plan özetine ait".into());
        }
        if s.text_len != text.len() as u64 || s.n_ids != ids.len() as u64 {
            return Err("anlık görüntü uzunlukları uyuşmuyor".into());
        }
        let ok = !s.cks.is_empty()
            && s.cks[0].pos == 0
            && s.cks[0].emitted == 0
            && s.cks.windows(2).all(|w| w[0].pos < w[1].pos && w[0].emitted <= w[1].emitted)
            && s.cks.iter().all(|c| c.pos <= s.text_len && c.emitted <= ids.len() && c.key.pos() == 0);
        if !ok {
            return Err("checkpoint dizisi geçersiz".into());
        }
        if tok.decode(&ids) != text {
            return Err("kimlikler metni çözmüyor".into());
        }
        Ok(IncrementalDoc { tok: tok.clone(), lang: s.lang, lang_st: s.lang_st, every: s.every.max(1), text, ids, cks: s.cks })
    }

    /// Metni ve kimlikleri devreder.
    pub fn into_parts(self) -> (Vec<u8>, Vec<u32>) {
        (self.text, self.ids)
    }
}

/// [`IncrementalDoc::edit`] için serbest işlev adı.
pub fn incremental_edit(doc: &mut IncrementalDoc, start: usize, end: usize, new: &[u8]) -> EditStats {
    doc.edit(start, end, new)
}
