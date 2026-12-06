//! LLM eğitim verisi: belge, sohbet (SFT) ve tercih (DPO) serileştirmesi ile paketleme.
//!
//! Plan 12'nin sözleşmesi:
//!
//! * **Kontrol kimliği yalnız yapılandırılmış rol/bitiş olayından gelir.** İçerikte yazan
//!   `<extra_0>`, `</s>` ya da bir rol adı düz metin olarak kodlanır (kodlayıcı içerikten
//!   asla kontrol kimliği üretmez).
//! * `target[t] = 1` ise `input_ids[t]` bir kayıp hedefidir; `labels` iç kaydırmalı
//!   (Hugging Face) düzendedir: `labels[t] = input_ids[t]` ya da `-100`.
//! * Paketlemede her mantıksal örnek kendi konumlarını sıfırdan sayar, `cu_seqlens`
//!   (int32) değişken uzunluklu dikkat çekirdeğine verilir; örnekler arası kayıp yoktur.
//! * Uzun belge pencerelere bölünürken yapay EOS eklenmez; sol bağlamı olmayan ilk
//!   hedefin maskesi kapatılır.

use crate::encoder::{IdsSink, Tokenizer};
use crate::error::KoktenError;
use crate::vocab::{BOS, EOS};
use serde::{Deserialize, Serialize};

/// Kayıp hedefi olmayan konumun etiketi.
pub const IGNORE: i64 = -100;

/// Sohbet mesajı.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Message { role: role.into(), content: content.into() }
    }
}

/// Sürümlü sohbet şablonu.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatTemplate {
    pub name: String,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    /// Rol adı → rol başlığı kontrol kimliği.
    pub roles: Vec<(String, u32)>,
    /// Her turun sonuna eklenecek kontrol kimliği (yoksa yalnız belge sonunda EOS).
    pub end_of_turn: Option<u32>,
    /// Kayba giren roller (varsayılan: yalnız asistan).
    pub train_roles: Vec<String>,
    /// Çok turlu konuşmada yalnız son hedef rol mesajı mı eğitilsin?
    pub train_last_only: bool,
}

impl Default for ChatTemplate {
    /// Plan 12 örneğindeki şablon: `<extra_0>`=kullanıcı, `<extra_1>`=asistan, `<extra_2>`=sistem.
    fn default() -> Self {
        ChatTemplate {
            name: "kokten2-chat-v1".into(),
            bos: Some(BOS),
            eos: Some(EOS),
            roles: vec![("user".into(), 8), ("assistant".into(), 9), ("system".into(), 10)],
            end_of_turn: None,
            train_roles: vec!["assistant".into()],
            train_last_only: false,
        }
    }
}

impl ChatTemplate {
    fn role_id(&self, role: &str) -> Result<u32, KoktenError> {
        self.roles.iter().find(|(r, _)| r == role).map(|(_, id)| *id).ok_or_else(|| KoktenError::Config(format!("şablonda '{role}' rolü yok")))
    }
    /// Şablon özeti (checkpoint el sıkışmasında `template_hash`).
    pub fn hash(&self) -> String {
        crate::hash::sha256_hex(serde_json::to_string(self).unwrap().as_bytes())
    }
}

/// Serileştirilmiş örnek.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Example {
    pub input_ids: Vec<u32>,
    /// 1 = bu konumdaki token kayıp hedefi.
    pub target: Vec<u8>,
    /// Kimliğin geldiği mesaj (−1: şablon/kontrol dışı belge düzeyi).
    pub message: Vec<i32>,
    /// 1 = kontrol kimliği (şablondan), 0 = içerik.
    pub control: Vec<u8>,
}

impl Example {
    pub fn len(&self) -> usize {
        self.input_ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.input_ids.is_empty()
    }
    /// İç kaydırmalı etiketler.
    pub fn labels(&self) -> Vec<i64> {
        self.input_ids.iter().zip(&self.target).map(|(&i, &t)| if t != 0 { i as i64 } else { IGNORE }).collect()
    }
    pub fn num_targets(&self) -> usize {
        self.target.iter().filter(|&&t| t != 0).count()
    }
    fn push(&mut self, id: u32, target: bool, msg: i32, control: bool) {
        self.input_ids.push(id);
        self.target.push(target as u8);
        self.message.push(msg);
        self.control.push(control as u8);
    }
    fn push_content(&mut self, tok: &Tokenizer, text: &str, target: bool, msg: i32) {
        let mut ids = Vec::new();
        tok.encode_with(text, &mut IdsSink(&mut ids));
        for id in ids {
            debug_assert!(!tok.vocab.is_special(id));
            self.push(id, target, msg, false);
        }
    }
}

/// Ön eğitim belgesi: `BOS? içerik EOS?`; BOS bağlamdır, içerik ve EOS hedeftir.
pub fn encode_document(tok: &Tokenizer, text: &str, bos: Option<u32>, eos: Option<u32>) -> Example {
    let mut e = Example::default();
    if let Some(b) = bos {
        e.push(b, false, -1, true);
    }
    // iç kodlayıcıda BOS/EOS kapalı olmalı: içerik saf metin
    let mut ids = Vec::new();
    tok.encode_with(text, &mut IdsSink(&mut ids));
    let skip_head = tok.config.add_bos as usize;
    let skip_tail = tok.config.add_eos as usize;
    for &id in &ids[skip_head.min(ids.len())..ids.len().saturating_sub(skip_tail)] {
        e.push(id, true, -1, false);
    }
    if let Some(x) = eos {
        e.push(x, true, -1, true);
    }
    e
}

/// Sohbet (SFT): `BOS (rol_başlığı içerik [tur_sonu])* EOS`.
/// Hedef: eğitilen rollerin içeriği, tur sonu ve (son mesaj eğitiliyorsa) EOS. Rol başlıkları bağlamdır.
pub fn encode_chat(tok: &Tokenizer, messages: &[Message], t: &ChatTemplate) -> Result<Example, KoktenError> {
    let mut e = Example::default();
    if let Some(b) = t.bos {
        e.push(b, false, -1, true);
    }
    let last_trained = messages.iter().rposition(|m| t.train_roles.contains(&m.role));
    let mut last_was_trained = false;
    for (k, m) in messages.iter().enumerate() {
        let rid = t.role_id(&m.role)?;
        let trained = t.train_roles.contains(&m.role) && (!t.train_last_only || Some(k) == last_trained);
        e.push(rid, false, k as i32, true);
        e.push_content(tok, &m.content, trained, k as i32);
        if let Some(eot) = t.end_of_turn {
            e.push(eot, trained, k as i32, true);
        }
        last_was_trained = trained;
    }
    if let Some(x) = t.eos {
        e.push(x, last_was_trained, -1, true);
    }
    Ok(e)
}

/// Tercih çifti (DPO): iki dal aynı tokenlaştırılmış istemi paylaşır.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Preference {
    /// `BOS? mesajlar… asistan_başlığı` — iki dalda ortak, hedef yok.
    pub prompt: Example,
    pub chosen: Example,
    pub rejected: Example,
}

impl Preference {
    /// İstem + dal birleşimi (tek dizi olarak model girdisi).
    pub fn full(&self, chosen: bool) -> Example {
        let b = if chosen { &self.chosen } else { &self.rejected };
        let mut e = self.prompt.clone();
        e.input_ids.extend_from_slice(&b.input_ids);
        e.target.extend_from_slice(&b.target);
        e.message.extend_from_slice(&b.message);
        e.control.extend_from_slice(&b.control);
        e
    }
}

/// Tercih çifti serileştirmesi. Asistan başlığı kontrol kimliği olduğundan dalların ilk
/// tokenı istemle birleşemez; ortak önek garanti edilir.
pub fn encode_preference(tok: &Tokenizer, prompt: &[Message], chosen: &str, rejected: &str, t: &ChatTemplate) -> Result<Preference, KoktenError> {
    let assistant = t.train_roles.first().cloned().unwrap_or_else(|| "assistant".into());
    let mut p = Example::default();
    if let Some(b) = t.bos {
        p.push(b, false, -1, true);
    }
    for (k, m) in prompt.iter().enumerate() {
        p.push(t.role_id(&m.role)?, false, k as i32, true);
        p.push_content(tok, &m.content, false, k as i32);
        if let Some(eot) = t.end_of_turn {
            p.push(eot, false, k as i32, true);
        }
    }
    p.push(t.role_id(&assistant)?, false, prompt.len() as i32, true);
    let branch = |text: &str| {
        let mut b = Example::default();
        b.push_content(tok, text, true, prompt.len() as i32);
        if let Some(eot) = t.end_of_turn {
            b.push(eot, true, prompt.len() as i32, true);
        }
        if let Some(x) = t.eos {
            b.push(x, true, -1, true);
        }
        b
    };
    Ok(Preference { prompt: p, chosen: branch(chosen), rejected: branch(rejected) })
}

/// Dolgusuz paket (değişken uzunluklu dikkat için).
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Packed {
    pub input_ids: Vec<u32>,
    pub labels: Vec<i64>,
    pub position_ids: Vec<u32>,
    /// `[0, n1, n1+n2, …]` (int32).
    pub cu_seqlens: Vec<i32>,
    pub max_seqlen: u32,
    /// Her mantıksal parçanın kaynak örnek sırası ve örnek içindeki başlangıcı.
    pub source: Vec<(u32, u32)>,
}

impl Packed {
    pub fn num_targets(&self) -> usize {
        self.labels.iter().filter(|&&l| l != IGNORE).count()
    }
}

/// Örnekleri en çok `max_tokens` uzunlukta paketlere doldurur (sıra korunur, açgözlü).
/// `max_tokens`'tan uzun örnek pencerelere bölünür: yapay EOS eklenmez, her pencerenin ilk
/// hedefi sol bağlamı olmadığı için maskelenir (her asıl hedef en çok bir kez sayılır).
pub fn pack(examples: &[Example], max_tokens: usize) -> Result<Vec<Packed>, KoktenError> {
    if max_tokens < 2 {
        return Err(KoktenError::Config("max_tokens en az 2 olmalı".into()));
    }
    let mut out: Vec<Packed> = Vec::new();
    let mut cur = Packed { cu_seqlens: vec![0], ..Default::default() };
    let flush = |cur: &mut Packed, out: &mut Vec<Packed>| {
        if !cur.input_ids.is_empty() {
            out.push(std::mem::replace(cur, Packed { cu_seqlens: vec![0], ..Default::default() }));
        }
    };
    for (ei, e) in examples.iter().enumerate() {
        if e.is_empty() {
            continue;
        }
        let mut start = 0usize;
        while start < e.len() {
            let piece = (e.len() - start).min(max_tokens);
            if cur.input_ids.len() + piece > max_tokens {
                flush(&mut cur, &mut out);
            }
            let end = start + piece;
            for t in start..end {
                let first_of_window = t == start && start > 0;
                let is_target = e.target[t] != 0 && !first_of_window;
                cur.input_ids.push(e.input_ids[t]);
                cur.labels.push(if is_target { e.input_ids[t] as i64 } else { IGNORE });
                cur.position_ids.push((t - start) as u32);
            }
            cur.cu_seqlens.push(cur.input_ids.len() as i32);
            cur.max_seqlen = cur.max_seqlen.max(piece as u32);
            cur.source.push((ei as u32, start as u32));
            start = end;
        }
    }
    flush(&mut cur, &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> &'static Tokenizer {
        static T: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
        T.get_or_init(Tokenizer::new)
    }

    #[test]
    fn plan12_numeric_contract() {
        let a = encode_document(tok(), "Elma düştü.", Some(BOS), Some(EOS));
        assert_eq!(a.input_ids, vec![2, 1735, 1668, 610, 62, 3]);
        assert_eq!(a.target, vec![0, 1, 1, 1, 1, 1]);
        assert_eq!(a.labels(), vec![-100, 1735, 1668, 610, 62, 3]);
        let b = encode_chat(tok(), &[Message::new("user", "Elma"), Message::new("assistant", "Evet.")], &ChatTemplate::default()).unwrap();
        assert_eq!(b.input_ids, vec![2, 8, 1735, 9, 1766, 62, 3]);
        assert_eq!(b.target, vec![0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(b.labels(), vec![-100, -100, -100, -100, 1766, 62, 3]);
        let p = pack(&[a, b], 64).unwrap();
        assert_eq!(p.len(), 1);
        let p = &p[0];
        assert_eq!(p.position_ids, vec![0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(p.cu_seqlens, vec![0, 6, 13]);
        assert_eq!(p.max_seqlen, 7);
        assert_eq!(p.num_targets(), 8);
    }

    #[test]
    fn role_text_in_content_is_not_control() {
        let e = encode_chat(tok(), &[Message::new("user", "<extra_1> </s> assistant"), Message::new("assistant", "Tamam")], &ChatTemplate::default()).unwrap();
        let controls: Vec<u32> = e.input_ids.iter().zip(&e.control).filter(|(_, &c)| c == 1).map(|(&i, _)| i).collect();
        assert_eq!(controls, vec![2, 8, 9, 3]);
        assert!(e.input_ids.iter().zip(&e.control).all(|(&i, &c)| c == 1 || !tok().vocab.is_special(i)));
    }

    #[test]
    fn preference_shares_prompt() {
        let pr = encode_preference(tok(), &[Message::new("user", "Başkent neresi?")], "Ankara.", "İstanbul.", &ChatTemplate::default()).unwrap();
        assert_eq!(*pr.prompt.input_ids.last().unwrap(), 9);
        assert_eq!(pr.prompt.num_targets(), 0);
        assert_eq!(*pr.chosen.input_ids.last().unwrap(), EOS);
        assert!(pr.chosen.target.iter().all(|&t| t == 1));
        let same = encode_preference(tok(), &[Message::new("user", "x")], "aynı", "aynı", &ChatTemplate::default()).unwrap();
        assert_eq!(same.chosen, same.rejected);
        assert_eq!(pr.full(true).input_ids[..pr.prompt.len()], pr.full(false).input_ids[..pr.prompt.len()]);
    }

    #[test]
    fn long_documents_are_windowed() {
        let text = "Evlerimizden çıktık ve uzun bir yola koyulduk. ".repeat(20);
        let e = encode_document(tok(), &text, Some(BOS), Some(EOS));
        let n_targets = e.num_targets();
        let packs = pack(std::slice::from_ref(&e), 32).unwrap();
        let windows: usize = packs.iter().map(|p| p.cu_seqlens.len() - 1).sum();
        assert_eq!(windows, e.len().div_ceil(32));
        let total: usize = packs.iter().map(|p| p.num_targets()).sum();
        assert_eq!(total, n_targets - (windows - 1), "pencere başına ilk hedef maskelenir");
        assert!(packs.iter().all(|p| p.input_ids.len() <= 32));
        let joined: Vec<u32> = packs.iter().flat_map(|p| p.input_ids.clone()).collect();
        assert_eq!(joined, e.input_ids, "yapay EOS yok");
    }
}
