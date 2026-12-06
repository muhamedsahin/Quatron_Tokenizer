//! `UnifiedVocab` üç hedef boyutu (`65_536`, `81_920`, `97_920`), hizalama,
//! ortak kontrol düzeni (`0..16`, `16..272`), `<think>`/`</think>` sözleşmesi ve JSON gidiş-dönüş testleri.

use quatron_core::control::{
    special_id, BOS, BYTE_BASE, CHAT_ASSISTANT, CHAT_SYSTEM, CHAT_USER, CLS, EOS, EOT, EXTRA_7,
    FIM_MIDDLE, FIM_PAD, FIM_PREFIX, FIM_SUFFIX, MASK, N_BASE, N_SPECIAL, PAD, ROLE_NAMES, SEP,
    SPECIALS, THINK_CLOSE_SURFACE, THINK_OPEN_SURFACE, UNK,
};
use quatron_core::router::DomainHint;
use quatron_core::tokenizer::QuatronTokenizer;
use quatron_core::unified::{RowKind, UnifiedVocab, ALIGN, TARGETS};

#[test]
fn shared_control_and_byte_layout_exact() {
    assert_eq!(N_SPECIAL, 16);
    assert_eq!(BYTE_BASE, 16);
    assert_eq!(N_BASE, 272);
    assert_eq!(
        [
            PAD, UNK, BOS, EOS, MASK, SEP, CLS, EOT, CHAT_USER, CHAT_ASSISTANT, CHAT_SYSTEM,
            FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX, FIM_PAD, EXTRA_7,
        ],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    );
    assert_eq!(SPECIALS[PAD as usize], "<pad>");
    assert_eq!(SPECIALS[EOT as usize], "<|endoftext|>");
    assert_eq!(ROLE_NAMES[CHAT_USER as usize], "<|user|>");
    assert_eq!(ROLE_NAMES[CHAT_ASSISTANT as usize], "<|assistant|>");
    assert_eq!(ROLE_NAMES[CHAT_SYSTEM as usize], "<|system|>");
    assert_eq!(ROLE_NAMES[FIM_PREFIX as usize], "<fim_prefix>");
    assert_eq!(ROLE_NAMES[FIM_MIDDLE as usize], "<fim_middle>");
    assert_eq!(ROLE_NAMES[FIM_SUFFIX as usize], "<fim_suffix>");
    assert_eq!(ROLE_NAMES[FIM_PAD as usize], "<fim_pad>");
    assert_eq!(ROLE_NAMES[EXTRA_7 as usize], "<extra_7>");
    assert_eq!(special_id("<|user|>"), Some(CHAT_USER));
    assert_eq!(special_id("<extra_0>"), Some(CHAT_USER));
    assert_eq!(special_id("<fim_prefix>"), Some(FIM_PREFIX));
}

#[test]
fn all_three_unified_targets_valid_and_aligned() {
    assert_eq!(TARGETS, [65_536, 81_920, 97_920]);
    let sample = b"<think>Merhaba</think> The quick brown fox\n```rust\nfn main() {}\n```\n$$\\frac{1}{2}$$";

    let mut hashes = Vec::new();
    for &target in &TARGETS {
        let tok = QuatronTokenizer::from_builtin_target(target).expect("birleşik hedef kurulmalı");
        let uv = tok.vocab();
        assert_eq!(uv.size, target);
        assert_eq!(uv.len(), target as usize);
        assert_eq!(target % ALIGN, 0, "128 hizalı olmalı");
        assert_eq!(uv.hash.len(), 64);
        assert_eq!(tok.plan_hash().len(), 64);
        hashes.push(uv.hash.clone());

        // Özel ve tek bayt yuvaları eksiksiz
        for id in 0..N_SPECIAL {
            assert_eq!(uv.kind(id), Some(RowKind::Control));
            assert!(uv.surface(id).is_empty(), "kontrol yuvası {id} decode edilmez");
        }
        for b in 0u8..=255 {
            let id = BYTE_BASE + b as u32;
            assert_eq!(uv.kind(id), Some(RowKind::Byte));
            assert_eq!(uv.surface(id), &[b]);
        }

        // Yedek maskesi ve tekilleştirme
        let mask = uv.reserved_mask();
        assert_eq!(mask.len(), target as usize);
        let st = uv.stats();
        assert!(st.shared_rows > 100, "target={target} için alanlar arası paylaşılan satırlar olmalı");
        let reserved_count = mask.iter().filter(|&&m| m != 0).count() as u32;
        assert_eq!(reserved_count, st.reserved.iter().sum::<u32>());

        // <think> / </think> garantili tek token sözleşmesi
        let open_id = uv.think_open_id().expect("<think> kimliği olmalı");
        let close_id = uv.think_close_id().expect("</think> kimliği olmalı");
        assert!(open_id >= N_BASE && open_id < target);
        assert!(close_id >= N_BASE && close_id < target);
        assert_eq!(uv.decode(&[open_id]).unwrap(), THINK_OPEN_SURFACE.as_bytes());
        assert_eq!(uv.decode(&[close_id]).unwrap(), THINK_CLOSE_SURFACE.as_bytes());

        // Kodlama hiçbir zaman Reserved kimliği üretmez ve %100 kayıpsızdır
        let ids = tok.encode_ids(sample, DomainHint::Auto);
        assert!(ids.contains(&open_id), "target={target}: <think> tek token üretilmeli");
        assert!(ids.contains(&close_id), "target={target}: </think> tek token üretilmeli");
        for &id in &ids {
            assert_eq!(mask[id as usize], 0, "Reserved kimlik {id} üretilemez");
        }
        assert_eq!(tok.decode(&ids).unwrap(), sample);
    }
    // Her hedefin benzersiz SHA-256 özeti vardır
    assert_ne!(hashes[0], hashes[1]);
    assert_ne!(hashes[1], hashes[2]);
}

#[test]
fn unified_vocab_json_save_load_roundtrip() {
    let dir = std::env::temp_dir().join(format!("quatron_test_uv_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("quatron-65536.json");

    let tok1 = QuatronTokenizer::from_builtin_target(65_536).unwrap();
    tok1.vocab().save(&path).unwrap();

    let uv2 = UnifiedVocab::load(&path).unwrap();
    assert_eq!(uv2.size, 65_536);
    assert_eq!(uv2.hash, tok1.vocab().hash);
    assert_eq!(uv2.think_open_id(), tok1.vocab().think_open_id());
    assert_eq!(uv2.think_close_id(), tok1.vocab().think_close_id());

    let tok2 = QuatronTokenizer::from_unified_file(&path).unwrap();
    assert_eq!(tok2.plan_hash(), tok1.plan_hash());

    let text = b"G\xc3\xb6zl\xc3\xbck\xc3\xa7\xc3\xbclerimizden hello world ```python\ndef f(x): return x + 1\n``` $12+34$";
    assert_eq!(tok1.encode_ids(text, DomainHint::Auto), tok2.encode_ids(text, DomainHint::Auto));

    let _ = std::fs::remove_dir_all(&dir);
}
