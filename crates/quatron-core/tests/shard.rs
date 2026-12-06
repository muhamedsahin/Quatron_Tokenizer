//! `KOKTEN2S` atomik parça yazıcısı, `--resume`, `verify --replay`, bozulma yakalama ve `ShardSampler` testleri.

use quatron_core::shard::{encode_corpus, verify_corpus, CorpusConfig, ShardSampler};
use quatron_core::tokenizer::QuatronTokenizer;
use quatron_core::UNCH;
use std::fs;
use std::path::PathBuf;

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("quatron_shard_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn corpus_encode_verify_replay_resume_and_sampler() {
    let tok = QuatronTokenizer::builtin();
    let dir = temp_dir("full");
    let in_jsonl = dir.join("corpus.jsonl");
    let out_dir = dir.join("shards");

    let lines = [
        r#"{"text": "Merhaba dünya! Gözlükçülerimizden kitaplar aldık.", "domain": "tr"}"#,
        r#"{"text": "We don't allocate strings on the hot path.", "domain": "en"}"#,
        r#"{"text": "def f(x):\n    return x * 2 + 1\n", "domain": "python"}"#,
        r#"{"text": "Karma metin: ```rust\nfn main() {}\n``` ve $$\\frac{1}{2} + 123$$.", "domain": "auto"}"#,
        r#"{"text": "Türkiye'deki yazılımcılar için hızlı tokenizer.\n```bash\necho hi\n```", "domain": "auto"}"#,
    ];
    fs::write(&in_jsonl, lines.join("\n")).unwrap();

    let cfg = CorpusConfig {
        docs_per_shard: 2,
        with_vectors: true,
        bos: false,
        eos: true,
        resume: false,
        ..Default::default()
    };
    let m1 = encode_corpus(&tok, &in_jsonl, &out_dir, &cfg).unwrap();
    assert_eq!(m1.docs, 5);
    assert_eq!(m1.shards.len(), 3);
    assert_eq!(m1.nch, UNCH);

    // Replay doğrulaması: kanallar kimliklerden bit-bit yeniden üretilir
    let mv = verify_corpus(&tok, &out_dir, true).unwrap();
    assert_eq!(mv.tokens, m1.tokens);

    // --resume mevcut geçerli parçaları atlayıp aynı manifesti döndürür
    let mut cfg_resume = cfg.clone();
    cfg_resume.resume = true;
    let m2 = encode_corpus(&tok, &in_jsonl, &out_dir, &cfg_resume).unwrap();
    assert_eq!(m2.tokens, m1.tokens);
    assert_eq!(m2.shards.len(), m1.shards.len());
    for (a, b) in m1.shards.iter().zip(&m2.shards) {
        assert_eq!(a.sha256, b.sha256);
    }

    // ShardSampler deterministik şekil ve tekrarlanabilirlik
    let sampler = ShardSampler::open(&out_dir).unwrap();
    let b1 = sampler.sample(4, 16, 42, 0).unwrap();
    let b2 = sampler.sample(4, 16, 42, 0).unwrap();
    let b3 = sampler.sample(4, 16, 42, 1).unwrap();
    assert_eq!(b1.ids.len(), 4 * 16);
    assert_eq!(b1.value.len(), 4 * 16 * UNCH);
    assert_eq!(b1.status.len(), 4 * 16 * UNCH);
    assert_eq!(b1.ids, b2.ids);
    assert_eq!(b1.value, b2.value);
    assert_ne!(b1.ids, b3.ids);

    // Bit bozulması yakalanmalı
    let shard0 = out_dir.join(&m1.shards[0].file);
    let mut raw = fs::read(&shard0).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    fs::write(&shard0, &raw).unwrap();
    assert!(verify_corpus(&tok, &out_dir, false).is_err(), "bozuk parça yakalanmalı");

    let _ = fs::remove_dir_all(&dir);
}
