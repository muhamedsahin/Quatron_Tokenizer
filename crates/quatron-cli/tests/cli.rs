//! `quatron` CLI uçtan uca entegrasyon testleri.

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_quatron")
}

#[test]
fn cli_encode_decode_vectors_stream_build_corpus_verify_bench() {
    let dir = std::env::temp_dir().join(format!("quatron_cli_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let sample_path = dir.join("sample.txt");
    let sample = "<think>Plan</think>\nMerhaba dünya! We don't waste RAM.\n```python\ndef f(x): return x + 1\n```\n$$123 + 456$$\n";
    fs::write(&sample_path, sample).unwrap();

    // 1. encode --ids-only -> decode gidiş-dönüş
    let enc = Command::new(bin())
        .args(["encode", "--ids-only", sample_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(enc.status.success(), "encode başarısız: {}", String::from_utf8_lossy(&enc.stderr));
    let ids_str = String::from_utf8(enc.stdout).unwrap();

    let mut dec_cmd = Command::new(bin())
        .args(["decode", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    dec_cmd.stdin.as_mut().unwrap().write_all(ids_str.as_bytes()).unwrap();
    let dec = dec_cmd.wait_with_output().unwrap();
    assert!(dec.status.success());
    assert_eq!(String::from_utf8(dec.stdout).unwrap(), sample);

    // 2. vectors
    let vec_out = Command::new(bin())
        .args(["vectors", "--bos", "--eos", sample_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(vec_out.status.success());
    let vj: serde_json::Value = serde_json::from_slice(&vec_out.stdout).unwrap();
    assert_eq!(vj["nch"].as_u64(), Some(20));

    // 3. stream + checkpoint-at
    let st_out = Command::new(bin())
        .args([
            "stream",
            "--chunk",
            "7",
            "--checkpoint-at",
            "25",
            sample_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st_out.status.success(), "stream başarısız: {}", String::from_utf8_lossy(&st_out.stderr));
    let sj: serde_json::Value = serde_json::from_slice(&st_out.stdout).unwrap();
    assert_eq!(sj["matches_oneshot"].as_bool(), Some(true));
    assert_eq!(sj["checkpoint_restored"].as_bool(), Some(true));

    // 4. build-unified (65536)
    let uv_path = dir.join("u65536.json");
    let bu = Command::new(bin())
        .args(["build-unified", "--target", "65536", "--out", uv_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bu.status.success(), "build-unified başarısız: {}", String::from_utf8_lossy(&bu.stderr));
    assert!(uv_path.exists());

    // 5. encode-corpus + verify --replay
    let jsonl = dir.join("in.jsonl");
    fs::write(
        &jsonl,
        "{\"text\":\"Merhaba!\",\"domain\":\"tr\"}\n{\"text\":\"Hello world!\",\"domain\":\"en\"}\n",
    )
    .unwrap();
    let shards_dir = dir.join("shards");
    let ec = Command::new(bin())
        .args([
            "encode-corpus",
            "--input",
            jsonl.to_str().unwrap(),
            "--out",
            shards_dir.to_str().unwrap(),
            "--docs-per-shard",
            "1",
        ])
        .output()
        .unwrap();
    assert!(ec.status.success(), "encode-corpus başarısız: {}", String::from_utf8_lossy(&ec.stderr));

    let vf = Command::new(bin())
        .args(["verify", shards_dir.to_str().unwrap(), "--replay"])
        .output()
        .unwrap();
    assert!(vf.status.success(), "verify başarısız: {}", String::from_utf8_lossy(&vf.stderr));

    // 6. bench --json
    let bm = Command::new(bin())
        .args(["bench", "--repeat", "1", "--json", sample_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bm.status.success(), "bench başarısız: {}", String::from_utf8_lossy(&bm.stderr));
    let bj: serde_json::Value = serde_json::from_slice(&bm.stdout).unwrap();
    assert_eq!(bj["lossless"].as_bool(), Some(true));
    assert!(bj["single_thread_mb_s"].as_f64().unwrap() > 0.0);

    let _ = fs::remove_dir_all(&dir);
}
