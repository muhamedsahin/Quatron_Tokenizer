//! QuatronTokenizer Rust Quickstart Example (`cargo run --release -p quatron-core --example quickstart`).

use quatron_core::{Doc, DomainHint, QuatronTokenizer, Stream, StreamOptions, VectorOptions, UNCH};

fn main() -> quatron_core::Result<()> {
    // 1. Build tokenizer from built-in target (65_536, 81_920, or 97_920)
    let tok = QuatronTokenizer::from_builtin_target(65_536)?;
    println!("Vocab: {} ({} tokens)", tok.vocab().name, tok.vocab_size());

    // 2. Encode mixed TR + EN + Code + LaTeX Math + <think>
    let sample = concat!(
        "<think>Planlama yapalım.</think>\n",
        "Merhaba dünya! Türkiye'deki geliştiriciler test yazıyor.\n",
        "Zero-copy routing keeps memory overhead low.\n",
        "```rust\npub fn add(a: u32, b: u32) -> u32 { a + b }\n```\n",
        "Formül: $$\\frac{1}{2} + 12345$$"
    );
    let vec = tok.encode_vectors(
        sample.as_bytes(),
        DomainHint::Auto,
        VectorOptions { bos: true, eos: true },
    );
    let inner_ids = &vec.ids[1..vec.ids.len() - 1];
    assert_eq!(tok.decode(inner_ids)?, sample.as_bytes());
    println!(
        "Encoded {} bytes -> {} tokens ({}x{} causal channels, {} closed units)",
        sample.len(),
        vec.len(),
        vec.len(),
        UNCH,
        vec.units.len()
    );

    // 3. Parallel batch encoding via Rayon
    let docs = [
        Doc::new(b"Merhaba T\xc3\xbcrkiye!"),
        Doc::new(b"Fast multilingual tokenization."),
        Doc::with_hint(b"def f(x): return x * 2", DomainHint::parse("python").unwrap_or(DomainHint::Auto)),
    ];
    let (flat_ids, offsets) = tok.encode_batch_flat(&docs);
    println!("Batch encoded {} docs -> {} total tokens (offsets={:?})", docs.len(), flat_ids.len(), offsets);

    // 4. Streaming with binary checkpoint/restore
    let raw = sample.as_bytes();
    let mid = raw.len() / 2;
    let mut st = Stream::new(&tok, DomainHint::Auto, StreamOptions::default());
    let mut streamed = Vec::new();
    st.push_bytes(&raw[..mid], &mut streamed)?;
    let ckpt = st.checkpoint();

    let mut st2 = Stream::restore(&tok, &ckpt)?;
    st2.push_bytes(&raw[mid..], &mut streamed)?;
    st2.finish_document(&mut streamed)?;
    assert_eq!(streamed.as_slice(), inner_ids);
    println!("Streaming + checkpoint/restore matched bit-for-bit!");

    Ok(())
}
