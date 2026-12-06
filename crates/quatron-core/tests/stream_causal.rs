//! Nedensel akış (`Stream`) bit-eşitliği, rastgele bayt bölmesi, `checkpoint/restore`,
//! ve `available_at <= t` sıfır gelecek sızıntısı doğrulama testleri.

use codex_core::Lang;
use quatron_core::hash::Rng;
use quatron_core::router::{DomainHint, Route};
use quatron_core::stream::{Stream, StreamOptions};
use quatron_core::tokenizer::{QuatronTokenizer, VectorOptions};

const STREAM_MIXED: &[u8] = b"<think>Ak\xc4\xb1\xc5\x9f testi ba\xc5\x9fl\xc4\xb1yor.</think>\n\
T\xc3\xbcrkiye'deki geli\xc5\x9ftiriciler kitaplar\xc4\xb1ndan okuyor.\n\
We don't look ahead past the current token.\n\
```python\n\
def foo(x):\n\
    return x * 2 + 123\n\
```\n\
Form\xc3\xbcl: $$\\frac{1}{2} + 456$$ ve $a + 789$ ve \\(u+v\\) ve \\[w=1\\].\n";

fn stream_encode_with_splits(
    tok: &QuatronTokenizer,
    data: &[u8],
    hint: DomainHint,
    opts: StreamOptions,
    splits: &[usize],
) -> Vec<u32> {
    let mut st = Stream::new(tok, hint, opts);
    let mut out = Vec::new();
    let mut pos = 0;
    for &sz in splits {
        if pos >= data.len() {
            break;
        }
        let end = (pos + sz).min(data.len());
        st.push_bytes(&data[pos..end], &mut out).unwrap();
        pos = end;
    }
    if pos < data.len() {
        st.push_bytes(&data[pos..], &mut out).unwrap();
    }
    st.finish_document(&mut out).unwrap();
    out
}

#[test]
fn stream_byte_by_byte_and_random_chunks_equal_oneshot() {
    let tok = QuatronTokenizer::builtin();
    let cases: &[(&[u8], DomainHint)] = &[
        (STREAM_MIXED, DomainHint::Auto),
        (
            "Gözlükçülerimizden kitapları   aldık.\nYeni satır\tsekme  sonu ".as_bytes(),
            DomainHint::Tr,
        ),
        (b"We don't allocate strings; it's fast and lossless!\nNext line.".as_slice(), DomainHint::En),
        (b"fn main() {\n    let x = foo(1, 2);\n    println!(\"{x}\");\n}\n".as_slice(), DomainHint::Code(Lang::Rust)),
        (b"def f(a, b):\n    return a + b\n".as_slice(), DomainHint::Code(Lang::Python)),
        (b"\\frac{123}{456} + \\sqrt{789}".as_slice(), DomainHint::Math),
    ];

    let mut rng = Rng::new(0xC0DE_1234_5678_9ABC);
    for (ci, &(data, hint)) in cases.iter().enumerate() {
        let oneshot = tok.encode_ids(data, hint);

        // 1) 1 baytlık bölme
        let ones = vec![1usize; data.len()];
        let got_1b = stream_encode_with_splits(&tok, data, hint, StreamOptions::default(), &ones);
        assert_eq!(got_1b, oneshot, "vaka #{ci} ({:?}): 1-bayt akış tek seferden farklı", hint);

        // 2) 40 rastgele bölme
        for trial in 0..40 {
            let mut splits = Vec::new();
            let mut rem = data.len();
            while rem > 0 {
                let s = (rng.below(19) + 1) as usize;
                splits.push(s);
                rem = rem.saturating_sub(s);
            }
            let got = stream_encode_with_splits(&tok, data, hint, StreamOptions::default(), &splits);
            assert_eq!(got, oneshot, "vaka #{ci} deneme #{trial}: rastgele akış tek seferden farklı");
        }
    }
}

#[test]
fn stream_checkpoint_restore_bit_identical_and_rejects_corrupt_or_foreign() {
    let tok = QuatronTokenizer::builtin();
    let opts = StreamOptions { bos: true, eos: true };

    for &(data, hint) in &[
        (STREAM_MIXED, DomainHint::Auto),
        ("Kitaplarımızdan örnekler alıyoruz.".as_bytes(), DomainHint::Tr),
        (b"We don't break causality across checkpoints.".as_slice(), DomainHint::En),
        (b"pub fn calc(x: i32) -> i32 { x * 3 + 1 }".as_slice(), DomainHint::Code(Lang::Rust)),
        (b"\\int_0^1 x^2 dx = \\frac{1}{3}".as_slice(), DomainHint::Math),
    ] {
        let mut ref_ids = vec![quatron_core::BOS];
        tok.encode_ids_into(data, hint, &mut ref_ids);
        ref_ids.push(quatron_core::EOS);

        for cut_frac in [1usize, 3, 5, 7] {
            let cut = (data.len() * cut_frac) / 8;
            let mut st = Stream::new(&tok, hint, opts);
            let mut out = Vec::new();
            st.push_bytes(&data[..cut], &mut out).unwrap();

            let blob = st.checkpoint();

            // Bozuk checkpoint reddedilmeli
            let mut bad = blob.clone();
            let mid = bad.len() / 2;
            bad[mid] ^= 0xFF;
            assert!(Stream::restore(&tok, &bad).is_err(), "bozuk checkpoint reddedilmeli");

            // Farklı sözlük reddedilmeli
            if cut_frac == 1 && matches!(hint, DomainHint::Auto) {
                let other = QuatronTokenizer::from_builtin_target(65_536).unwrap();
                assert!(Stream::restore(&other, &blob).is_err(), "farklı sözlük reddedilmeli");
            }

            // Geri yükleyip kalan baytları besle
            let mut st2 = Stream::restore(&tok, &blob).unwrap();
            st2.push_bytes(&data[cut..], &mut out).unwrap();
            st2.finish_document(&mut out).unwrap();
            assert_eq!(out, ref_ids, "checkpoint/restore ({:?}, cut={cut}) tek seferden farklı", hint);
        }
    }
}

#[test]
fn strict_causality_available_at_le_t_and_zero_future_leakage() {
    let tok = QuatronTokenizer::builtin();

    // 1) Tüm kapanan birimlerde available_at <= T garantisi
    let v = tok.encode_vectors(STREAM_MIXED, DomainHint::Auto, VectorOptions::default());
    let total_t = v.len() as u32;
    assert!(!v.units.is_empty());
    for u in &v.units {
        assert!(
            u.available_at <= total_t,
            "nedensellik ihlali: available_at={} > T={total_t}",
            u.available_at
        );
    }

    // 2) Sıfır gelecek sızıntısı: aynı token öneki farklı geleceklerle gözlemlendiğinde
    // önek boyunca üretilen kanal satırları ve kapanan birimler BİT DÜZEYİNDE aynıdır!
    let pairs: &[(&[u8], &[u8], DomainHint)] = &[
        // Kodda klasik `foo` vs `foo(` (gelecek `(` önceki `foo` satırını değiştiremez!)
        (b"let x = foo + 1;", b"let x = foo(1, 2);", DomainHint::Code(Lang::Rust)),
        // Türkçe'de aynı önek + farklı gelecek sözcük
        (
            "Evlerimizden aldık ".as_bytes(),
            "Evlerimizden aldık kitapları okuduk.".as_bytes(),
            DomainHint::Tr,
        ),
        // İngilizce'de aynı önek + farklı gelecek
        (
            b"The quick brown fox ",
            b"The quick brown fox jumps over the lazy dog.",
            DomainHint::En,
        ),
        // Karışık belgede önek + farklı gelecek blok
        (
            b"Merhaba d\xc3\xbcnya!\n",
            b"Merhaba d\xc3\xbcnya!\n```python\ndef f(x): return x\n```\n$$1+2$$",
            DomainHint::Auto,
        ),
    ];

    for (pi, &(a, b, hint)) in pairs.iter().enumerate() {
        let va = tok.encode_vectors(a, hint, VectorOptions::default());
        let vb = tok.encode_vectors(b, hint, VectorOptions::default());
        let common = va
            .ids
            .iter()
            .zip(&vb.ids)
            .zip(va.routes.iter().zip(&vb.routes))
            .take_while(|((ia, ib), (ra, rb))| ia == ib && ra == rb)
            .count();
        assert!(common >= 2, "çift #{pi}: ortak önek çok kısa ({common})");
        for t in 0..common {
            assert_eq!(
                va.row(t),
                vb.row(t),
                "gelecek sızıntısı tespit edildi! çift #{pi}, token t={t}"
            );
        }
    }

    // 3) Akış içi `observe_token` checkpoint/restore ile bit düzeyinde aynıdır
    let off = tok.encode_offsets(STREAM_MIXED, DomainHint::Auto);
    let mut s_full = Stream::new(&tok, DomainHint::Auto, StreamOptions::default());
    let mut rows_full = Vec::new();
    for (&id, &r) in off.ids.iter().zip(&off.routes) {
        let o = s_full.observe_token(id, r);
        for u in &o.units {
            assert!(u.available_at < off.ids.len() as u32);
        }
        rows_full.push(o.row);
    }

    let cut = off.ids.len() / 2;
    let mut s_split = Stream::new(&tok, DomainHint::Auto, StreamOptions::default());
    let mut rows_split = Vec::new();
    for (&id, &r) in off.ids[..cut].iter().zip(&off.routes[..cut]) {
        rows_split.push(s_split.observe_token(id, r).row);
    }
    let ckpt = s_split.checkpoint();
    let mut s_resumed = Stream::restore(&tok, &ckpt).unwrap();
    for (&id, &r) in off.ids[cut..].iter().zip(&off.routes[cut..]) {
        rows_split.push(s_resumed.observe_token(id, r).row);
    }
    assert_eq!(rows_full, rows_split, "observe_token checkpoint/restore uyuşmalı");

    // Tek tek observe_token sonucu encode_vectors kanal tensörüyle özdeş
    for (t, r) in rows_full.iter().enumerate() {
        assert_eq!(*r, v.row(t), "observe_token(t={t}) != encode_vectors(t={t})");
    }
    let _ = Route::En;
}
