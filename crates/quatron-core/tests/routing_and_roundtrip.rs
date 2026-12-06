//! Çok-alanlı yönlendirme (TR + EN + 22 dil Kod + LaTeX Math + `<think>`),
//! tek-basamaklı matematik aritmetiği, `%100` bayt kayıpsızlık ve `rayon` paralellik testleri.

use codex_core::Lang;
use quatron_core::control::{BOS, EOS};
use quatron_core::hash::Rng;
use quatron_core::router::{DomainHint, DomainId, Route};
use quatron_core::tokenizer::{Doc, QuatronTokenizer, VectorOptions};

const MIXED_FIXTURE: &[u8] = b"<think>Bu belge T\xc3\xbcrk\xc3\xa7e, English, kod ve matematik i\xc3\xa7erir.</think>\n\
Merhaba d\xc3\xbcnya! T\xc3\xbcrkiye'deki g\xc3\xb6zl\xc3\xbck\xc3\xa7\xc3\xbclerimizden \xc3\xb6rnekler.\n\
We don't allocate extra strings while tokenizing English prose.\n\
```python\n\
def add(a: int, b: int) -> int:\n\
    return a + b\n\
```\n\
```rust\n\
pub fn sum(xs: &[u32]) -> u32 { xs.iter().sum() }\n\
```\n\
```powershell\n\
Get-ChildItem -Recurse | Select-Object -First 5\n\
```\n\
```bash\n\
set -euo pipefail && echo \"ok\"\n\
```\n\
Blok matematik: $$\\frac{1}{2} + 12345 = 12345.5$$ ve sat\xc4\xb1r i\xc3\xa7i $x^2 + 9876$ ile \\(a+b\\) ve \\[E=mc^2\\].\n";

#[test]
fn mixed_document_routes_all_domains_and_roundtrips() {
    let tok = QuatronTokenizer::builtin();
    let off = tok.encode_offsets(MIXED_FIXTURE, DomainHint::Auto);

    // %100 kayıpsız gidiş-dönüş
    assert_eq!(tok.decode(&off.ids).unwrap(), MIXED_FIXTURE);
    assert_eq!(off.ids, tok.encode_ids(MIXED_FIXTURE, DomainHint::Auto));

    // Tüm hedef alanlar yönlendirilmiş olmalı
    assert!(off.routes.contains(&Route::ThinkOpen), "ThinkOpen bekleniyordu");
    assert!(off.routes.contains(&Route::ThinkClose), "ThinkClose bekleniyordu");
    assert!(off.routes.contains(&Route::Tr), "Route::Tr bekleniyordu");
    assert!(off.routes.contains(&Route::En), "Route::En bekleniyordu");
    assert!(off.routes.contains(&Route::Code(Lang::Python)), "Python bloğu bekleniyordu");
    assert!(off.routes.contains(&Route::Code(Lang::Rust)), "Rust bloğu bekleniyordu");
    assert!(off.routes.contains(&Route::Code(Lang::PowerShell)), "PowerShell bloğu bekleniyordu");
    assert!(off.routes.contains(&Route::Code(Lang::Bash)), "Bash bloğu bekleniyordu");
    assert!(off.routes.contains(&Route::Math), "LaTeX Math bekleniyordu");

    // Aralıklar monoton ve girdi uzunluğunu kapsıyor
    assert_eq!(off.start.first().copied(), Some(0));
    assert_eq!(off.end.last().copied(), Some(MIXED_FIXTURE.len() as u64));
    for i in 0..off.ids.len() {
        assert!(off.start[i] <= off.end[i]);
        if i + 1 < off.ids.len() {
            assert_eq!(off.end[i], off.start[i + 1], "aralık boşluğu/çakışması yok");
        }
    }
}

#[test]
fn math_single_digit_arithmetic_preserved() {
    let tok = QuatronTokenizer::builtin();
    let math = b"$$12345 + 67890 = 80235$$";
    let off = tok.encode_offsets(math, DomainHint::Auto);
    assert_eq!(tok.decode(&off.ids).unwrap(), math);
    // Matematik rotasında her sayı basamağı tek basamaklı token olmalıdır
    for (&id, &route) in off.ids.iter().zip(&off.routes) {
        if route == Route::Math {
            let surf = tok.vocab().surface(id);
            let digits = surf.iter().filter(|b| b.is_ascii_digit()).count();
            assert!(
                digits <= 1,
                "LaTeX Math tek-basamaklı ayrım bozuldu: {:?} (digits={digits})",
                String::from_utf8_lossy(surf)
            );
        }
    }
}

#[test]
fn decode_skips_controls_and_lossless_on_random_and_invalid_utf8() {
    let tok = QuatronTokenizer::builtin();
    let ids = tok.encode_ids(b"hello merhaba", DomainHint::Auto);
    let mut wrapped = vec![BOS];
    wrapped.extend_from_slice(&ids);
    wrapped.push(EOS);
    assert_eq!(tok.decode(&wrapped).unwrap(), b"hello merhaba");

    // Boş girdi
    assert!(tok.encode_ids(b"", DomainHint::Auto).is_empty());
    assert!(tok.decode(&[]).unwrap().is_empty());

    // NUL baytları, geçersiz UTF-8, yarıda kalmış çitler ve rastgele baytlar (300 örnek)
    let mut rng = Rng::new(0x51A7_900D_CAFE_BEEF);
    let edge_cases: &[&[u8]] = &[
        b"\x00\x01\x02\xff\xfe\x80\xc0\xaf",
        b"```python\nunclosed fence",
        b"$$unclosed math 12345",
        b"<think>unclosed think",
        b"\\(incomplete\\) \\[1+2\\] $a$ $$b$$",
        b"   \t\r\n  \xC3\xA7  \xFF  hello  ",
    ];
    for &case in edge_cases {
        for hint in [
            DomainHint::Auto,
            DomainHint::Tr,
            DomainHint::En,
            DomainHint::Math,
            DomainHint::Code(Lang::Rust),
        ] {
            let enc = tok.encode_ids(case, hint);
            let dec = tok.decode(&enc).unwrap();
            assert_eq!(dec, case, "kayıp var (hint={:?})", hint);
        }
    }

    for i in 0..300 {
        let len = (rng.below(256) + 1) as usize;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            let pick = rng.below(10);
            if pick < 2 {
                buf.push(rng.below(256) as u8);
            } else if pick < 6 {
                let ascii = b"abc def 12345 `$\\<>(){}[];:'\"_\n\t ";
                buf.push(ascii[rng.below(ascii.len() as u64) as usize]);
            } else {
                let tr_words: &[&[u8]] = &[b"\xc3\xa7", b"\xc4\x9f", b"\xc4\xb1", b"\xc3\xb6", b"\xc5\x9f", b"\xc3\xbc"];
                buf.extend_from_slice(tr_words[rng.below(tr_words.len() as u64) as usize]);
            }
        }
        let enc = tok.encode_ids(&buf, DomainHint::Auto);
        let dec = tok.decode(&enc).unwrap();
        assert_eq!(dec, buf, "rastgele örnek #{i} kayıpsız değil");
    }
}

#[test]
fn rayon_parallel_batch_matches_single_thread() {
    let tok = QuatronTokenizer::builtin();
    let docs_owned: Vec<(Vec<u8>, DomainHint)> = vec![
        (MIXED_FIXTURE.to_vec(), DomainHint::Auto),
        ("Gözlükçülerimizden kitaplıkları aldık.".as_bytes().to_vec(), DomainHint::Tr),
        (b"We won't allocate per-token Strings in the hot loop.".to_vec(), DomainHint::En),
        (b"fn fib(n: u64) -> u64 { if n < 2 { n } else { fib(n-1) + fib(n-2) } }".to_vec(), DomainHint::Code(Lang::Rust)),
        (b"\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}".to_vec(), DomainHint::Math),
    ];
    let doc_refs: Vec<Doc<'_>> = docs_owned.iter().map(|(b, h)| Doc::with_hint(b, *h)).collect();
    let (flat_ids, offs) = tok.encode_batch_flat(&doc_refs);
    assert_eq!(offs.len(), doc_refs.len() + 1);
    assert_eq!(offs[0], 0);
    assert_eq!(*offs.last().unwrap() as usize, flat_ids.len());

    for (i, d) in doc_refs.iter().enumerate() {
        let slice = &flat_ids[offs[i] as usize..offs[i + 1] as usize];
        let single = tok.encode_ids(d.bytes, d.hint);
        assert_eq!(slice, single.as_slice(), "belge #{i} paralel vs tek iş parçacığı farklı");
    }
}

#[test]
fn vectors_domain_ids_and_status_values_valid() {
    let tok = QuatronTokenizer::builtin();
    let v = tok.encode_vectors(MIXED_FIXTURE, DomainHint::Auto, VectorOptions { bos: true, eos: true });
    assert_eq!(v.ids.first().copied(), Some(BOS));
    assert_eq!(v.ids.last().copied(), Some(EOS));
    assert_eq!(v.value.len(), v.len() * quatron_core::UNCH);
    assert_eq!(v.status.len(), v.len() * quatron_core::UNCH);
    // Tüm durum değerleri 0..=4 aralığında
    assert!(v.status.iter().all(|&s| s <= 4));
    // DomainId kodları 0..=3 aralığında ve çoklu alan mevcut
    let mut seen_doms = [false; 4];
    for t in 1..v.len() - 1 {
        let d = v.row(t).value[0] as usize;
        assert!(d < 4);
        seen_doms[d] = true;
    }
    assert!(seen_doms[DomainId::Tr as usize]);
    assert!(seen_doms[DomainId::En as usize]);
    assert!(seen_doms[DomainId::Code as usize]);
    assert!(seen_doms[DomainId::Math as usize]);
}
