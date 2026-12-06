//! Lexer birim testleri: kapsama, sınır, checkpoint eşitliği, rastgele girdi sağlamlığı.

use super::*;
use crate::hash::Rng;
use crate::lang::ALL_LANGS;

#[derive(Default, Clone, PartialEq, Debug)]
pub(crate) struct Rec {
    pub pieces: Vec<(u64, u64, PieceClass)>,
    pub events: Vec<(u64, LexEvent)>,
    cur: u64,
}

impl LexSink for Rec {
    const PIECES: bool = true;
    const EVENTS: bool = true;
    fn piece(&mut self, a: u64, b: u64, c: PieceClass) {
        self.pieces.push((a, b, c));
    }
    fn event(&mut self, ev: LexEvent) {
        self.events.push((self.cur, ev));
    }
}

pub(crate) fn lex(lang: Lang, src: &[u8], cfg: LexConfig) -> Rec {
    let mut lx = Lexer::new(lang, Status::Known, cfg);
    let mut r = Rec::default();
    for &b in src {
        r.cur = lx.pos();
        lx.feed(b, &mut r);
    }
    r.cur = src.len() as u64;
    lx.finish(&mut r);
    r
}

fn check(lang: Lang, src: &[u8], cfg: LexConfig) -> Rec {
    let r = lex(lang, src, cfg);
    let mut at = 0u64;
    for &(a, b, _) in &r.pieces {
        assert_eq!(a, at, "{lang:?}: parçalar bitişik değil: {:?}", String::from_utf8_lossy(src));
        assert!(b > a);
        assert!(b - a <= cfg.block as u64, "{lang:?}: parça sınırı aşıldı");
        at = b;
    }
    assert_eq!(at, src.len() as u64, "{lang:?}: kapsama eksik: {:?}", String::from_utf8_lossy(src));
    let mut uids = std::collections::HashSet::new();
    for &(t, ev) in &r.events {
        if let LexEvent::Close(u) = ev {
            assert!(u.start <= u.end, "{lang:?}: birim ters");
            assert!(u.end <= t + 1, "{lang:?}: birim kanıttan sonra bitiyor: {u:?} @ {t}");
            assert!(uids.insert(u.uid), "{lang:?}: birim iki kez kapandı {u:?}");
        }
    }
    r
}

const PY: &str = "#!/usr/bin/env python3\n\"\"\"Modül belgesi: https://docs.python.org/3/ ve /usr/lib/x.\"\"\"\nimport os\n\nclass FooBar(Base):\n\tdef get_value(self, x=0x1F, y=1.5e-3):\n\t\ts = f\"{x!r:>10} {{lit}} {self.name}\"\n\t\treturn rb'\\x00' + r\"C:\\path\\\" \n\n@decorator\nasync def main():\n    match x:\n        case [1, *rest]: pass\n";
const RS: &str = "//! Crate belgesi\nuse std::{io, fmt};\n/* dış /* iç */ yine dış */\nfn main<'a>(x: &'a str) -> Result<(), Box<dyn Error>> {\n    let r = r#\"ham \"tırnak\" \"#;\n    let c = 'c'; let b = b'\\n';\n    let n = 1_000u64 + 0xFFu8 as u64 + 1.5e3 as u64;\n    println!(\"{}\", r#match);\n    'outer: loop { break 'outer; }\n    x.iter().map(|v| v >> 2).collect::<Vec<_>>();\n}\n";
const TS: &str = "// https://example.com/a?q=1&b=2#frag\nconst re = /ab+c\\//gi, d = a / b / c;\nconst tpl = `merhaba ${user.name} ve ${`iç ${x}`}`;\nlet half = `yarım ${ foo(";
const C: &str = "#include <stdio.h>\n#define MAX(a,b) ((a)>(b)?(a):(b))\nint main(void) { char *s = \"a\\\"b\"; int x = 0x1'000; auto r = R\"d(raw)\" )d\"; return x->y >>= 2; }\n";
const SQL: &str = "SELECT \"Col\", 'it''s', E'\\n' FROM t WHERE a = $1;\nCREATE FUNCTION f() RETURNS int AS $body$ SELECT 1; $body$ LANGUAGE sql; -- yorum\n";
const SH: &str = "#!/bin/bash\nset -euo pipefail\necho \"$HOME ${PATH} $(date +%s)\" > /tmp/out.log # yorum\ncat <<-EOF | grep x\n\tsatır $x\n\tEOF\ncurl https://api.example.com/v1/users?id=3 ./scripts/run.sh\n";
const JSON: &str = "{\"a\": [1, 2.5, -3e4, true, null], \"b\": {\"c\": \"d\\u00e7\"}}\n";
const TXT: &str = "Bu bir deneme metni. Bakınız https://example.org/yol/ve?soru=1 ya da C:\\Users\\x\\dosya.txt\n    girintili satır\n";

fn fixtures() -> Vec<&'static str> {
    vec![PY, RS, TS, C, SQL, SH, JSON, TXT]
}

#[test]
fn coverage_every_lang_every_fixture() {
    for &lang in ALL_LANGS.iter() {
        for f in fixtures() {
            check(lang, f.as_bytes(), LexConfig::default());
            check(lang, f.as_bytes(), LexConfig { block: 128, max_url: 16, nl_attach: false, code_merge: false });
            check(lang, f.as_bytes(), LexConfig { nl_attach: true, ..LexConfig::default() });
            check(lang, f.as_bytes(), LexConfig { block: 128, max_url: 16, nl_attach: true, code_merge: false });
            check(lang, f.as_bytes(), LexConfig { nl_attach: true, code_merge: true, ..LexConfig::default() });
            check(lang, f.as_bytes(), LexConfig { block: 128, max_url: 16, nl_attach: true, code_merge: true });
        }
    }
}

#[test]
fn checkpoint_roundtrip_is_identical() {
    for cfg in [
        LexConfig::default(),
        LexConfig { nl_attach: true, ..LexConfig::default() },
        LexConfig { nl_attach: true, code_merge: true, ..LexConfig::default() },
    ] {
        checkpoint_roundtrip_check(cfg);
    }
}

fn checkpoint_roundtrip_check(cfg: LexConfig) {
    for &lang in ALL_LANGS.iter() {
        for f in fixtures() {
            let src = f.as_bytes();
            let full = lex(lang, src, cfg);
            for cut in (0..=src.len()).step_by(7) {
                let mut lx = Lexer::new(lang, Status::Known, cfg);
                let mut r = Rec::default();
                for &b in &src[..cut] {
                    r.cur = lx.pos();
                    lx.feed(b, &mut r);
                }
                let js = serde_json::to_string(&lx).unwrap();
                let mut lx2: Lexer = serde_json::from_str(&js).unwrap();
                assert_eq!(lx, lx2);
                for &b in &src[cut..] {
                    r.cur = lx2.pos();
                    lx2.feed(b, &mut r);
                }
                r.cur = src.len() as u64;
                lx2.finish(&mut r);
                assert_eq!(r.pieces, full.pieces, "{lang:?} cut={cut}");
                assert_eq!(r.events, full.events, "{lang:?} cut={cut}");
            }
        }
    }
}

#[test]
fn random_bytes_never_panic() {
    let alphabet: &[u8] = b"abcXYZ_09 \t\n\r\\\"'`/*#$@{}()[]<>=+-.:;,!?%&|^~R\x00\xc3\xa7\xff";
    let mut rng = Rng::new(42);
    for it in 0..3000 {
        let lang = ALL_LANGS[it % ALL_LANGS.len()];
        let n = (rng.below(300) + 1) as usize;
        let src: Vec<u8> = (0..n)
            .map(|_| if rng.below(10) == 0 { rng.below(256) as u8 } else { alphabet[rng.below(alphabet.len() as u64) as usize] })
            .collect();
        check(lang, &src, LexConfig::default());
        check(lang, &src, LexConfig { block: 128, max_url: 16, nl_attach: false, code_merge: false });
        check(lang, &src, LexConfig { block: 128, max_url: 16, nl_attach: true, code_merge: false });
        check(lang, &src, LexConfig { block: 128, max_url: 16, nl_attach: true, code_merge: true });
    }
}

#[test]
fn minified_line_is_linear_and_bounded() {
    let unit = "var a=function(b){return b.c?b.d(\"x\"):[1,2,3].map(e=>e*2)};";
    let src: String = unit.repeat(20_000);
    let r = check(Lang::JavaScript, src.as_bytes(), LexConfig::default());
    assert!(r.pieces.iter().all(|&(a, b, _)| b - a <= 256));
    let long_ident = "x".repeat(100_000);
    check(Lang::Python, long_ident.as_bytes(), LexConfig::default());
    let long_str = format!("\"{}\"", "a ".repeat(50_000));
    check(Lang::Rust, long_str.as_bytes(), LexConfig::default());
}

fn units(r: &Rec) -> Vec<UnitRec> {
    r.events.iter().filter_map(|&(_, e)| if let LexEvent::Close(u) = e { Some(u) } else { None }).collect()
}

fn surface<'a>(src: &'a [u8], u: &UnitRec) -> &'a [u8] {
    &src[u.start as usize..u.end as usize]
}

#[test]
fn url_and_path_units() {
    let src = TS.as_bytes();
    let r = check(Lang::TypeScript, src, LexConfig::default());
    let us = units(&r);
    let url = us.iter().find(|u| u.sub == sub::URL).expect("URL birimi yok");
    assert_eq!(surface(src, url), b"https://example.com/a?q=1&b=2#frag");
    assert_eq!(url.status, Status::Known);
    assert!(url.inner);

    let src = SH.as_bytes();
    let r = check(Lang::Bash, src, LexConfig::default());
    let us = units(&r);
    let surf: Vec<_> = us.iter().filter(|u| u.sub == sub::URL || u.sub == sub::PATH).map(|u| (String::from_utf8_lossy(surface(src, u)).into_owned(), u.status)).collect();
    assert!(surf.contains(&("/tmp/out.log".into(), Status::Known)), "{surf:?}");
    assert!(surf.contains(&("https://api.example.com/v1/users?id=3".into(), Status::Known)), "{surf:?}");
    assert!(surf.contains(&("./scripts/run.sh".into(), Status::Known)), "{surf:?}");

    let src = TXT.as_bytes();
    let r = check(Lang::Generic, src, LexConfig::default());
    let us = units(&r);
    let surf: Vec<_> = us.iter().filter(|u| u.sub == sub::URL || u.sub == sub::PATH).map(|u| String::from_utf8_lossy(surface(src, u)).into_owned()).collect();
    assert!(surf.contains(&"https://example.org/yol/ve?soru=1".to_string()), "{surf:?}");
    assert!(surf.contains(&"C:\\Users\\x\\dosya.txt".to_string()), "{surf:?}");

    // max_url aşımı: Unknown + Overflow
    let long = format!("# https://e.com/{}\n", "a".repeat(5000));
    let r = check(Lang::Python, long.as_bytes(), LexConfig::default());
    let u = units(&r).into_iter().find(|u| u.sub == sub::URL).unwrap();
    assert_eq!(u.status, Status::Unknown);
    assert!(r.events.iter().any(|(_, e)| matches!(e, LexEvent::Overflow { .. })));
}

#[test]
fn strings_comments_and_heredocs() {
    let src = PY.as_bytes();
    let us = units(&check(Lang::Python, src, LexConfig::default()));
    assert!(us.iter().any(|u| u.kind == kind::STRING && u.sub == sub::DOCSTRING && surface(src, u).ends_with(b"\"\"\"")));

    let src = RS.as_bytes();
    let us = units(&check(Lang::Rust, src, LexConfig::default()));
    assert!(us.iter().any(|u| u.kind == kind::COMMENT && surface(src, u) == "/* dış /* iç */ yine dış */".as_bytes()), "iç içe yorum");
    assert!(us.iter().any(|u| u.kind == kind::STRING && surface(src, u) == "r#\"ham \"tırnak\" \"#".as_bytes()));
    assert!(us.iter().any(|u| u.sub == sub::LIFETIME && surface(src, u) == b"'a"));
    assert!(us.iter().any(|u| u.kind == kind::CHAR && surface(src, u) == b"'c'"));

    let src = C.as_bytes();
    let us = units(&check(Lang::Cpp, src, LexConfig::default()));
    assert!(us.iter().any(|u| u.sub == sub::RAW && surface(src, u) == b"R\"d(raw)\" )d\""), "C++ raw");

    let src = SQL.as_bytes();
    let us = units(&check(Lang::Sql, src, LexConfig::default()));
    assert!(us.iter().any(|u| surface(src, u) == b"'it''s'"));
    assert!(us.iter().any(|u| u.sub == sub::DOLLAR && surface(src, u) == b"$body$ SELECT 1; $body$"));

    let src = SH.as_bytes();
    let us = units(&check(Lang::Bash, src, LexConfig::default()));
    let hd = us.iter().find(|u| u.kind == kind::STRING && u.sub == sub::HEREDOC).expect("heredoc");
    assert_eq!(surface(src, hd), "\tsatır $x\n\tEOF".as_bytes());
    assert_eq!(hd.status, Status::Known);
}

#[test]
fn half_open_constructs_are_pending() {
    for (lang, src) in [(Lang::Python, "x = \"\"\"açık"), (Lang::Rust, "/* açık"), (Lang::TypeScript, "`yarım ${ foo("), (Lang::C, "\"tek satır")] {
        let r = check(lang, src.as_bytes(), LexConfig::default());
        let last = units(&r).into_iter().rfind(|u| matches!(u.kind, kind::STRING | kind::COMMENT));
        if lang == Lang::C {
            // tek satırlık string EOF'ta kapanış kanıtı olmadan biter
            assert_eq!(last.unwrap().status, Status::Pending);
        } else if let Some(u) = last {
            assert!(matches!(u.status, Status::Pending | Status::Known), "{lang:?} {u:?}");
        }
    }
}

#[test]
fn stack_overflow_is_reported_not_reset() {
    let src = format!("{}x{}", "(".repeat(100), ")".repeat(100));
    let mut lx = Lexer::new(Lang::Rust, Status::Known, LexConfig::default());
    let mut r = Rec::default();
    for &b in src.as_bytes().iter().take(101) {
        lx.feed(b, &mut r);
    }
    let sn = lx.snapshot();
    assert_eq!(sn.depth, 100);
    assert_eq!(sn.depth_st, Status::Unknown);
    assert!(r.events.iter().any(|(_, e)| matches!(e, LexEvent::Overflow { .. })));
    for &b in &src.as_bytes()[101..] {
        lx.feed(b, &mut r);
    }
    let sn = lx.snapshot();
    assert_eq!(sn.depth, 0);
    assert_eq!(sn.depth_st, Status::Known, "dengeli kapanışla toparlanır");
}

#[test]
fn indent_atoms() {
    let src = b"if x:\n                y = 1\n        z\n";
    let r = check(Lang::Python, src, LexConfig::default());
    let atoms: Vec<_> = r.pieces.iter().filter(|p| p.2 == PieceClass::Atom).map(|&(a, b, _)| &src[a as usize..b as usize]).collect();
    assert!(atoms.iter().filter(|a| **a == b"        ").count() >= 3, "{atoms:?}");
}

/// Geliştirme yardımcısı: `CODEX_DUMP=py cargo test -p codex-core dump -- --ignored --nocapture`
#[test]
#[ignore]
fn dump() {
    let which = std::env::var("CODEX_DUMP").unwrap_or_else(|_| "py".into());
    let (lang, src) = match which.as_str() {
        "rs" => (Lang::Rust, RS),
        "ts" => (Lang::TypeScript, TS),
        "c" => (Lang::Cpp, C),
        "sql" => (Lang::Sql, SQL),
        "sh" => (Lang::Bash, SH),
        "json" => (Lang::Json, JSON),
        "txt" => (Lang::Generic, TXT),
        _ => (Lang::Python, PY),
    };
    let r = lex(lang, src.as_bytes(), LexConfig::default());
    let mut line = String::new();
    for &(a, b, c) in &r.pieces {
        let t = String::from_utf8_lossy(&src.as_bytes()[a as usize..b as usize]).replace('\n', "⏎").replace('\t', "⇥");
        let m = match c {
            PieceClass::Atom => "A",
            PieceClass::Ident => "I",
            PieceClass::Block => "",
        };
        line.push_str(&format!("[{m}{t}]"));
    }
    println!("{line}");
    for (_, e) in &r.events {
        if let LexEvent::Close(u) = e {
            let t = String::from_utf8_lossy(&src.as_bytes()[u.start as usize..u.end as usize]).replace('\n', "⏎");
            println!("  k={} s={} {:?} {:?}", crate::registry::KIND_VALUES[u.kind as usize], crate::registry::SUBKIND_VALUES[u.sub as usize], u.status, t);
        }
    }
}
