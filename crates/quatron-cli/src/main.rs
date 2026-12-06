mod args;
mod cmd;
mod rss;

use std::process::ExitCode;

const HELP: &str = "\
quatron — QuatronTokenizer CLI (KoktenV2 + CodexTokenizer + EnglishTokenizer)

KULLANIM:
  quatron encode        [--domain auto|tr|en|math|<lang>] [--vocab V] [--target N] [--ids-only] [INPUT|-]
  quatron decode        [--vocab V] [--target N] [IDS...|-]
  quatron vectors       [--domain ...] [--vocab V] [--target N] [--bos] [--eos] [INPUT|-]
  quatron stream        [--domain ...] [--vocab V] [--target N] [--chunk N] [--checkpoint-at N] [--bos] [--eos] [INPUT|-]
  quatron build-unified --target 65536|81920|97920 --out FILE.json [--code V] [--tr V] [--en V] [--weights C,T,E]
  quatron encode-corpus --input PATH --out DIR [--docs-per-shard N] [--resume] [--no-vectors] [--bos] [--no-eos] [--domain ...]
  quatron verify        DIR [--vocab V] [--target N] [--replay]
  quatron bench         [--domain ...] [--vocab V] [--target N] [--repeat N] [--json] [INPUT...]
";

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() || raw[0] == "-h" || raw[0] == "--help" || raw[0] == "help" {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    let parsed = match args::parse(&raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("hata: {e}");
            return ExitCode::from(2);
        }
    };
    let res = match parsed.cmd.as_str() {
        "encode" => cmd::cmd_encode(&parsed),
        "decode" => cmd::cmd_decode(&parsed),
        "vectors" => cmd::cmd_vectors(&parsed),
        "stream" => cmd::cmd_stream(&parsed),
        "build-unified" => cmd::cmd_build_unified(&parsed),
        "encode-corpus" => cmd::cmd_encode_corpus(&parsed),
        "verify" => cmd::cmd_verify(&parsed),
        "bench" => cmd::cmd_bench(&parsed),
        other => Err(format!("bilinmeyen komut '{other}' (yardım için --help)")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hata: {e}");
            ExitCode::FAILURE
        }
    }
}
