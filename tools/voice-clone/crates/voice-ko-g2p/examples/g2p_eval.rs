//! JSONL stdin/stdout evaluator for `voice-ko-g2p`.
//!
//! Input line:  `{"id":"...","text":"...","lang":"ko|en|all_ko|auto","pad_sentence":true}`
//! Output line: `{"id":"...","phonemes":[...],"phoneme_ids":[...],"bert_shape":[1024,N]}`

use std::io::{self, BufRead, Write};

use serde::{Deserialize, Serialize};
use voice_ko_g2p::{phonemes_to_ids, preprocess_text, text_to_phonemes, zero_bert_shape, G2pLang};

#[derive(Deserialize)]
struct EvalInput {
    id: String,
    text: String,
    lang: String,
    #[serde(default = "default_true")]
    pad_sentence: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Serialize)]
struct EvalOutput {
    id: String,
    phonemes: Vec<String>,
    phoneme_ids: Vec<u32>,
    bert_shape: [usize; 2],
}

fn parse_lang(s: &str) -> G2pLang {
    match s.to_ascii_lowercase().as_str() {
        "en" | "english" => G2pLang::En,
        "all_ko" => G2pLang::AllKo,
        "auto" => G2pLang::Auto,
        _ => G2pLang::Ko,
    }
}

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: EvalInput = serde_json::from_str(trimmed)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let lang = parse_lang(&req.lang);
        let (phonemes, phoneme_ids, bert_shape) = if req.pad_sentence {
            let res = preprocess_text(&req.text, lang, true);
            (res.phonemes, res.phoneme_ids, res.bert_shape)
        } else {
            let phonemes = text_to_phonemes(&req.text, lang);
            let phoneme_ids = phonemes_to_ids(&phonemes);
            let bert_shape = zero_bert_shape(phoneme_ids.len());
            (phonemes, phoneme_ids, bert_shape)
        };
        let resp = EvalOutput {
            id: req.id,
            phonemes,
            phoneme_ids,
            bert_shape,
        };
        serde_json::to_writer(&mut out, &resp)
            .map_err(io::Error::other)?;
        out.write_all(b"\n")?;
    }
    out.flush()
}
