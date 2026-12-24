//! Clean-room MIT pure-Rust Korean + English G2P crate targeting
//! `GPT-SoVITS v2ProPlus` (`symbols_v2`, 732 tokens).
//!
//! Zero C++ / MeCab / `eunjeon` (GPLv3+) / Wiktionary CC-BY-SA dependencies,
//! zero heap lexicon allocation (`include_str!` binary search), and full
//! `wasm32-unknown-unknown` compatibility.

#![forbid(unsafe_code)]

pub mod english;
pub mod korean;
pub mod symbols;

use serde::{Deserialize, Serialize};

pub use symbols::{
    id_to_symbol, symbol_to_id, BERT_FEATURE_DIM, KO_PAUSE_SYMBOL, KO_SPACE_SYMBOL, PAD_ID,
    PAD_SYMBOL, SYMBOLS_V2, SYMBOLS_V2_JSON_SHA256, UNK_ID, UNK_SYMBOL,
};

/// Input language mode matching `GPT-SoVITS` `TextPreprocessor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum G2pLang {
    /// Segment Hangul as Korean and Latin words as English (`LangSegmenter` behavior).
    Auto,
    /// Mixed Korean/English mode (`ko` in `GPT-SoVITS`: Hangul -> KO, Latin -> EN).
    Ko,
    /// Treat the entire utterance as Korean (`all_ko` in `GPT-SoVITS`, transliterating Latin letters).
    AllKo,
    /// Treat the entire utterance as English (`en` in `GPT-SoVITS`).
    En,
}

/// Language assigned to a contiguous text segment after mixed KO/EN splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentLang {
    Ko,
    En,
}

/// Complete preprocessed output ready for `GPT-SoVITS v2ProPlus` T2S & SoVITS stages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct G2pResult {
    pub phonemes: Vec<String>,
    pub phoneme_ids: Vec<u32>,
    /// Always `[1024, phonemes.len()]` — non-Chinese inputs omit `chinese-roberta-wwm-ext-large`.
    pub bert_shape: [usize; 2],
    pub segments: Vec<(SegmentLang, String)>,
}

fn is_hangul(c: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&c)
        || ('\u{1100}'..='\u{11FF}').contains(&c)
        || ('\u{3130}'..='\u{318F}').contains(&c)
}

fn is_sentence_split_punct(c: char) -> bool {
    matches!(
        c,
        ',' | '.' | '?' | '!' | '~' | ':' | '—' | '…' | '，' | '。' | '？' | '！' | '：'
    )
}

/// Collapse consecutive sentence punctuation identically to `TextPreprocessor.replace_consecutive_punctuation`.
pub fn replace_consecutive_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_punct = false;
    for c in text.chars() {
        let is_p = matches!(c, '!' | '?' | '…' | ',' | '.' | '-');
        if is_p && prev_punct {
            continue;
        }
        out.push(c);
        prev_punct = is_p;
    }
    out
}

/// Split mixed Korean/English text into contiguous `(SegmentLang, String)` runs,
/// attaching digits, whitespace, and punctuation to adjacent segments matching
/// `GPT-SoVITS` `LangSegmenter` behavior.
pub fn segment_mixed_text(text: &str, lang: G2pLang) -> Vec<(SegmentLang, String)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    match lang {
        G2pLang::AllKo => return vec![(SegmentLang::Ko, trimmed.to_string())],
        G2pLang::En => return vec![(SegmentLang::En, trimmed.to_string())],
        G2pLang::Auto | G2pLang::Ko => {}
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Ko,
        En,
        Digit,
        Other,
    }

    let mut raw: Vec<(Kind, String)> = Vec::new();
    for c in trimmed.chars() {
        let k = if is_hangul(c) {
            Kind::Ko
        } else if c.is_ascii_alphabetic() {
            Kind::En
        } else if c.is_ascii_digit() {
            Kind::Digit
        } else {
            Kind::Other
        };
        if let Some(last) = raw.last_mut() {
            if last.0 == k {
                last.1.push(c);
                continue;
            }
        }
        raw.push((k, c.to_string()));
    }

    // Check if the utterance has any English or Hangul at all.
    let has_ko = raw.iter().any(|(k, _)| *k == Kind::Ko);
    let has_en = raw.iter().any(|(k, _)| *k == Kind::En);
    if !has_en && has_ko {
        return vec![(SegmentLang::Ko, trimmed.to_string())];
    }
    if has_en && !has_ko {
        return vec![(SegmentLang::En, trimmed.to_string())];
    }
    if !has_en && !has_ko {
        return vec![(SegmentLang::Ko, trimmed.to_string())];
    }

    // Resolve digits first (prefer Korean in `Ko` mode or neighboring lang in `Auto`).
    let mut resolved: Vec<(SegmentLang, String)> = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        let (k, ref s) = raw[i];
        let seg_lang = match k {
            Kind::Ko => SegmentLang::Ko,
            Kind::En => SegmentLang::En,
            Kind::Digit => {
                if lang == G2pLang::Ko {
                    SegmentLang::Ko
                } else {
                    let prev_l = resolved.last().map(|(l, _)| *l);
                    let next_l = raw[i + 1..].iter().find_map(|(nk, _)| match nk {
                        Kind::Ko => Some(SegmentLang::Ko),
                        Kind::En => Some(SegmentLang::En),
                        _ => None,
                    });
                    next_l.or(prev_l).unwrap_or(SegmentLang::Ko)
                }
            }
            Kind::Other => {
                // Attach punctuation/spaces to the preceding segment when present, else next.
                if let Some((prev_l, _)) = resolved.last() {
                    *prev_l
                } else {
                    raw[i + 1..]
                        .iter()
                        .find_map(|(nk, _)| match nk {
                            Kind::Ko => Some(SegmentLang::Ko),
                            Kind::En => Some(SegmentLang::En),
                            _ => None,
                        })
                        .unwrap_or(SegmentLang::Ko)
                }
            }
        };
        if let Some(last) = resolved.last_mut() {
            if last.0 == seg_lang {
                last.1.push_str(s);
                continue;
            }
        }
        resolved.push((seg_lang, s.clone()));
    }
    resolved
}

/// Convert text to `GPT-SoVITS v2ProPlus` (`symbols_v2`) phoneme tokens without sentence padding.
pub fn text_to_phonemes(text: &str, lang: G2pLang) -> Vec<String> {
    let cleaned = replace_consecutive_punctuation(text);
    let segments = segment_mixed_text(&cleaned, lang);
    let is_single = segments.len() == 1;
    let mut phones = Vec::new();
    for (seg_lang, seg_text) in segments {
        match seg_lang {
            SegmentLang::Ko => phones.extend(korean::korean_g2p(&seg_text)),
            SegmentLang::En => phones.extend(english::english_g2p(&seg_text, is_single)),
        }
    }
    phones
        .into_iter()
        .map(|ph| {
            if symbol_to_id(&ph).is_some() {
                ph
            } else {
                UNK_SYMBOL.to_string()
            }
        })
        .collect()
}

/// Map `symbols_v2` phoneme strings to embedding IDs (`UNK` = `86` for unknown tokens).
pub fn phonemes_to_ids<S: AsRef<str>>(phonemes: &[S]) -> Vec<u32> {
    phonemes
        .iter()
        .map(|p| symbol_to_id(p.as_ref()).unwrap_or(UNK_ID))
        .collect()
}

/// Return the exact zero-BERT tensor shape `[1024, num_phonemes]` for non-Chinese inputs.
pub const fn zero_bert_shape(num_phonemes: usize) -> [usize; 2] {
    [BERT_FEATURE_DIM, num_phonemes]
}

/// Full `TextPreprocessor`-equivalent preprocessing: collapses repeated punctuation,
/// appends trailing sentence terminator if `pad_sentence` is true, prepends `"."` if
/// total phoneme count is `< 6`, and returns phonemes, IDs, and zero-BERT shape.
pub fn preprocess_text(text: &str, lang: G2pLang, pad_sentence: bool) -> G2pResult {
    let mut s = replace_consecutive_punctuation(text.trim());
    if s.is_empty() {
        return G2pResult {
            phonemes: Vec::new(),
            phoneme_ids: Vec::new(),
            bert_shape: zero_bert_shape(0),
            segments: Vec::new(),
        };
    }
    if pad_sentence && !s.chars().last().is_some_and(is_sentence_split_punct) {
        s.push('.');
    }
    let segments = segment_mixed_text(&s, lang);
    let mut phonemes = text_to_phonemes(&s, lang);
    if pad_sentence && phonemes.len() < 6 {
        s.insert(0, '.');
        phonemes = text_to_phonemes(&s, lang);
    }
    let phoneme_ids = phonemes_to_ids(&phonemes);
    let bert_shape = zero_bert_shape(phoneme_ids.len());
    G2pResult {
        phonemes,
        phoneme_ids,
        bert_shape,
        segments,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn ko_phon(text: &str) -> String {
        korean::korean_to_phonological_hangul(text)
    }

    #[test]
    fn symbols_v2_matches_upstream_sha256_and_ids() {
        assert_eq!(SYMBOLS_V2.len(), 732);
        let json = serde_json::to_string(&SYMBOLS_V2.as_slice()).unwrap();
        let digest = Sha256::digest(json.as_bytes());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, SYMBOLS_V2_JSON_SHA256);

        assert_eq!(symbol_to_id("!"), Some(0));
        assert_eq!(symbol_to_id(","), Some(1));
        assert_eq!(symbol_to_id("-"), Some(2));
        assert_eq!(symbol_to_id("."), Some(3));
        assert_eq!(symbol_to_id("?"), Some(4));
        assert_eq!(symbol_to_id("SP"), Some(77));
        assert_eq!(symbol_to_id("UNK"), Some(86));
        assert_eq!(symbol_to_id("_"), Some(95));
        assert_eq!(symbol_to_id("…"), Some(321));
        assert_eq!(symbol_to_id("["), Some(322));
        assert_eq!(symbol_to_id("]"), Some(323));
        assert_eq!(symbol_to_id("ㄱ"), Some(324));
        assert_eq!(symbol_to_id("ㅣ"), Some(350));
        assert_eq!(symbol_to_id("停"), Some(351));
        assert_eq!(symbol_to_id("空"), Some(352));
        assert_eq!(symbol_to_id("Ya"), Some(353));
        assert_eq!(symbol_to_id("Yz"), Some(731));

        for (i, &sym) in SYMBOLS_V2.iter().enumerate() {
            assert_eq!(symbol_to_id(sym), Some(i as u32), "roundtrip failed for {sym}");
            assert_eq!(id_to_symbol(i as u32), Some(sym));
        }
        assert_eq!(symbol_to_id("NONEXISTENT"), None);
        assert_eq!(id_to_symbol(732), None);
    }

    #[test]
    fn korean_liaison_single_and_double() {
        assert_eq!(ko_phon("있어서"), "이써서");
        assert_eq!(ko_phon("한국어"), "한구거");
        assert_eq!(ko_phon("확인"), "화긴");
        assert_eq!(ko_phon("읽어"), "일거");
        assert_eq!(ko_phon("짧은"), "짤븐");
        assert_eq!(ko_phon("없어"), "업써");
        assert_eq!(ko_phon("앉아"), "안자");
    }

    #[test]
    fn korean_seven_coda_neutralization() {
        assert_eq!(ko_phon("꽃"), "꼳");
        assert_eq!(ko_phon("부엌"), "부억");
        assert_eq!(ko_phon("잎"), "입");
        assert_eq!(ko_phon("옷"), "옫");
        assert_eq!(ko_phon("낮"), "낟");
        assert_eq!(ko_phon("밑"), "믿");
    }

    #[test]
    fn korean_tensification_rules() {
        // Post-obstruent
        assert_eq!(ko_phon("국밥"), "국빱");
        assert_eq!(ko_phon("있다"), "읻따");
        assert_eq!(ko_phon("계속되고"), "계속뙤고");
        // Predicate stem
        assert_eq!(ko_phon("읽고"), "일꼬");
        assert_eq!(ko_phon("읽다"), "익따");
        assert_eq!(ko_phon("앉다"), "안따");
        assert_eq!(ko_phon("넓다"), "널따");
        assert_eq!(ko_phon("밟다"), "밥따");
        // Hanja ㄹ & adnominal -ㄹ
        assert_eq!(ko_phon("발전"), "발쩐");
        assert_eq!(ko_phon("결정"), "결쩡");
        assert_eq!(ko_phon("할 수"), "할 쑤");
        assert_eq!(ko_phon("재현할 수"), "재현할 쑤");
    }

    #[test]
    fn korean_nasalization_and_liquidization() {
        assert_eq!(ko_phon("국민"), "궁민");
        assert_eq!(ko_phon("입니다"), "임니다");
        assert_eq!(ko_phon("작년"), "장년");
        assert_eq!(ko_phon("독립"), "동닙");
        assert_eq!(ko_phon("종로"), "종노");
        assert_eq!(ko_phon("신라"), "실라");
        assert_eq!(ko_phon("설날"), "설랄");
        // Hanja exception (clause 20)
        assert_eq!(ko_phon("의견란"), "의견난");
        assert_eq!(ko_phon("생산량"), "생산냥");
    }

    #[test]
    fn korean_aspiration_h_drop_and_palatalization() {
        assert_eq!(ko_phon("축하"), "추카");
        assert_eq!(ko_phon("좋다"), "조타");
        assert_eq!(ko_phon("않다"), "안타");
        assert_eq!(ko_phon("많이"), "마니");
        assert_eq!(ko_phon("좋아"), "조아");
        assert_eq!(ko_phon("싫어"), "시러");
        assert_eq!(ko_phon("굳이"), "구지");
        assert_eq!(ko_phon("같이"), "가치");
        assert_eq!(ko_phon("굳히다"), "구치다");
    }

    #[test]
    fn korean_vowel_and_number_rules() {
        assert_eq!(ko_phon("거쳐야"), "거처야");
        assert_eq!(ko_phon("희망"), "히망");
        assert_eq!(korean::normalize_korean_numbers("3개"), "세개");
        assert_eq!(korean::normalize_korean_numbers("20살"), "스무살");
        assert_eq!(korean::normalize_korean_numbers("10월"), "시월");
        assert_eq!(korean::normalize_korean_numbers("6월"), "유월");
        assert_eq!(korean::normalize_korean_numbers("123원"), "백이십삼원");
        assert_eq!(korean::hangul_number("2025", true), "이천이십오");
        assert_eq!(korean::latin_to_hangul("AI"), "에이아이");
    }

    #[test]
    fn korean_g2p_emits_valid_symbols_and_zero_bert_shape() {
        let res = preprocess_text("안녕하세요.", G2pLang::Ko, true);
        assert!(res.phonemes.len() >= 6);
        assert_eq!(res.phoneme_ids.len(), res.phonemes.len());
        assert_eq!(res.bert_shape, [1024, res.phonemes.len()]);
        assert_eq!(zero_bert_shape(res.phonemes.len()), [1024, res.phonemes.len()]);
        assert!(!res.phonemes.iter().any(|p| p == "停" || p == UNK_SYMBOL));
        assert_eq!(res.phonemes.last().map(String::as_str), Some("."));
    }

    #[test]
    fn korean_fix_g2pk2_error_matches_upstream() {
        let phones = text_to_phonemes("공정을 리셋한다.", G2pLang::Ko);
        let joined: String = phones.iter().map(String::as_str).collect();
        assert!(joined.contains("ㅇㅡㄹ空ㄴㅣ"), "got {joined}");
    }

    #[test]
    fn english_cmudict_morphology_and_acronyms() {
        assert_eq!(
            english::english_g2p("hello", false),
            vec!["HH", "AH0", "L", "OW1"]
        );
        // Excluded acronyms spell out letter-by-letter (with `,` prefix when len < 4 per cleaner.py)
        assert_eq!(
            english::english_g2p("AI", true),
            vec![",", "EY1", "AY1"]
        );
        assert_eq!(
            english::english_g2p("AI", false),
            vec!["EY1", "AY1"]
        );
        assert_eq!(
            english::english_g2p("OS", true),
            vec![",", "OW1", "EH1", "S"]
        );
        assert_eq!(
            english::english_g2p("OS", false),
            vec!["OW1", "EH1", "S"]
        );
        // Lossless inflection recovery
        assert_eq!(
            english::english_g2p("testing", false),
            vec!["T", "EH1", "S", "T", "IH0", "NG"]
        );
        // Possessive 's voicing
        assert_eq!(
            english::english_g2p("cat's", false),
            vec!["K", "AE1", "T", "S"]
        );
        assert_eq!(
            english::english_g2p("dog's", false),
            vec!["D", "AO1", "G", "Z"]
        );
        assert_eq!(
            english::english_g2p("boss's", false),
            vec!["B", "AO1", "S", "IH0", "Z"]
        );
        assert_eq!(
            english::english_g2p("chris's", false),
            vec!["K", "R", "IH1", "S", "AH0", "Z"]
        );
        // Numbers & currency
        let num_ph = english::english_g2p("I have $2.50 and 3rd place.", false);
        assert!(num_ph.contains(&"D".to_string()));
        assert!(!num_ph.contains(&UNK_SYMBOL.to_string()));
        // Uppercase "A" vs lowercase "a"
        assert_eq!(english::english_g2p("A", true), vec![",", "EY1"]);
        assert_eq!(english::english_g2p("a", true), vec![",", "AH0"]);
    }

    #[test]
    fn english_oov_and_compound_fallback() {
        let phones = english::english_g2p("voiceclone lingualization", false);
        assert!(!phones.is_empty());
        assert!(phones.iter().all(|p| symbol_to_id(p).is_some()));
        assert!(!phones.iter().any(|p| p == UNK_SYMBOL));
    }

    #[test]
    fn mixed_ko_en_segmentation_and_all_m0_sentences() {
        let segs = segment_mixed_text("오늘 WebGPU와 Rust 기반 TTS를 테스트합니다.", G2pLang::Ko);
        assert!(segs.iter().any(|(l, _)| *l == SegmentLang::Ko));
        assert!(segs.iter().any(|(l, _)| *l == SegmentLang::En));

        let mixed = preprocess_text("오늘 WebGPU와 Rust 기반 TTS를 테스트합니다.", G2pLang::Ko, true);
        assert!(mixed.phonemes.len() > 10);
        assert!(mixed.phoneme_ids.iter().all(|&id| id < 732));

        let m0_ko = [
            "한 잔의 커피가 소비자에게 전해지기 위해선 여러 차례의 공정을 거쳐야 한다.",
            "안녕하세요. 오늘은 로컬 음성 복제 모델의 한국어 품질을 테스트하고 있습니다.",
            "짧은 음성 샘플만으로 자연스러운 억양과 발음을 재현할 수 있는지 확인합니다.",
            "맑은 날씨가 계속되고 있어서 산책하기 정말 좋은 오후입니다.",
            "안녕하세요. 이 문장은 영어 참고 음성으로 한국어를 합성하는 테스트입니다.",
        ];
        for s in m0_ko {
            let r = preprocess_text(s, G2pLang::Ko, true);
            assert!(r.phonemes.len() >= 10, "too short for {s}");
            assert!(!r.phonemes.iter().any(|p| p == "停" || p == UNK_SYMBOL), "bad ph in {s}: {:?}", r.phonemes);
        }

        let m0_en = [
            "It is obviously unnecessary for us to point out how luminous these criticisms are, how delicate in expression.",
            "Hello, today we are testing real time voice cloning quality on local hardware.",
            "A short reference recording should preserve natural cadence and clear pronunciation.",
            "The bright afternoon sun made the quiet walk through the park feel effortless.",
            "Hello, this sentence tests cross lingual cloning from a Korean reference voice.",
        ];
        for s in m0_en {
            let r = preprocess_text(s, G2pLang::En, true);
            assert!(r.phonemes.len() >= 10, "too short for {s}");
            assert!(!r.phonemes.iter().any(|p| p == UNK_SYMBOL), "UNK in {s}: {:?}", r.phonemes);
        }
    }

    #[test]
    fn consecutive_punctuation_and_short_sentence_padding() {
        assert_eq!(replace_consecutive_punctuation("Hello!!!..."), "Hello!");
        let short = preprocess_text("hi", G2pLang::En, true);
        assert!(short.phonemes.len() >= 2);
        assert_eq!(short.phonemes.last().map(String::as_str), Some("."));
    }

    #[test]
    fn all_ko_transliterates_latin() {
        let r = preprocess_text("TTS 테스트", G2pLang::AllKo, true);
        assert!(r.segments.len() == 1 && r.segments[0].0 == SegmentLang::Ko);
        assert!(!r.phonemes.iter().any(|p| p == "停" || p == UNK_SYMBOL));
    }
}
