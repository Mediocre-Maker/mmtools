//! Clean-room pure-Rust Korean G2P implementing Standard Korean Pronunciation Rules
//! (표준발음법) and mapping output directly to `GPT-SoVITS v2ProPlus` (`symbols_v2`).
//!
//! Zero external dictionaries, C++ MeCab bindings, GPL/LGPL packages, or Wiktionary data.

use crate::symbols::{symbol_to_id, KO_PAUSE_SYMBOL, KO_SPACE_SYMBOL};

const CHOSEONG: [char; 19] = [
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ',
    'ㅌ', 'ㅍ', 'ㅎ',
];

const JUNGSEONG: [char; 21] = [
    'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ',
    'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ',
];

const JONGSEONG: [char; 28] = [
    '\0', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ',
    'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
];

/// Classifiers preceded by pure-Korean (native) modifying numerals.
const NATIVE_CLASSIFIERS: &[&str] = &[
    "군데", "그루", "마리", "모금", "발짝", "보루", "움큼", "켤레", "시간", "자루", "송이", "가지",
    "권", "개", "닢", "대", "두", "모", "뭇", "발", "방", "번", "벌", "살", "수", "술",
    "시", "쌈", "정", "짝", "채", "척", "첩", "축", "톨", "통", "명", "잔", "병", "곳", "줄",
    "장", "층",
];

/// Pre-normalization unit / abbreviation / irregular reading substitutions.
const PRE_REPLACEMENTS: &[(&str, &str)] = &[
    ("6·25", "유기오"),
    ("3·1절", "사밀쩔"),
    ("1번째", "첫번째"),
    ("6월", "유월"),
    ("10월", "시월"),
    ("ml", "밀리리터"),
    ("mp3", "엠피쓰리"),
    ("mp4", "엠피포"),
    ("jpeg", "제이펙"),
    ("%", "퍼센트"),
];

/// Lexicalized Standard Korean Pronunciation compounds (clauses 20, 26, 27, 29, 30).
/// Ordered longer-first where prefixes overlap.
const LEXICAL_RULES: &[(&str, &str)] = &[
    // Adnominal -ㄹ lexicalized endings (clause 27)
    ("할지언정", "할찌언정"),
    ("할지라도", "할찌라도"),
    ("할밖에", "할빠께"),
    ("할세라", "할쎄라"),
    ("할수록", "할쑤록"),
    ("할진대", "할찐대"),
    ("할걸", "할껄"),
    // ㄴ + ㄹ -> ㄴ + ㄴ Hanja compounds (clause 20 exception)
    ("의견란", "의견난"),
    ("임진란", "임진난"),
    ("생산량", "생산냥"),
    ("결단력", "결딴녁"),
    ("공권력", "공꿘녁"),
    ("동원령", "동원녕"),
    ("상견례", "상견녜"),
    ("횡단로", "횡단노"),
    ("이원론", "이원논"),
    ("입원료", "이붠뇨"),
    ("구근류", "구근뉴"),
    ("신라면", "신나면"),
    // Hanja ㄹ-coda tensification (clause 26)
    ("몰상식", "몰쌍식"),
    ("불세출", "불쎄출"),
    ("출발점", "출발쩜"),
    ("갈등", "갈뜽"),
    ("발동", "발똥"),
    ("절도", "절또"),
    ("말살", "말쌀"),
    ("불소", "불쏘"),
    ("일시", "일씨"),
    ("갈증", "갈쯩"),
    ("물질", "물찔"),
    ("발전", "발쩐"),
    ("결정", "결쩡"),
    ("실제", "실쩨"),
    ("달성", "달썽"),
    ("발생", "발쌩"),
    ("절대", "절때"),
    ("실수", "실쑤"),
    ("필수", "필쑤"),
    // Sai-siot & compound tensification (clause 28, 30)
    ("그믐달", "그믐딸"),
    ("아침밥", "아침빱"),
    ("초승달", "초승딸"),
    ("강줄기", "강쭐기"),
    ("바람결", "바람껼"),
    ("빨랫돌", "빨래똘"),
    ("대팻밥", "대패빱"),
    ("고갯짓", "고개찓"),
    ("아랫니", "아랜니"),
    ("툇마루", "퇸마루"),
    ("뱃머리", "밴머리"),
    ("베갯잇", "베갠닏"),
    ("바닷가", "바다까"),
    ("문고리", "문꼬리"),
    ("눈동자", "눈똥자"),
    ("신바람", "신빠람"),
    ("손재주", "손째주"),
    ("물동이", "물똥이"),
    ("발바닥", "발빠닥"),
    ("잠자리", "잠짜리"),
    ("산새", "산쌔"),
    ("길가", "길까"),
    ("굴속", "굴쏙"),
    ("술잔", "술짠"),
    ("강가", "강까"),
    ("등불", "등뿔"),
    ("창살", "창쌀"),
    ("냇가", "내까"),
    ("샛길", "새낄"),
    ("콧등", "코뜽"),
    ("깃발", "기빨"),
    ("햇살", "해쌀"),
    ("뱃속", "배쏙"),
    ("뱃전", "배쩐"),
    ("콧날", "콘날"),
    ("빗물", "빈물"),
    ("잇몸", "인몸"),
    ("맛집", "맏찝"),
    // ㄴ-insertion (clause 29)
    ("직행열차", "지캥녈차"),
    ("국민윤리", "궁민뉼리"),
    ("서른여섯", "서른녀섣"),
    ("스물여섯", "스물려섣"),
    ("도리깻열", "도리깬녈"),
    ("이죽이죽", "이중니죽"),
    ("야금야금", "야금냐금"),
    ("욜랑욜랑", "욜랑뇰랑"),
    ("유들유들", "유들류들"),
    ("먹은엿", "머근녇"),
    ("먹을엿", "머글렫"),
    ("옷입다", "온닙따"),
    ("잘입다", "잘립따"),
    ("설익다", "설릭따"),
    ("솜이불", "솜니불"),
    ("홑이불", "혼니불"),
    ("내복약", "내봉냑"),
    ("색연필", "생년필"),
    ("늑막염", "능망념"),
    ("눈요기", "눈뇨기"),
    ("영업용", "영엄뇽"),
    ("식용유", "시굥뉴"),
    ("불여우", "불려우"),
    ("서울역", "서울력"),
    ("휘발유", "휘발류"),
    ("나뭇잎", "나문닙"),
    ("송별연", "송벼련"),
    ("막일", "망닐"),
    ("삯일", "상닐"),
    ("맨입", "맨닙"),
    ("꽃잎", "꼰닙"),
    ("콩엿", "콩녇"),
    ("담요", "담뇨"),
    ("밤윳", "밤뉻"),
    ("검열", "검녈"),
    ("금융", "금늉"),
    ("들일", "들릴"),
    ("솔잎", "솔립"),
    ("물약", "물략"),
    ("물엿", "물렫"),
    ("한일", "한닐"),
    ("할일", "할릴"),
    ("깻잎", "깬닙"),
    ("뒷윷", "뒨뉻"),
    // Common letter names (clause 16) — handled in rule step too, plus compound stems
    ("없어", "업써"),
];

/// Bound nouns tensified after an adnominal `-ㄹ` syllable (clause 27).
const BOUND_NOUN_TENSIFY: &[(char, char)] = &[
    ('ㄱ', 'ㄲ'),
    ('ㄷ', 'ㄸ'),
    ('ㅂ', 'ㅃ'),
    ('ㅅ', 'ㅆ'),
    ('ㅈ', 'ㅉ'),
];

const ADNOMINAL_BOUND_HEADS: &[&str] = &[
    "수", "것", "곳", "데", "바", "줄", "때", "리", "뿐", "만큼", "법", "적", "지", "테", "터", "거",
];

/// Common single-syllable nasal-coda predicate stems tensified before verbal endings (clause 24).
const NASAL_VERB_STEMS: &[&str] = &[
    "신", "안", "감", "삼", "남", "담", "참", "넘", "검", "숨", "심", "굶", "젊", "닮", "삶", "앉",
    "얹", "괜찮",
];

/// Verbal ending prefixes after nasal predicate stems.
const NASAL_VERB_ENDINGS: &[char] = &['고', '게', '기', '다', '던', '더', '도', '지', '자', '세', '소', '습'];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tok {
    Syl { cho: char, jung: char, jong: char },
    Other(char),
}

fn is_hangul_syllable(c: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&c)
}

fn is_compat_jamo(c: char) -> bool {
    ('\u{3131}'..='\u{3163}').contains(&c)
}

fn decompose_char(c: char) -> Tok {
    if is_hangul_syllable(c) {
        let code = (c as u32) - 0xAC00;
        let cho = CHOSEONG[(code / 588) as usize];
        let jung = JUNGSEONG[((code % 588) / 28) as usize];
        let jong = JONGSEONG[(code % 28) as usize];
        Tok::Syl { cho, jung, jong }
    } else {
        Tok::Other(c)
    }
}

fn compose_syl(cho: char, jung: char, jong: char) -> Option<char> {
    let ci = CHOSEONG.iter().position(|&x| x == cho)? as u32;
    let ji = JUNGSEONG.iter().position(|&x| x == jung)? as u32;
    let ki = JONGSEONG.iter().position(|&x| x == jong)? as u32;
    char::from_u32(0xAC00 + ci * 588 + ji * 28 + ki)
}

/// Replace ASCII Latin letters with their Korean phonetic spellings (used in `AllKo` mode).
pub fn latin_to_hangul(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for c in text.chars() {
        let repl = match c.to_ascii_lowercase() {
            'a' => Some("에이"),
            'b' => Some("비"),
            'c' => Some("시"),
            'd' => Some("디"),
            'e' => Some("이"),
            'f' => Some("에프"),
            'g' => Some("지"),
            'h' => Some("에이치"),
            'i' => Some("아이"),
            'j' => Some("제이"),
            'k' => Some("케이"),
            'l' => Some("엘"),
            'm' => Some("엠"),
            'n' => Some("엔"),
            'o' => Some("오"),
            'p' => Some("피"),
            'q' => Some("큐"),
            'r' => Some("아르"),
            's' => Some("에스"),
            't' => Some("티"),
            'u' => Some("유"),
            'v' => Some("브이"),
            'w' => Some("더블유"),
            'x' => Some("엑스"),
            'y' => Some("와이"),
            'z' => Some("제트"),
            _ => None,
        };
        if let Some(s) = repl {
            out.push_str(s);
        } else {
            out.push(c);
        }
    }
    out
}

/// Spell out an unsigned integer string (commas stripped) in Sino-Korean or Native Korean.
pub fn hangul_number(raw_num: &str, sino: bool) -> String {
    let digits: Vec<char> = raw_num.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return String::new();
    }
    // Strip leading zeros except a single '0'.
    let start = digits
        .iter()
        .position(|&d| d != '0')
        .unwrap_or(digits.len() - 1);
    let num = &digits[start..];
    if num == ['0'] {
        return "영".to_string();
    }
    if !sino && num == ['2', '0'] {
        return "스무".to_string();
    }

    const SINO_DIGITS: [&str; 10] = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"];
    const NATIVE_MOD: [&str; 10] = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"];
    const NATIVE_DEC: [&str; 10] = [
        "", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔",
    ];

    let len = num.len();
    let mut parts: Vec<String> = Vec::with_capacity(len);
    for (idx, &ch) in num.iter().enumerate() {
        let pos = len - idx - 1;
        let d = (ch as u8 - b'0') as usize;
        if d == 0 {
            if pos.is_multiple_of(4) && pos > 0 {
                let lookback = parts.len().min(3);
                if parts[parts.len() - lookback..].iter().any(|s| !s.is_empty()) {
                    let unit = match pos {
                        4 => "만",
                        8 => "억",
                        12 => "조",
                        _ => "",
                    };
                    parts.push(unit.to_string());
                    continue;
                }
            }
            parts.push(String::new());
            continue;
        }
        let unit = match pos {
            0 => "",
            1 | 5 | 9 | 13 => "십",
            2 | 6 | 10 | 14 => "백",
            3 | 7 | 11 | 15 => "천",
            4 => "만",
            8 => "억",
            12 => "조",
            _ => "",
        };
        let s = if !sino && pos == 0 {
            NATIVE_MOD[d].to_string()
        } else if !sino && pos == 1 {
            NATIVE_DEC[d].to_string()
        } else {
            let mut piece = format!("{}{}", SINO_DIGITS[d], unit);
            if matches!(pos, 1..=7) && d == 1 {
                piece = unit.to_string();
            }
            piece
        };
        parts.push(s);
    }
    parts.concat()
}

fn is_native_classifier_prefix(hangul: &str) -> bool {
    NATIVE_CLASSIFIERS.iter().any(|&cls| {
        if let Some(rest) = hangul.strip_prefix(cls) {
            // Avoid matching unrelated words like "개국" or "시대" or "대통령" or "수업".
            if matches!(cls, "개" | "시" | "대" | "수" | "번" | "정" | "방" | "발" | "살" | "통" | "장" | "두" | "모" | "채" | "척" | "첩" | "축" | "톨") {
                return rest.is_empty()
                    || matches!(
                        rest,
                        "가" | "를" | "는" | "의" | "에" | "만" | "도" | "씩" | "째" | "부터" | "까지" | "정도" | "쯤" | "나" | "이" | "을" | "은" | "로" | "으로" | "에서" | "와" | "과" | "짜리"
                    );
            }
            true
        } else {
            false
        }
    })
}

/// Normalize Arabic numerals followed by Korean classifiers/nouns (plus bare digits).
pub fn normalize_korean_numbers(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            let mut end = i;
            while end < chars.len() && (chars[end].is_ascii_digit() || chars[end] == ',') {
                end += 1;
            }
            // Do not consume trailing comma.
            while end > start && chars[end - 1] == ',' {
                end -= 1;
            }
            let num_str: String = chars[start..end].iter().collect();

            // Check optional single space + Hangul token after number.
            let mut after = end;
            let had_space = if after < chars.len() && chars[after] == ' ' {
                after += 1;
                true
            } else {
                false
            };
            let h_start = after;
            while after < chars.len() && is_hangul_syllable(chars[after]) {
                after += 1;
            }
            if after > h_start {
                let h_tok: String = chars[h_start..after].iter().collect();
                let sino = !is_native_classifier_prefix(&h_tok);
                // Match `6월 -> 유월`, `10월 -> 시월`.
                let clean_num: String = num_str.chars().filter(|c| *c != ',').collect();
                if clean_num == "6" && h_tok.starts_with('월') {
                    out.push('유');
                } else if clean_num == "10" && h_tok.starts_with('월') {
                    out.push('시');
                } else {
                    out.push_str(&hangul_number(&num_str, sino));
                }
                if had_space {
                    out.push(' ');
                }
                out.push_str(&h_tok);
                i = after;
                continue;
            }

            // Remaining bare digits: digit-by-digit matching `korean.py` / `g2pk2`.
            for d in num_str.chars() {
                match d {
                    '0' => out.push('영'),
                    '1' => out.push('일'),
                    '2' => out.push('이'),
                    '3' => out.push('삼'),
                    '4' => out.push('사'),
                    '5' => out.push('오'),
                    '6' => out.push('육'),
                    '7' => out.push('칠'),
                    '8' => out.push('팔'),
                    '9' => out.push('구'),
                    other => out.push(other),
                }
            }
            i = end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn apply_replacements_ci(text: &str) -> String {
    let mut s = text.to_string();
    for &(from, to) in PRE_REPLACEMENTS {
        if from.is_ascii() {
            // Case-insensitive replace for ASCII abbreviations like ml, mp3, jpeg.
            let lower = s.to_ascii_lowercase();
            let from_l = from.to_ascii_lowercase();
            if lower.contains(&from_l) {
                let mut rebuilt = String::with_capacity(s.len());
                let mut pos = 0;
                while let Some(rel) = lower[pos..].find(&from_l) {
                    let abs = pos + rel;
                    rebuilt.push_str(&s[pos..abs]);
                    rebuilt.push_str(to);
                    pos = abs + from_l.len();
                }
                rebuilt.push_str(&s[pos..]);
                s = rebuilt;
            }
        } else {
            s = s.replace(from, to);
        }
    }
    s
}

fn apply_lexical_rules(text: &str) -> String {
    let mut s = text.to_string();
    for &(from, to) in LEXICAL_RULES {
        if s.contains(from) {
            s = s.replace(from, to);
        }
    }
    s
}

fn tensify_onset(cho: char) -> Option<char> {
    BOUND_NOUN_TENSIFY
        .iter()
        .find(|&&(k, _)| k == cho)
        .map(|&(_, v)| v)
}

/// Apply standard phonological rules to a Hangul text normalized to syllables/punctuation.
pub fn korean_to_phonological_hangul(text: &str) -> String {
    // 1. Pre-replacements, numbers, lexical compounds
    let mut s = apply_replacements_ci(text);
    s = normalize_korean_numbers(&s);
    s = latin_to_hangul(&s);
    s = apply_lexical_rules(&s);

    // 2. Decompose into syllable structs interleaved with non-Hangul chars
    let mut toks: Vec<Tok> = s.chars().map(decompose_char).collect();

    // 3. Vowel rules (clause 5.1, 5.3)
    for tok in &mut toks {
        if let Tok::Syl { cho, jung, .. } = tok {
            if matches!(*cho, 'ㅈ' | 'ㅉ' | 'ㅊ') && *jung == 'ㅕ' {
                *jung = 'ㅓ';
            }
            if *cho != 'ㅇ' && *jung == 'ㅢ' {
                *jung = 'ㅣ';
            }
        }
    }

    // 4. Letter-name exceptions (clause 16)
    for i in 0..toks.len().saturating_sub(1) {
        if let (
            Tok::Syl {
                cho: c0,
                jung: v0,
                jong: k0,
            },
            Tok::Syl { cho: c1, .. },
        ) = (toks[i], toks[i + 1])
        {
            if c1 == 'ㅇ' {
                let prev_is_match = (c0 == 'ㄱ' || c0 == 'ㅇ') && v0 == 'ㅡ';
                if (c0 == 'ㄱ' && v0 == 'ㅡ' && k0 == 'ㄷ')
                    || (prev_is_match && matches!(k0, 'ㅈ' | 'ㅊ' | 'ㅌ' | 'ㅎ'))
                {
                    toks[i] = Tok::Syl {
                        cho: c0,
                        jung: v0,
                        jong: 'ㅅ',
                    };
                } else if prev_is_match && k0 == 'ㅋ' {
                    toks[i] = Tok::Syl {
                        cho: c0,
                        jung: v0,
                        jong: 'ㄱ',
                    };
                } else if prev_is_match && k0 == 'ㅍ' {
                    toks[i] = Tok::Syl {
                        cho: c0,
                        jung: v0,
                        jong: 'ㅂ',
                    };
                }
            }
        }
    }

    // 5. `밟-` / `넓죽-` / `넓둥-` exceptions (clause 10.1)
    for i in 0..toks.len() {
        if let Tok::Syl { cho, jung, jong } = toks[i] {
            if cho == 'ㅂ' && jung == 'ㅏ' && jong == 'ㄼ' {
                let next_is_oh = toks
                    .get(i + 1)
                    .is_some_and(|t| matches!(t, Tok::Syl { cho: 'ㅇ' | 'ㅎ', .. }));
                if !next_is_oh {
                    toks[i] = Tok::Syl {
                        cho,
                        jung,
                        jong: 'ㅂ',
                    };
                }
            } else if cho == 'ㄴ' && jung == 'ㅓ' && jong == 'ㄼ' {
                if let Some(Tok::Syl {
                    cho: nc, jung: nv, ..
                }) = toks.get(i + 1)
                {
                    if (matches!(*nc, 'ㅈ' | 'ㅉ' | 'ㄷ' | 'ㄸ') && *nv == 'ㅜ')
                        || (matches!(*nc, 'ㅈ' | 'ㅉ') && *nv == 'ㅓ')
                    {
                        toks[i] = Tok::Syl {
                            cho,
                            jung,
                            jong: 'ㅂ',
                        };
                    }
                }
            }
        }
    }

    // 6. Lightweight predicate-stem tensification (clauses 11.1, 24, 25)
    for i in 0..toks.len().saturating_sub(1) {
        if let (
            Tok::Syl {
                cho: c0,
                jung: v0,
                jong: k0,
            },
            Tok::Syl {
                cho: c1,
                jung: v1,
                jong: k1,
            },
        ) = (toks[i], toks[i + 1])
        {
            if k0 == 'ㄺ' && matches!(c1, 'ㄱ' | 'ㄲ') {
                let next_is_verb_ki = matches!(v1, 'ㅗ' | 'ㅔ' | 'ㅣ' | 'ㅓ' | 'ㅜ');
                if next_is_verb_ki {
                    toks[i] = Tok::Syl {
                        cho: c0,
                        jung: v0,
                        jong: 'ㄹ',
                    };
                    toks[i + 1] = Tok::Syl {
                        cho: 'ㄲ',
                        jung: v1,
                        jong: k1,
                    };
                    continue;
                }
            }
            if matches!(k0, 'ㄵ' | 'ㄻ' | 'ㄼ' | 'ㄾ') {
                if let Some(tense) = tensify_onset(c1) {
                    if let Some(s1) = compose_syl(c1, v1, k1) {
                        if matches!(
                            s1,
                            '고' | '게' | '기' | '다' | '던' | '더' | '도' | '지' | '자' | '세'
                                | '소' | '습' | '거' | '구' | '군'
                        ) {
                            let new_k0 = match k0 {
                                'ㄵ' => 'ㄴ',
                                'ㄻ' => 'ㅁ',
                                _ => 'ㄹ',
                            };
                            toks[i] = Tok::Syl {
                                cho: c0,
                                jung: v0,
                                jong: new_k0,
                            };
                            toks[i + 1] = Tok::Syl {
                                cho: tense,
                                jung: v1,
                                jong: k1,
                            };
                            continue;
                        }
                    }
                }
            }
            // Single-syllable nasal predicate stems (excluding common nouns like 감기, 신발, 안경).
            if matches!(k0, 'ㄴ' | 'ㅁ') && (i == 0 || !matches!(toks[i - 1], Tok::Syl { .. })) {
                if let (Some(stem_ch), Some(end_ch)) =
                    (compose_syl(c0, v0, k0), compose_syl(c1, v1, k1))
                {
                    let stem_str = stem_ch.to_string();
                    let is_noun_pair = matches!(
                        (stem_ch, end_ch),
                        ('감', '기')
                            | ('감', '도')
                            | ('신', '고')
                            | ('안', '경')
                            | ('안', '도')
                            | ('남', '자')
                            | ('남', '성')
                            | ('남', '기')
                            | ('남', '도')
                            | ('담', '기')
                            | ('참', '고')
                            | ('참', '기')
                            | ('검', '사')
                            | ('신', '세')
                            | ('신', '소')
                    );
                    if !is_noun_pair
                        && NASAL_VERB_STEMS.contains(&stem_str.as_str())
                        && NASAL_VERB_ENDINGS.contains(&end_ch)
                    {
                        if let Some(tense) = tensify_onset(c1) {
                            toks[i + 1] = Tok::Syl {
                                cho: tense,
                                jung: v1,
                                jong: k1,
                            };
                        }
                    }
                }
            }
        }
    }

    // 7. Adnominal `-ㄹ` + bound noun tensification (clause 27)
    // Match `<syl ending in ㄹ> ' ' <bound noun>` (without mutating general nouns).
    let mut i = 0;
    while i + 2 < toks.len() {
        if let (
            Tok::Syl { jong: 'ㄹ', .. },
            Tok::Other(' '),
            Tok::Syl {
                cho: c1,
                jung: v1,
                jong: k1,
            },
        ) = (toks[i], toks[i + 1], toks[i + 2])
        {
            if let Some(tense) = tensify_onset(c1) {
                // Collect next Hangul word starting at i + 2
                let mut w_end = i + 2;
                let mut word = String::new();
                while w_end < toks.len() {
                    if let Tok::Syl { cho, jung, jong } = toks[w_end] {
                        if let Some(ch) = compose_syl(cho, jung, jong) {
                            word.push(ch);
                        }
                        w_end += 1;
                    } else {
                        break;
                    }
                }
                let matches_bound = ADNOMINAL_BOUND_HEADS.iter().any(|&head| {
                    if let Some(rest) = word.strip_prefix(head) {
                        if matches!(head, "수" | "바" | "줄" | "리" | "지" | "거" | "데") {
                            rest.is_empty()
                                || matches!(
                                    rest,
                                    "가" | "를" | "는" | "도" | "만" | "에" | "로" | "있" | "없"
                                        | "있는" | "없는" | "있을" | "없을" | "있고" | "없고"
                                        | "있다" | "없다" | "있어" | "없어" | "있습니다"
                                        | "없습니다" | "인지" | "인가" | "까지" | "부터"
                                )
                        } else if head == "적" {
                            rest.is_empty() || rest == "이" || rest == "에" || rest == "도"
                        } else {
                            true
                        }
                    } else {
                        false
                    }
                });
                if matches_bound {
                    toks[i + 2] = Tok::Syl {
                        cho: tense,
                        jung: v1,
                        jong: k1,
                    };
                }
            }
        }
        i += 1;
    }

    // 8. Palatalization 구개음화 (clause 17)
    for i in 0..toks.len().saturating_sub(1) {
        if let (
            Tok::Syl {
                cho: c0,
                jung: v0,
                jong: k0,
            },
            Tok::Syl {
                cho: c1,
                jung: v1,
                jong: k1,
            },
        ) = (toks[i], toks[i + 1])
        {
            if c1 == 'ㅇ' && matches!(v1, 'ㅣ' | 'ㅕ') {
                match k0 {
                    'ㄷ' => {
                        toks[i] = Tok::Syl {
                            cho: c0,
                            jung: v0,
                            jong: '\0',
                        };
                        toks[i + 1] = Tok::Syl {
                            cho: 'ㅈ',
                            jung: v1,
                            jong: k1,
                        };
                    }
                    'ㅌ' => {
                        toks[i] = Tok::Syl {
                            cho: c0,
                            jung: v0,
                            jong: '\0',
                        };
                        toks[i + 1] = Tok::Syl {
                            cho: 'ㅊ',
                            jung: v1,
                            jong: k1,
                        };
                    }
                    'ㄾ' => {
                        toks[i] = Tok::Syl {
                            cho: c0,
                            jung: v0,
                            jong: 'ㄹ',
                        };
                        toks[i + 1] = Tok::Syl {
                            cho: 'ㅊ',
                            jung: v1,
                            jong: k1,
                        };
                    }
                    _ => {}
                }
            } else if k0 == 'ㄷ' && c1 == 'ㅎ' && v1 == 'ㅣ' {
                toks[i] = Tok::Syl {
                    cho: c0,
                    jung: v0,
                    jong: '\0',
                };
                toks[i + 1] = Tok::Syl {
                    cho: 'ㅊ',
                    jung: v1,
                    jong: k1,
                };
            }
        }
    }

    // 9. Regular batchim x onset table (matching g2pk2/table.csv across adjacent syllables
    //    and optional single space; leaves same-word `coda + ㅇ` untouched for liaison in step 10).
    let mut idx = 0;
    while idx < toks.len() {
        let Tok::Syl {
            cho: c0,
            jung: v0,
            jong: k0,
        } = toks[idx]
        else {
            idx += 1;
            continue;
        };
        if k0 == '\0' {
            idx += 1;
            continue;
        }
        // Locate next token: adjacent syllable, or single space + syllable, or boundary.
        let (next_syl_idx, across_space) = match toks.get(idx + 1) {
            Some(Tok::Syl { .. }) => (Some(idx + 1), false),
            Some(Tok::Other(' ')) => match toks.get(idx + 2) {
                Some(Tok::Syl { .. }) => (Some(idx + 2), true),
                _ => (None, true),
            },
            _ => (None, false),
        };

        if let Some(j) = next_syl_idx {
            if let Tok::Syl {
                cho: c1,
                jung: v1,
                jong: k1,
            } = toks[j]
            {
                if c1 == 'ㅇ' {
                    if across_space {
                        // Space before `ㅇ` triggers word-final neutralization (\W in table.csv).
                        let nk = neutralize_coda(k0);
                        toks[idx] = Tok::Syl {
                            cho: c0,
                            jung: v0,
                            jong: nk,
                        };
                    }
                    // Same-word `coda + ㅇ` is handled by liaison in step 10.
                    idx += 1;
                    continue;
                }
                let (nk0, nc1) = apply_batchim_onset(k0, c1);
                toks[idx] = Tok::Syl {
                    cho: c0,
                    jung: v0,
                    jong: nk0,
                };
                toks[j] = Tok::Syl {
                    cho: nc1,
                    jung: v1,
                    jong: k1,
                };
            }
        } else {
            let nk = neutralize_coda(k0);
            toks[idx] = Tok::Syl {
                cho: c0,
                jung: v0,
                jong: nk,
            };
        }
        idx += 1;
    }

    // 10. Same-word liaison (`link1`, `link2`, `link4`: `ㅎ/ㄶ/ㅀ + ㅇ` drop and single/double coda).
    for i in 0..toks.len().saturating_sub(1) {
        if let (
            Tok::Syl {
                cho: c0,
                jung: v0,
                jong: k0,
            },
            Tok::Syl {
                cho: 'ㅇ',
                jung: v1,
                jong: k1,
            },
        ) = (toks[i], toks[i + 1])
        {
            if let Some((nk0, nc1)) = link_before_ieung(k0) {
                toks[i] = Tok::Syl {
                    cho: c0,
                    jung: v0,
                    jong: nk0,
                };
                toks[i + 1] = Tok::Syl {
                    cho: nc1,
                    jung: v1,
                    jong: k1,
                };
            }
        }
    }

    // Recompose to Hangul string
    let mut out = String::with_capacity(toks.len() * 3);
    for t in toks {
        match t {
            Tok::Syl { cho, jung, jong } => {
                if let Some(ch) = compose_syl(cho, jung, jong) {
                    out.push(ch);
                }
            }
            Tok::Other(c) => out.push(c),
        }
    }
    out
}

/// Standard 7-coda neutralization at word boundary / before punctuation or space.
fn neutralize_coda(jong: char) -> char {
    match jong {
        'ㄱ' | 'ㄲ' | 'ㄳ' | 'ㄺ' | 'ㅋ' => 'ㄱ',
        'ㄴ' | 'ㄵ' | 'ㄶ' => 'ㄴ',
        'ㄷ' | 'ㅅ' | 'ㅆ' | 'ㅈ' | 'ㅊ' | 'ㅌ' | 'ㅎ' => 'ㄷ',
        'ㄹ' | 'ㄼ' | 'ㄽ' | 'ㄾ' | 'ㅀ' => 'ㄹ',
        'ㅁ' | 'ㄻ' => 'ㅁ',
        'ㅂ' | 'ㄿ' | 'ㅄ' | 'ㅍ' => 'ㅂ',
        'ㅇ' => 'ㅇ',
        other => other,
    }
}

/// Exact transition table derived from `Standard Korean Pronunciation` / `g2pk2/table.csv`
/// (with typos in `table.csv` cleaned up for `ㄼ/ㄽ/ㄿ/ㅄ + ㅋ/ㅊ`).
fn apply_batchim_onset(k0: char, c1: char) -> (char, char) {
    match k0 {
        'ㅎ' => match c1 {
            'ㄱ' => ('\0', 'ㅋ'),
            'ㄴ' => ('ㄴ', 'ㄴ'),
            'ㄷ' => ('\0', 'ㅌ'),
            'ㅅ' => ('\0', 'ㅆ'),
            'ㅈ' => ('\0', 'ㅊ'),
            'ㄲ' | 'ㄸ' | 'ㅃ' | 'ㅆ' | 'ㅉ' | 'ㅋ' | 'ㅌ' | 'ㅍ' | 'ㅊ' | 'ㄹ' | 'ㅁ' | 'ㅂ' | 'ㅎ' => {
                ('\0', c1)
            }
            _ => (k0, c1),
        },
        'ㄱ' => match c1 {
            'ㅎ' => ('\0', 'ㅋ'),
            'ㄱ' => ('ㄱ', 'ㄲ'),
            'ㄷ' => ('ㄱ', 'ㄸ'),
            'ㅂ' => ('ㄱ', 'ㅃ'),
            'ㅅ' => ('ㄱ', 'ㅆ'),
            'ㅈ' => ('ㄱ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㅇ', 'ㄴ'),
            'ㅁ' => ('ㅇ', 'ㅁ'),
            _ => (k0, c1),
        },
        'ㄲ' => match c1 {
            'ㅎ' => ('\0', 'ㅋ'),
            'ㄴ' | 'ㄹ' => ('ㅇ', 'ㄴ'),
            'ㅁ' => ('ㅇ', 'ㅁ'),
            'ㄱ' => ('ㄱ', 'ㄲ'),
            'ㄷ' => ('ㄱ', 'ㄸ'),
            'ㅂ' => ('ㄱ', 'ㅃ'),
            'ㅅ' => ('ㄱ', 'ㅆ'),
            'ㅈ' => ('ㄱ', 'ㅉ'),
            _ => ('ㄱ', c1),
        },
        'ㄳ' => match c1 {
            'ㅎ' => ('\0', 'ㅋ'),
            'ㄴ' | 'ㄹ' => ('ㅇ', 'ㄴ'),
            'ㅁ' => ('ㅇ', 'ㅁ'),
            'ㄱ' => ('ㄱ', 'ㄲ'),
            'ㄷ' => ('ㄱ', 'ㄸ'),
            'ㅂ' => ('ㄱ', 'ㅃ'),
            'ㅅ' => ('ㄱ', 'ㅆ'),
            'ㅈ' => ('ㄱ', 'ㅉ'),
            _ => ('ㄱ', c1),
        },
        'ㄴ' => match c1 {
            'ㄹ' => ('ㄹ', 'ㄹ'),
            _ => (k0, c1),
        },
        'ㄵ' => match c1 {
            'ㅎ' => ('ㄴ', 'ㅊ'),
            'ㄹ' => ('ㄹ', 'ㄹ'),
            _ => ('ㄴ', c1),
        },
        'ㄶ' => match c1 {
            'ㄱ' => ('ㄴ', 'ㅋ'),
            'ㄷ' => ('ㄴ', 'ㅌ'),
            'ㅅ' => ('ㄴ', 'ㅆ'),
            'ㅈ' => ('ㄴ', 'ㅊ'),
            'ㄹ' => ('ㄹ', 'ㄹ'),
            _ => ('ㄴ', c1),
        },
        'ㄷ' => match c1 {
            'ㅎ' => ('\0', 'ㅌ'),
            'ㄱ' => ('ㄷ', 'ㄲ'),
            'ㄷ' => ('ㄷ', 'ㄸ'),
            'ㅂ' => ('ㄷ', 'ㅃ'),
            'ㅅ' => ('ㄷ', 'ㅆ'),
            'ㅈ' => ('ㄷ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㄴ', 'ㄴ'),
            'ㅁ' => ('ㄴ', 'ㅁ'),
            _ => (k0, c1),
        },
        'ㄹ' => match c1 {
            'ㄴ' => ('ㄹ', 'ㄹ'),
            _ => (k0, c1),
        },
        'ㄺ' => match c1 {
            'ㅎ' => ('ㄹ', 'ㅋ'),
            'ㅋ' => ('ㄹ', 'ㅋ'),
            'ㄱ' => ('ㄱ', 'ㄲ'),
            'ㄷ' => ('ㄱ', 'ㄸ'),
            'ㅂ' => ('ㄱ', 'ㅃ'),
            'ㅅ' => ('ㄱ', 'ㅆ'),
            'ㅈ' => ('ㄱ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㅇ', 'ㄴ'),
            'ㅁ' => ('ㅇ', 'ㅁ'),
            _ => ('ㄱ', c1),
        },
        'ㄻ' => ('ㅁ', c1),
        'ㄼ' => match c1 {
            'ㅎ' => ('ㄹ', 'ㅍ'),
            'ㄱ' => ('ㄹ', 'ㄲ'),
            'ㄷ' => ('ㄹ', 'ㄸ'),
            'ㅂ' => ('ㄹ', 'ㅃ'),
            'ㅅ' => ('ㄹ', 'ㅆ'),
            'ㅈ' => ('ㄹ', 'ㅉ'),
            'ㄴ' => ('ㅁ', 'ㄴ'),
            'ㅁ' => ('ㅁ', 'ㅁ'),
            _ => ('ㄹ', c1),
        },
        'ㄽ' => match c1 {
            'ㄱ' => ('ㄹ', 'ㄲ'),
            'ㄷ' => ('ㄹ', 'ㄸ'),
            'ㅂ' => ('ㄹ', 'ㅃ'),
            'ㅅ' => ('ㄹ', 'ㅆ'),
            'ㅈ' => ('ㄹ', 'ㅉ'),
            'ㄴ' => ('ㄹ', 'ㄹ'),
            _ => ('ㄹ', c1),
        },
        'ㄾ' => match c1 {
            'ㄴ' => ('ㄹ', 'ㄹ'),
            _ => ('ㄹ', c1),
        },
        'ㄿ' => match c1 {
            'ㅎ' => ('ㅂ', 'ㅍ'),
            'ㄱ' => ('ㅂ', 'ㄲ'),
            'ㄷ' => ('ㅂ', 'ㄸ'),
            'ㅂ' => ('ㅂ', 'ㅃ'),
            'ㅅ' => ('ㅂ', 'ㅆ'),
            'ㅈ' => ('ㅂ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㅁ', if c1 == 'ㄹ' { 'ㄹ' } else { 'ㄴ' }),
            'ㅁ' => ('ㅁ', 'ㅁ'),
            _ => ('ㅂ', c1),
        },
        'ㅀ' => match c1 {
            'ㄱ' => ('ㄹ', 'ㅋ'),
            'ㄷ' => ('ㄹ', 'ㅌ'),
            'ㅅ' => ('ㄹ', 'ㅆ'),
            'ㅈ' => ('ㄹ', 'ㅊ'),
            'ㄴ' => ('ㄹ', 'ㄹ'),
            _ => ('ㄹ', c1),
        },
        'ㅁ' => match c1 {
            'ㄹ' => ('ㅁ', 'ㄴ'),
            _ => (k0, c1),
        },
        'ㅂ' => match c1 {
            'ㅎ' => ('\0', 'ㅍ'),
            'ㄱ' => ('ㅂ', 'ㄲ'),
            'ㄷ' => ('ㅂ', 'ㄸ'),
            'ㅂ' => ('ㅂ', 'ㅃ'),
            'ㅅ' => ('ㅂ', 'ㅆ'),
            'ㅈ' => ('ㅂ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㅁ', 'ㄴ'),
            'ㅁ' => ('ㅁ', 'ㅁ'),
            _ => (k0, c1),
        },
        'ㅄ' => match c1 {
            'ㅎ' => ('ㅂ', 'ㅍ'),
            'ㄱ' => ('ㅂ', 'ㄲ'),
            'ㄷ' => ('ㅂ', 'ㄸ'),
            'ㅂ' => ('ㅂ', 'ㅃ'),
            'ㅅ' => ('ㅂ', 'ㅆ'),
            'ㅈ' => ('ㅂ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㅁ', 'ㄴ'),
            'ㅁ' => ('ㅁ', 'ㅁ'),
            _ => ('ㅂ', c1),
        },
        'ㅅ' | 'ㅆ' => match c1 {
            'ㅎ' => ('\0', 'ㅌ'),
            'ㄱ' => ('ㄷ', 'ㄲ'),
            'ㄷ' => ('ㄷ', 'ㄸ'),
            'ㅂ' => ('ㄷ', 'ㅃ'),
            'ㅅ' => ('ㄷ', 'ㅆ'),
            'ㅈ' => ('ㄷ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㄴ', 'ㄴ'),
            'ㅁ' => ('ㄴ', 'ㅁ'),
            _ => ('ㄷ', c1),
        },
        'ㅇ' => match c1 {
            'ㄹ' => ('ㅇ', 'ㄴ'),
            _ => (k0, c1),
        },
        'ㅈ' => match c1 {
            'ㅎ' => ('\0', 'ㅊ'),
            'ㄱ' => ('ㄷ', 'ㄲ'),
            'ㄷ' => ('ㄷ', 'ㄸ'),
            'ㅂ' => ('ㄷ', 'ㅃ'),
            'ㅅ' => ('ㄷ', 'ㅆ'),
            'ㅈ' => ('ㄷ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㄴ', 'ㄴ'),
            'ㅁ' => ('ㄴ', 'ㅁ'),
            _ => ('ㄷ', c1),
        },
        'ㅊ' | 'ㅌ' => match c1 {
            'ㅎ' => ('\0', 'ㅌ'),
            'ㄱ' => ('ㄷ', 'ㄲ'),
            'ㄷ' => ('ㄷ', 'ㄸ'),
            'ㅂ' => ('ㄷ', 'ㅃ'),
            'ㅅ' => ('ㄷ', 'ㅆ'),
            'ㅈ' => ('ㄷ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㄴ', 'ㄴ'),
            'ㅁ' => ('ㄴ', 'ㅁ'),
            _ => ('ㄷ', c1),
        },
        'ㅋ' => match c1 {
            'ㅎ' => ('\0', 'ㅋ'),
            'ㄱ' => ('ㄱ', 'ㄲ'),
            'ㄷ' => ('ㄱ', 'ㄸ'),
            'ㅂ' => ('ㄱ', 'ㅃ'),
            'ㅅ' => ('ㄱ', 'ㅆ'),
            'ㅈ' => ('ㄱ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㅇ', 'ㄴ'),
            'ㅁ' => ('ㅇ', 'ㅁ'),
            _ => ('ㄱ', c1),
        },
        'ㅍ' => match c1 {
            'ㅎ' => ('\0', 'ㅍ'),
            'ㄱ' => ('ㅂ', 'ㄲ'),
            'ㄷ' => ('ㅂ', 'ㄸ'),
            'ㅂ' => ('ㅂ', 'ㅃ'),
            'ㅅ' => ('ㅂ', 'ㅆ'),
            'ㅈ' => ('ㅂ', 'ㅉ'),
            'ㄴ' | 'ㄹ' => ('ㅁ', 'ㄴ'),
            'ㅁ' => ('ㅁ', 'ㅁ'),
            _ => ('ㅂ', c1),
        },
        _ => (k0, c1),
    }
}

/// Same-word liaison (`link1`, `link2`, `link4`). Returns `(new_coda, new_next_onset)`.
fn link_before_ieung(k0: char) -> Option<(char, char)> {
    match k0 {
        // link1
        'ㄱ' => Some(('\0', 'ㄱ')),
        'ㄲ' => Some(('\0', 'ㄲ')),
        'ㄴ' => Some(('\0', 'ㄴ')),
        'ㄷ' => Some(('\0', 'ㄷ')),
        'ㄹ' => Some(('\0', 'ㄹ')),
        'ㅁ' => Some(('\0', 'ㅁ')),
        'ㅂ' => Some(('\0', 'ㅂ')),
        'ㅅ' => Some(('\0', 'ㅅ')),
        'ㅆ' => Some(('\0', 'ㅆ')),
        'ㅈ' => Some(('\0', 'ㅈ')),
        'ㅊ' => Some(('\0', 'ㅊ')),
        'ㅋ' => Some(('\0', 'ㅋ')),
        'ㅌ' => Some(('\0', 'ㅌ')),
        'ㅍ' => Some(('\0', 'ㅍ')),
        // link2
        'ㄳ' => Some(('ㄱ', 'ㅆ')),
        'ㄵ' => Some(('ㄴ', 'ㅈ')),
        'ㄺ' => Some(('ㄹ', 'ㄱ')),
        'ㄻ' => Some(('ㄹ', 'ㅁ')),
        'ㄼ' => Some(('ㄹ', 'ㅂ')),
        'ㄽ' => Some(('ㄹ', 'ㅆ')),
        'ㄾ' => Some(('ㄹ', 'ㅌ')),
        'ㄿ' => Some(('ㄹ', 'ㅍ')),
        'ㅄ' => Some(('ㅂ', 'ㅆ')),
        // link4
        'ㅎ' => Some(('\0', 'ㅇ')),
        'ㄶ' => Some(('\0', 'ㄴ')),
        'ㅀ' => Some(('\0', 'ㄹ')),
        _ => None,
    }
}

/// Decompose Hangul text to `symbols_v2` Compatibility Jamo with compound vowel division.
fn divide_hangul(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for c in text.chars() {
        if let Tok::Syl { cho, jung, jong } = decompose_char(c) {
            out.push(cho);
            match jung {
                'ㅘ' => out.push_str("ㅗㅏ"),
                'ㅙ' => out.push_str("ㅗㅐ"),
                'ㅚ' => out.push_str("ㅗㅣ"),
                'ㅝ' => out.push_str("ㅜㅓ"),
                'ㅞ' => out.push_str("ㅜㅔ"),
                'ㅟ' => out.push_str("ㅜㅣ"),
                'ㅢ' => out.push_str("ㅡㅣ"),
                'ㅑ' => out.push_str("ㅣㅏ"),
                'ㅒ' => out.push_str("ㅣㅐ"),
                'ㅕ' => out.push_str("ㅣㅓ"),
                'ㅖ' => out.push_str("ㅣㅔ"),
                'ㅛ' => out.push_str("ㅣㅗ"),
                'ㅠ' => out.push_str("ㅣㅜ"),
                v => out.push(v),
            }
            if jong != '\0' {
                // Compound codas remaining before non-vowel boundaries are already simplified,
                // but split defensively just in case.
                match jong {
                    'ㄳ' => out.push_str("ㄱㅅ"),
                    'ㄵ' => out.push_str("ㄴㅈ"),
                    'ㄶ' => out.push_str("ㄴㅎ"),
                    'ㄺ' => out.push_str("ㄹㄱ"),
                    'ㄻ' => out.push_str("ㄹㅁ"),
                    'ㄼ' => out.push_str("ㄹㅂ"),
                    'ㄽ' => out.push_str("ㄹㅅ"),
                    'ㄾ' => out.push_str("ㄹㅌ"),
                    'ㄿ' => out.push_str("ㄹㅍ"),
                    'ㅀ' => out.push_str("ㄹㅎ"),
                    'ㅄ' => out.push_str("ㅂㅅ"),
                    k => out.push(k),
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Match `fix_g2pk2_error` in upstream `GPT_SoVITS/text/korean.py`.
fn fix_g2pk2_error(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i + 4 < chars.len() {
        let is_eul_or_reul = (chars[i] == 'ㅇ' && chars[i + 1] == 'ㅡ' && chars[i + 2] == 'ㄹ')
            || (chars[i] == 'ㄹ' && chars[i + 1] == 'ㅡ' && chars[i + 2] == 'ㄹ');
        if is_eul_or_reul && chars[i + 3] == ' ' && chars[i + 4] == 'ㄹ' {
            out.push(chars[i]);
            out.push(chars[i + 1]);
            out.push(chars[i + 2]);
            out.push(' ');
            out.push('ㄴ');
            i += 5;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    while i < chars.len() {
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Convert a single character to its `symbols_v2` Korean phoneme token.
fn post_replace_ph(ch: char) -> String {
    let mapped = match ch {
        '：' | '；' | '，' | '·' | '、' | ':' | ';' => return ",".to_string(),
        '。' | '\n' => return ".".to_string(),
        '！' => return "!".to_string(),
        '？' => return "?".to_string(),
        ' ' => return KO_SPACE_SYMBOL.to_string(),
        other => other,
    };
    let mut buf = [0u8; 4];
    let s = mapped.encode_utf8(&mut buf);
    if symbol_to_id(s).is_some() {
        s.to_string()
    } else {
        KO_PAUSE_SYMBOL.to_string()
    }
}

/// Convert Korean text into `GPT-SoVITS v2ProPlus` (`symbols_v2`) phoneme tokens.
pub fn korean_g2p(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let phon = korean_to_phonological_hangul(text);
    let mut divided = divide_hangul(&phon);
    divided = fix_g2pk2_error(&divided);
    if divided.chars().last().is_some_and(is_compat_jamo) {
        divided.push('.');
    }
    let chars: Vec<char> = divided.chars().collect();
    let mut phones = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '.' && i + 2 < chars.len() && chars[i + 1] == '.' && chars[i + 2] == '.' {
            phones.push("…".to_string());
            i += 3;
            continue;
        }
        phones.push(post_replace_ph(chars[i]));
        i += 1;
    }
    phones
}
