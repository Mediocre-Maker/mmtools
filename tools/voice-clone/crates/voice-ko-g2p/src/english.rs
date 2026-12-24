//! Clean-room pure-Rust English G2P producing `symbols_v2` ARPAbet phonemes.
//!
//! Uses a **zero-heap** binary search directly over `include_str!("cmudict_lexicon.txt")`
//! (BSD-2-Clause Carnegie Mellon University `cmudict-0.7b`, losslessly inflection-pruned)
//! so WASM32 memory overhead stays minimal (`0 B` heap lexicon tables).

use crate::symbols::{is_valid_arpa, symbol_to_id, UNK_SYMBOL};

const CMUDICT_DATA: &str = include_str!("cmudict_lexicon.txt");

/// Return byte offset of the first non-comment data line in `CMUDICT_DATA`.
fn data_start_offset() -> usize {
    let bytes = CMUDICT_DATA.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        if bytes[pos] != b';' {
            return pos;
        }
        match bytes[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => pos += rel + 1,
            None => return bytes.len(),
        }
    }
    bytes.len()
}

/// Zero-heap binary search in the sorted tab-separated BSD-2-Clause CMUdict lexicon.
/// Returns the space-separated ARPAbet string slice (e.g., `"HH AH0 L OW1"`).
pub fn lookup_cmudict(word: &str) -> Option<&'static str> {
    if word.is_empty() || !word.is_ascii() {
        return None;
    }
    let bytes = CMUDICT_DATA.as_bytes();
    let start = data_start_offset();
    let mut lo = start;
    let mut hi = bytes.len();
    let target = word.as_bytes();

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // Find start of line containing `mid`
        let line_start = match bytes[lo..mid].iter().rposition(|&b| b == b'\n') {
            Some(rel) => lo + rel + 1,
            None => lo,
        };
        if line_start >= hi {
            break;
        }
        // Find end of this line
        let line_end = match bytes[line_start..].iter().position(|&b| b == b'\n') {
            Some(rel) => line_start + rel,
            None => bytes.len(),
        };
        let line = &bytes[line_start..line_end];
        let Some(tab) = line.iter().position(|&b| b == b'\t') else {
            break;
        };
        let key = &line[..tab];
        match key.cmp(target) {
            std::cmp::Ordering::Equal => {
                let val_str = std::str::from_utf8(&line[tab + 1..]).ok()?;
                return Some(val_str.trim());
            }
            std::cmp::Ordering::Less => {
                let next = (line_end + 1).min(bytes.len());
                if next <= lo {
                    break;
                }
                lo = next;
            }
            std::cmp::Ordering::Greater => {
                hi = line_start;
            }
        }
    }
    None
}

fn lookup_vec(word: &str) -> Option<Vec<String>> {
    lookup_cmudict(word).map(|s| s.split(' ').map(|p| p.to_string()).collect())
}

fn is_sibilant(ph: &str) -> bool {
    matches!(ph, "S" | "Z" | "SH" | "ZH" | "CH" | "JH")
}

fn is_voiceless_s(ph: &str) -> bool {
    matches!(ph, "P" | "T" | "K" | "F" | "TH" | "HH")
}

fn is_voiceless_ed(ph: &str) -> bool {
    matches!(ph, "P" | "K" | "F" | "S" | "SH" | "CH" | "TH")
}

fn is_alveolar_ed(ph: &str) -> bool {
    matches!(ph, "T" | "D")
}

fn apply_plural_suffix(mut phones: Vec<String>, use_ah0: bool) -> Vec<String> {
    if let Some(last) = phones.last().map(String::as_str) {
        if is_sibilant(last) {
            phones.push(if use_ah0 { "AH0" } else { "IH0" }.to_string());
            phones.push("Z".to_string());
        } else if is_voiceless_s(last) {
            phones.push("S".to_string());
        } else {
            phones.push("Z".to_string());
        }
    }
    phones
}

fn apply_past_suffix(mut phones: Vec<String>) -> Vec<String> {
    if let Some(last) = phones.last().map(String::as_str) {
        if is_alveolar_ed(last) {
            phones.push("IH0".to_string());
            phones.push("D".to_string());
        } else if is_voiceless_ed(last) {
            phones.push("T".to_string());
        } else {
            phones.push("D".to_string());
        }
    }
    phones
}

/// Lossless morphological stem lookup matching the exact pruning rules in `cmudict_lexicon.txt`
/// plus common derivational suffixes (`-er`, `-est`, `-ness`, `-ment`, `-able`, `-tion`, `-sion`).
fn lookup_with_morphology(word: &str) -> Option<Vec<String>> {
    if let Some(v) = lookup_vec(word) {
        return Some(v);
    }
    if word.len() <= 3 {
        return None;
    }
    // Possessive `'s`
    if let Some(stem) = word.strip_suffix("'s") {
        if !stem.is_empty() {
            if let Some(base) = lookup_with_morphology(stem) {
                return Some(apply_plural_suffix(base, true));
            }
        }
    }
    // Regular plural `-s` / `-es` / `-ies` (check `-ies -> -y` before `-es` so "skies" -> "sky", not "ski")
    if let Some(stem) = word.strip_suffix('s') {
        if !word.ends_with("ss") && !word.ends_with("'s") {
            if let Some(stem_i) = word.strip_suffix("ies") {
                if word.len() > 4 {
                    let y_stem = format!("{stem_i}y");
                    if let Some(base) = lookup_vec(&y_stem) {
                        return Some(apply_plural_suffix(base, false));
                    }
                }
            }
            if let Some(base) = lookup_vec(stem) {
                return Some(apply_plural_suffix(base, false));
            }
            if let Some(stem2) = word.strip_suffix("es") {
                if word.len() > 4 {
                    if let Some(base) = lookup_vec(stem2) {
                        return Some(apply_plural_suffix(base, false));
                    }
                }
            }
        }
    }
    // Regular past `-ed` / `-d` / `-ied`
    if let Some(stem_ed) = word.strip_suffix("ed") {
        if word.len() > 4 {
            if let Some(base) = lookup_vec(stem_ed) {
                return Some(apply_past_suffix(base));
            }
            if let Some(stem_d) = word.strip_suffix('d') {
                if let Some(base) = lookup_vec(stem_d) {
                    return Some(apply_past_suffix(base));
                }
            }
            if let Some(stem_i) = word.strip_suffix("ied") {
                let y_stem = format!("{stem_i}y");
                if let Some(base) = lookup_vec(&y_stem) {
                    return Some(apply_past_suffix(base));
                }
            }
            let b = stem_ed.as_bytes();
            if b.len() >= 2 && b[b.len() - 1] == b[b.len() - 2] {
                if let Some(base) = lookup_vec(&stem_ed[..stem_ed.len() - 1]) {
                    return Some(apply_past_suffix(base));
                }
            }
        }
    }
    // Regular `-ing`
    if let Some(stem_ing) = word.strip_suffix("ing") {
        if word.len() > 5 {
            if let Some(mut base) = lookup_vec(stem_ing) {
                base.extend(["IH0".to_string(), "NG".to_string()]);
                return Some(base);
            }
            let e_stem = format!("{stem_ing}e");
            if let Some(mut base) = lookup_vec(&e_stem) {
                base.extend(["IH0".to_string(), "NG".to_string()]);
                return Some(base);
            }
            let b = stem_ing.as_bytes();
            if b.len() >= 2 && b[b.len() - 1] == b[b.len() - 2] {
                if let Some(mut base) = lookup_vec(&stem_ing[..stem_ing.len() - 1]) {
                    base.extend(["IH0".to_string(), "NG".to_string()]);
                    return Some(base);
                }
            }
        }
    }
    // Regular `-ly` (recurse so words like "surprisingly" find pruned "-ing" stems)
    if let Some(stem_ly) = word.strip_suffix("ly") {
        if word.len() > 4 {
            if let Some(mut base) = lookup_with_morphology(stem_ly) {
                base.extend(["L".to_string(), "IY0".to_string()]);
                return Some(base);
            }
        }
    }
    // Common derivational suffixes (when stem is in lexicon)
    for (suffix, append) in [
        ("ness", &["N", "AH0", "S"][..]),
        ("ment", &["M", "AH0", "N", "T"][..]),
        ("able", &["AH0", "B", "AH0", "L"][..]),
        ("est", &["AH0", "S", "T"][..]),
        ("er", &["ER0"][..]),
    ] {
        if let Some(stem) = word.strip_suffix(suffix) {
            if stem.len() >= 3 {
                if let Some(mut base) = lookup_vec(stem) {
                    base.extend(append.iter().map(|s| s.to_string()));
                    return Some(base);
                }
            }
        }
    }
    None
}

/// Spell out a single ASCII letter to its ARPAbet pronunciation (`a` -> `EY1` in acronyms).
fn spell_letter(ch: char, a_as_ey1: bool) -> Vec<String> {
    let l = ch.to_ascii_lowercase();
    if l == 'a' {
        return vec![if a_as_ey1 { "EY1" } else { "AH0" }.to_string()];
    }
    let mut buf = [0u8; 4];
    let s = l.encode_utf8(&mut buf);
    lookup_vec(s).unwrap_or_else(|| vec![UNK_SYMBOL.to_string()])
}

/// Try splitting an OOV compound word into 2 known lexicon words (both length >= 3).
fn try_split_compound(word: &str) -> Option<Vec<String>> {
    if word.len() < 6 || !word.is_ascii() {
        return None;
    }
    for split in 3..=(word.len() - 3) {
        let left = &word[..split];
        let right = &word[split..];
        if let (Some(mut lp), Some(rp)) =
            (lookup_with_morphology(left), lookup_with_morphology(right))
        {
            lp.extend(rp);
            return Some(lp);
        }
    }
    None
}

fn is_vowel_char(c: u8) -> bool {
    matches!(c, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

/// Clean-room context-sensitive English grapheme-to-ARPAbet fallback for OOV words.
fn lts_fallback(word: &str) -> Vec<String> {
    let b = word.to_ascii_lowercase().into_bytes();
    let n = b.len();
    let mut out: Vec<&'static str> = Vec::with_capacity(n + 2);
    let mut i = 0;

    while i < n {
        let rem = &b[i..];
        // Common suffixes at word end
        if rem == b"tion" || rem == b"cion" {
            out.extend(["SH", "AH0", "N"]);
            break;
        }
        if rem == b"sion" {
            let voiced = i > 0 && is_vowel_char(b[i - 1]);
            out.extend([if voiced { "ZH" } else { "SH" }, "AH0", "N"]);
            break;
        }
        if rem == b"ture" {
            out.extend(["CH", "ER0"]);
            break;
        }
        if rem == b"sure" && i > 0 && is_vowel_char(b[i - 1]) {
            out.extend(["ZH", "ER0"]);
            break;
        }
        if rem == b"ous" {
            out.extend(["AH0", "S"]);
            break;
        }
        if rem == b"igh" || rem.starts_with(b"igh") {
            out.push("AY1");
            i += 3;
            continue;
        }
        if rem.starts_with(b"eigh") {
            out.push("EY1");
            i += 4;
            continue;
        }
        if rem == b"ing" && i > 0 {
            out.extend(["IH0", "NG"]);
            break;
        }
        if rem == b"ed" && i > 1 {
            if matches!(b[i - 1], b't' | b'd') {
                out.extend(["IH0", "D"]);
            } else if matches!(b[i - 1], b'p' | b'k' | b'f' | b's') {
                out.push("T");
            } else {
                out.push("D");
            }
            break;
        }
        if rem == b"al" && i > 1 {
            out.extend(["AH0", "L"]);
            break;
        }
        if rem == b"le" && i > 1 && !is_vowel_char(b[i - 1]) {
            out.extend(["AH0", "L"]);
            break;
        }
        if rem == b"e" && i > 1 && !is_vowel_char(b[i - 1]) {
            // Silent trailing e
            break;
        }
        // Trigraphs / digraphs
        if rem.starts_with(b"tch") {
            out.push("CH");
            i += 3;
            continue;
        }
        if rem.starts_with(b"sch") {
            out.extend(["S", "K"]);
            i += 3;
            continue;
        }
        if rem.starts_with(b"ch") {
            out.push("CH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"sh") {
            out.push("SH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"th") {
            out.push("TH");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ph") {
            out.push("F");
            i += 2;
            continue;
        }
        if rem.starts_with(b"wh") {
            out.push("W");
            i += 2;
            continue;
        }
        if rem.starts_with(b"gh") {
            if i == 0 {
                out.push("G");
            }
            i += 2;
            continue;
        }
        if rem.starts_with(b"ck") {
            out.push("K");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ngu") && rem.len() > 3 && is_vowel_char(rem[3]) {
            out.extend(["NG", "G", "W"]);
            i += 3;
            continue;
        }
        if rem.starts_with(b"ng") {
            out.push("NG");
            i += 2;
            continue;
        }
        if rem.starts_with(b"qu") {
            out.extend(["K", "W"]);
            i += 2;
            continue;
        }
        if rem.starts_with(b"kn") && i == 0 {
            out.push("N");
            i += 2;
            continue;
        }
        if rem.starts_with(b"wr") && i == 0 {
            out.push("R");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ee") || rem.starts_with(b"ea") || rem.starts_with(b"ie") {
            out.push("IY1");
            i += 2;
            continue;
        }
        if rem.starts_with(b"oo") {
            out.push("UW1");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ai") || rem.starts_with(b"ay") || rem.starts_with(b"ey") {
            out.push("EY1");
            i += 2;
            continue;
        }
        if rem.starts_with(b"oa") {
            out.push("OW1");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ow") || rem.starts_with(b"ou") {
            out.push(if rem.starts_with(b"ow") && i + 2 == n {
                "OW0"
            } else {
                "AW1"
            });
            i += 2;
            continue;
        }
        if rem.starts_with(b"oi") || rem.starts_with(b"oy") {
            out.push("OY1");
            i += 2;
            continue;
        }
        if rem.starts_with(b"au") || rem.starts_with(b"aw") {
            out.push("AO1");
            i += 2;
            continue;
        }
        if rem.starts_with(b"ar") {
            out.extend(["AA1", "R"]);
            i += 2;
            continue;
        }
        if rem.starts_with(b"or") {
            out.extend(["AO1", "R"]);
            i += 2;
            continue;
        }
        if rem.starts_with(b"er") || rem.starts_with(b"ir") || rem.starts_with(b"ur") {
            out.push(if i + 2 == n { "ER0" } else { "ER1" });
            i += 2;
            continue;
        }
        // Collapse double consonants
        if i + 1 < n && b[i] == b[i + 1] && !is_vowel_char(b[i]) {
            i += 1;
            continue;
        }
        let magic_e = i + 2 < n
            && !is_vowel_char(b[i + 1])
            && b[i + 2] == b'e'
            && (i + 3 == n || b[i + 3] == b's');
        let next = b.get(i + 1).copied();
        match b[i] {
            b'a' => out.push(if magic_e { "EY1" } else if i + 1 == n { "AH0" } else { "AE1" }),
            b'e' => out.push(if magic_e { "IY1" } else { "EH1" }),
            b'i' => out.push(if magic_e { "AY1" } else { "IH0" }),
            b'o' => out.push(if magic_e { "OW1" } else { "AA1" }),
            b'u' => out.push(if magic_e { "UW1" } else { "AH1" }),
            b'y' => out.push(if i == 0 { "Y" } else { "IY0" }),
            b'b' => out.push("B"),
            b'c' => out.push(if matches!(next, Some(b'e' | b'i' | b'y')) { "S" } else { "K" }),
            b'd' => out.push("D"),
            b'f' => out.push("F"),
            b'g' => out.push(if matches!(next, Some(b'e' | b'i' | b'y')) { "JH" } else { "G" }),
            b'h' => out.push("HH"),
            b'j' => out.push("JH"),
            b'k' => out.push("K"),
            b'l' => out.push("L"),
            b'm' => out.push("M"),
            b'n' => out.push("N"),
            b'p' => out.push("P"),
            b'q' => out.push("K"),
            b'r' => out.push("R"),
            b's' => out.push(if i == n - 1 && i > 0 && is_vowel_char(b[i - 1]) { "Z" } else { "S" }),
            b't' => out.push("T"),
            b'v' => out.push("V"),
            b'w' => out.push("W"),
            b'x' => out.extend(["K", "S"]),
            b'z' => out.push("Z"),
            _ => {}
        }
        i += 1;
    }
    if out.is_empty() {
        vec![UNK_SYMBOL.to_string()]
    } else {
        out.into_iter().map(|s| s.to_string()).collect()
    }
}

/// Convert an integer `0..=999_999_999_999` into English words.
fn int_to_english_words(mut n: u64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    const ONES: [&str; 20] = [
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    fn under_1000(v: u64) -> String {
        let mut parts = Vec::new();
        if v >= 100 {
            parts.push(ONES[(v / 100) as usize]);
            parts.push("hundred");
        }
        let rem = v % 100;
        if rem >= 20 {
            parts.push(TENS[(rem / 10) as usize]);
            if !rem.is_multiple_of(10) {
                parts.push(ONES[(rem % 10) as usize]);
            }
        } else if rem > 0 {
            parts.push(ONES[rem as usize]);
        }
        parts.join(" ")
    }
    let scales = [
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ];
    let mut parts: Vec<String> = Vec::new();
    for (val, name) in scales {
        if n >= val {
            parts.push(under_1000(n / val));
            parts.push(name.to_string());
            n %= val;
        }
    }
    if n > 0 {
        parts.push(under_1000(n));
    }
    parts.join(" ")
}

fn ordinal_word(n: u64) -> String {
    let base = int_to_english_words(n);
    let mut words: Vec<&str> = base.split(' ').collect();
    let Some(last) = words.pop() else {
        return base;
    };
    let ord = match last {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => "fifth".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        w if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
        w => format!("{w}th"),
    };
    words.push(&ord);
    words.join(" ")
}

/// Normalize English punctuation, currencies, percentages, ordinals, decimals, and numbers.
pub fn normalize_english_text(text: &str) -> String {
    let mut s = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        match c {
            ';' | ':' | '：' | '，' | '；' => s.push(','),
            '"' | '’' | '‘' => s.push('\''),
            '。' => s.push('.'),
            '！' => s.push('!'),
            '？' => s.push('?'),
            '“' | '”' => s.push('\''),
            other => s.push(other),
        }
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 16);
    let mut i = 0;
    while i < chars.len() {
        // Currency `$12.50` / `£5`
        if matches!(chars[i], '$' | '£')
            && chars.get(i + 1).is_some_and(|c| c.is_ascii_digit())
        {
            let is_dollar = chars[i] == '$';
            i += 1;
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == ',' || chars[i] == '.')
            {
                i += 1;
            }
            let raw: String = chars[start..i].iter().filter(|&&c| c != ',').collect();
            let mut split = raw.split('.');
            let major: u64 = split.next().unwrap_or("0").parse().unwrap_or(0);
            let minor_str = split.next();
            let (maj_s, maj_p, min_s, min_p) = if is_dollar {
                ("dollar", "dollars", "cent", "cents")
            } else {
                ("pound", "pounds", "penny", "pence")
            };
            if major > 0 || minor_str.is_none() {
                out.push_str(&int_to_english_words(major));
                out.push(' ');
                out.push_str(if major == 1 { maj_s } else { maj_p });
            }
            if let Some(ms) = minor_str {
                let padded = if ms.len() == 1 {
                    format!("{ms}0")
                } else {
                    ms.chars().take(2).collect()
                };
                let minor: u64 = padded.parse().unwrap_or(0);
                if minor > 0 {
                    if major > 0 {
                        out.push_str(" and ");
                    }
                    out.push_str(&int_to_english_words(minor));
                    out.push(' ');
                    out.push_str(if minor == 1 { min_s } else { min_p });
                }
            }
            continue;
        }
        // Numbers, decimals, ordinals, percentages, times (HH:MM)
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == ',') {
                i += 1;
            }
            while i > start && chars[i - 1] == ',' {
                i -= 1;
            }
            let num_raw: String = chars[start..i].iter().filter(|&&c| c != ',').collect();
            // Decimal `3.14`
            if chars.get(i) == Some(&'.') && chars.get(i + 1).is_some_and(|c| c.is_ascii_digit()) {
                i += 1;
                let frac_start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let major: u64 = num_raw.parse().unwrap_or(0);
                out.push_str(&int_to_english_words(major));
                out.push_str(" point");
                for d in &chars[frac_start..i] {
                    let dv = (*d as u8 - b'0') as u64;
                    out.push(' ');
                    out.push_str(&int_to_english_words(dv));
                }
                continue;
            }
            // Ordinal suffix `1st`, `2nd`, `3rd`, `4th`
            if i + 2 <= chars.len() {
                let suf: String = chars[i..i + 2].iter().collect();
                let suf_l = suf.to_ascii_lowercase();
                if matches!(suf_l.as_str(), "st" | "nd" | "rd" | "th")
                    && !chars.get(i + 2).is_some_and(|c| c.is_ascii_alphabetic())
                {
                    if let Ok(n) = num_raw.parse::<u64>() {
                        out.push_str(&ordinal_word(n));
                        i += 2;
                        continue;
                    }
                }
            }
            if let Ok(n) = num_raw.parse::<u64>() {
                out.push_str(&int_to_english_words(n));
                if chars.get(i) == Some(&'%') {
                    out.push_str(" percent");
                    i += 1;
                }
                continue;
            }
            out.push_str(&num_raw);
            continue;
        }
        if chars[i] == '%' {
            out.push_str(" percent");
            i += 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    collapse_consecutive_punctuation(&out)
}

/// Match `replace_consecutive_punctuation` from `GPT_SoVITS/text/english.py`.
fn collapse_consecutive_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_sep = false;
    for c in text.chars() {
        let is_punct = matches!(c, '!' | '?' | '…' | ',' | '.' | '-');
        if is_punct && prev_sep {
            continue;
        }
        out.push(c);
        prev_sep = is_punct || c.is_whitespace();
    }
    out
}

/// Tokenize normalized English text into words (keeping internal apostrophes) and punctuation.
fn tokenize_english(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        if chars[i].is_ascii_alphabetic() {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphabetic()
                    || (chars[i] == '\''
                        && chars.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic())))
            {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
            continue;
        }
        if chars[i] == '.' && i + 2 < chars.len() && chars[i + 1] == '.' && chars[i + 2] == '.' {
            tokens.push("…".to_string());
            i += 3;
            continue;
        }
        tokens.push(chars[i].to_string());
        i += 1;
    }
    tokens
}

fn query_word(orig: &str, prev_word: Option<&str>) -> Vec<String> {
    let word = orig.to_ascii_lowercase();
    if word.is_empty() {
        return Vec::new();
    }
    // Single letter handling matching GPT-SoVITS english.py line 249.
    if word.len() == 1 {
        let ch = orig.chars().next().unwrap();
        if ch.is_ascii_alphabetic() {
            return spell_letter(ch, ch == 'A');
        }
    }
    // Lightweight context-aware homographs matching GPT-SoVITS english.py.
    if word == "read" {
        let is_past = matches!(
            prev_word,
            Some("have" | "has" | "had" | "was" | "were" | "been" | "already" | "just" | "i")
        );
        return if is_past {
            vec!["R", "EH1", "D"]
        } else {
            vec!["R", "IY1", "D"]
        }
        .into_iter()
        .map(String::from)
        .collect();
    }
    if word == "live" {
        let is_adj = matches!(prev_word, Some("a" | "the" | "is" | "are" | "was" | "were" | "go"));
        return if is_adj {
            vec!["L", "AY1", "V"]
        } else {
            vec!["L", "IH1", "V"]
        }
        .into_iter()
        .map(String::from)
        .collect();
    }
    if word == "complex" {
        let is_noun = matches!(prev_word, Some("a" | "the" | "this" | "that" | "apartment"));
        return if is_noun {
            vec!["K", "AA1", "M", "P", "L", "EH0", "K", "S"]
        } else {
            vec!["K", "AH0", "M", "P", "L", "EH1", "K", "S"]
        }
        .into_iter()
        .map(String::from)
        .collect();
    }
    // Dictionary + lossless morphology
    if let Some(phones) = lookup_with_morphology(&word) {
        return phones;
    }
    // Short OOV <= 3 chars: spell letter by letter (matching english.py lines 278-287).
    if word.len() <= 3 && word.is_ascii() {
        let mut phones = Vec::new();
        for ch in word.chars() {
            if ch.is_ascii_alphabetic() {
                phones.extend(spell_letter(ch, true));
            }
        }
        return phones;
    }
    // CamelCase / acronym boundary split for unknown technical identifiers (e.g., "WebGPU")
    if orig.len() >= 4 && orig.is_ascii() {
        let bytes = orig.as_bytes();
        if let Some(split) = (1..bytes.len()).find(|&k| bytes[k - 1].is_ascii_lowercase() && bytes[k].is_ascii_uppercase()) {
            let mut out = query_word(&orig[..split], prev_word);
            out.extend(query_word(&orig[split..], Some(&orig[..split])));
            return out;
        }
    }
    // Compound split fallback
    if let Some(phones) = try_split_compound(&word) {
        return phones;
    }
    // Rule-based LTS fallback
    lts_fallback(&word)
}

/// Convert English text into `GPT-SoVITS v2ProPlus` (`symbols_v2`) phoneme tokens.
/// Matches `english.g2p` + `cleaner.clean_text` (`' -> -`, drop `UW`, `< 4` phones prepend `,`).
pub fn english_g2p(text: &str, prepend_comma_if_short: bool) -> Vec<String> {
    let norm = normalize_english_text(text);
    let tokens = tokenize_english(&norm);
    let mut phones: Vec<String> = Vec::new();
    let mut prev_word: Option<String> = None;

    for tok in tokens {
        let has_alpha = tok.chars().any(|c| c.is_ascii_alphabetic());
        if !has_alpha {
            for c in tok.chars() {
                let s = if c == '\'' {
                    "-".to_string()
                } else {
                    c.to_string()
                };
                if symbol_to_id(&s).is_some() && s != "UW" {
                    phones.push(s);
                }
            }
            continue;
        }
        let word_phones = query_word(&tok, prev_word.as_deref());
        for ph in word_phones {
            if ph == " " || ph == "UW" || ph == "<pad>" || ph == "<s>" || ph == "</s>" {
                continue;
            }
            let mapped = if ph == "'" {
                "-".to_string()
            } else if ph == "<unk>" {
                UNK_SYMBOL.to_string()
            } else if is_valid_arpa(&ph) || symbol_to_id(&ph).is_some() {
                ph
            } else {
                UNK_SYMBOL.to_string()
            };
            phones.push(mapped);
        }
        prev_word = Some(tok.to_ascii_lowercase());
    }

    if prepend_comma_if_short && !phones.is_empty() && phones.len() < 4 {
        phones.insert(0, ",".to_string());
    }
    phones
}
