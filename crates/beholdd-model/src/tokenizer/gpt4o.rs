//! Ordered word alternatives in OpenAI's o200k_base pretokenizer.
//! https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py

use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

use super::{is_letter, is_number};

// Uppercase/titlecase and lowercase use disjoint classes. Modifier letters,
// other letters and all three kinds of combining mark belong to both.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Upper,
    Lower,
    Both,
    Other,
}

fn classify(c: char) -> Class {
    use GeneralCategory::*;
    match c.general_category() {
        UppercaseLetter | TitlecaseLetter => Class::Upper,
        LowercaseLetter => Class::Lower,
        ModifierLetter | OtherLetter | NonspacingMark | SpacingMark | EnclosingMark => Class::Both,
        _ => Class::Other,
    }
}

fn contraction(chars: &[(usize, char)]) -> usize {
    let get = |i: usize| chars.get(i).map(|p| p.1.to_ascii_lowercase());
    if get(0) != Some('\'') {
        return 0;
    }
    match (get(1), get(2)) {
        // U+017F also folds to 's' in the case-insensitive suffix expression.
        (Some('s' | 'ſ' | 't' | 'm' | 'd'), _) => 2,
        (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l')) => 3,
        _ => 0,
    }
}

/// Length in scalars, including an optional prefix and contraction. A failed
/// match leaves the original input available to number and punctuation rules.
pub(super) fn word_len(chars: &[(usize, char)]) -> Option<usize> {
    let &(_, first) = chars.first()?;
    let prefix =
        usize::from(!matches!(first, '\r' | '\n') && !is_letter(first) && !is_number(first));
    let mut end = prefix;

    // Try U* L+ first. If the greedy U* consumed every possible L, backtrack
    // to the last overlapping character. A leading mark can also give back
    // the optional prefix. Only if this fails do we use U+ L*.
    let mut last_overlap = (prefix == 1 && classify(first) == Class::Both).then_some(1);
    while let Some(&(_, c)) = chars.get(end) {
        match classify(c) {
            Class::Upper => end += 1,
            Class::Both => {
                end += 1;
                last_overlap = Some(end);
            }
            _ => break,
        }
    }
    let upper_end = end;
    while chars
        .get(end)
        .is_some_and(|&(_, c)| matches!(classify(c), Class::Lower | Class::Both))
    {
        end += 1;
    }
    if end == upper_end {
        if let Some(boundary) = last_overlap {
            end = boundary;
        } else if end == prefix {
            return None;
        }
    }
    Some(end + contraction(&chars[end..]))
}

#[cfg(test)]
mod tests {
    use super::super::{bpe_words, PreTokenizer};

    #[test]
    fn mixed_case_contractions_and_non_ascii_word_boundaries() {
        for (text, expected) in [
            (
                "XMLHttpRequest caféNaïve I'M we're she'll they'D",
                vec![
                    "XMLHttp", "Request", " café", "Naïve", " I'M", " we're", " she'll", " they'D",
                ],
            ),
            (
                "AB漢CD ǅǄǆΩΨα \u{301}ABC e\u{301}Bay",
                vec![
                    "AB漢",
                    "CD",
                    " ǅǄǆ",
                    "ΩΨα",
                    " \u{301}",
                    "ABC",
                    " e\u{301}",
                    "Bay",
                ],
            ),
            ("\u{301}AB", vec!["\u{301}", "AB"]),
            (
                "e\u{301}cho🚀Go A'VEdone",
                vec!["e\u{301}cho", "🚀Go", " A'VE", "done"],
            ),
            (
                "परीक्षा中文العربية𝟜١²34",
                vec!["परीक्षा中文العربية", "𝟜١²", "34"],
            ),
            (
                "a!?\r\n//b   c    \n \t",
                vec!["a", "!?\r\n//", "b", "  ", " c", "    \n", " \t"],
            ),
            ("  12345678", vec![" ", " ", "123", "456", "78"]),
            ("", vec![]),
        ] {
            let actual = bpe_words(text, PreTokenizer::Gpt4o);
            assert_eq!(actual, expected, "{text:?}");
            assert_eq!(actual.concat(), text);
        }
    }
}
