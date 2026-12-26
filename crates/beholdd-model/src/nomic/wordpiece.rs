//! Uncased BERT WordPiece. GGUF marks initial pieces with U+2581 and stores
//! continuation pieces without the "##" prefix of the original vocabulary.

use std::collections::HashMap;

use anyhow::{ensure, Context, Result};
use beholdd_format::{gguf::Value, Gguf};
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

const SPECIALS: [(&str, usize); 5] = [
    ("[PAD]", 0),
    ("[UNK]", 100),
    ("[CLS]", 101),
    ("[SEP]", 102),
    ("[MASK]", 103),
];

pub(super) struct WordPiece {
    initial: HashMap<String, usize>,
    continuation: HashMap<String, usize>,
}

impl WordPiece {
    pub(super) fn load(gguf: &Gguf) -> Result<Self> {
        let meta = gguf.metadata();
        ensure!(
            meta.get("tokenizer.ggml.model").and_then(Value::as_str) == Some("bert"),
            "expected a BERT WordPiece tokenizer"
        );
        for (key, expected) in [
            ("bos_token_id", 101),
            ("eos_token_id", 102),
            ("padding_token_id", 0),
            ("unknown_token_id", 100),
            ("token_type_count", 2),
        ] {
            ensure!(
                meta.get(&format!("tokenizer.ggml.{key}"))
                    .and_then(Value::as_u64)
                    == Some(expected),
                "unexpected BERT {key}"
            );
        }
        let tokens = meta
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_arr)
            .context("missing BERT vocabulary")?;
        ensure!(
            tokens.len() == super::VOCAB,
            "unexpected BERT vocabulary size"
        );
        for (piece, id) in SPECIALS {
            ensure!(
                tokens[id].as_str() == Some(piece),
                "invalid BERT special token {id}"
            );
        }
        let mut table = Self {
            initial: HashMap::new(),
            continuation: HashMap::new(),
        };
        for (id, token) in tokens.iter().enumerate() {
            let text = token.as_str().context("non-string BERT piece")?;
            ensure!(
                !text.is_empty() && text.len() <= 512,
                "invalid BERT token length"
            );
            let previous = if let Some(start) = text.strip_prefix('▁') {
                table.initial.insert(start.into(), id)
            } else {
                table.continuation.insert(text.into(), id)
            };
            ensure!(previous.is_none(), "duplicate BERT piece at id {id}");
        }
        Ok(table)
    }

    // An unknown suffix invalidates the whole word, including any earlier matches.
    fn push_word(&self, word: &str, ids: &mut Vec<usize>) {
        if word.is_empty() {
            return;
        }
        let start = ids.len();
        let mut rest = word;
        if word.chars().take(101).count() > 100 {
            ids.push(100);
            return;
        }
        while !rest.is_empty() {
            let table = if ids.len() == start {
                &self.initial
            } else {
                &self.continuation
            };
            let mut ends = rest.char_indices().map(|(i, ch)| i + ch.len_utf8()).rev();
            let Some((end, id)) = ends.find_map(|end| table.get(&rest[..end]).map(|&id| (end, id)))
            else {
                ids.truncate(start);
                ids.push(100);
                return;
            };
            ids.push(id);
            rest = &rest[end..];
        }
    }

    pub(super) fn encode(&self, mut text: &str) -> Vec<usize> {
        let mut ids = vec![101];
        let mut word = String::new();
        while !text.is_empty() && ids.len() <= super::CONTEXT {
            if text.starts_with('[') {
                if let Some((piece, id)) =
                    SPECIALS.iter().find(|(piece, _)| text.starts_with(piece))
                {
                    self.push_word(&word, &mut ids);
                    word.clear();
                    ids.push(*id);
                    text = &text[piece.len()..];
                    continue;
                }
            }
            let ch = text.chars().next().unwrap();
            text = &text[ch.len_utf8()..];
            if ch.is_whitespace() {
                self.push_word(&word, &mut ids);
                word.clear();
            } else if ch == '\u{fffd}' || ch.general_category_group() == GeneralCategoryGroup::Other
            {
                continue;
            } else if ch.is_ascii_punctuation()
                || ch.general_category_group() == GeneralCategoryGroup::Punctuation
                || is_cjk(ch)
            {
                self.push_word(&word, &mut ids);
                word.clear();
                self.push_word(ch.encode_utf8(&mut [0; 4]), &mut ids);
            } else if word.len() <= 400 {
                // Keep a bounded prefix even for an arbitrarily long unknown word.
                word.extend(
                    ch.to_lowercase()
                        .nfd()
                        .filter(|c| c.general_category() != GeneralCategory::NonspacingMark),
                );
            }
        }
        self.push_word(&word, &mut ids);
        ids.push(102);
        ids
    }
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4e00..=0x9fff | 0x3400..=0x4dbf | 0x20000..=0x2a6df
        | 0x2a700..=0x2b73f | 0x2b740..=0x2b81f | 0x2b820..=0x2ceaf
        | 0xf900..=0xfaff | 0x2f800..=0x2fa1f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncased_wordpiece_keeps_boundaries_and_rolls_back_partial_words() {
        let vocab = WordPiece {
            initial: [
                ("cafe".into(), 1),
                ("!".into(), 2),
                ("茶".into(), 3),
                ("ca".into(), 4),
            ]
            .into(),
            continuation: [("s".into(), 5), ("é".into(), 6)].into(),
        };
        assert_eq!(vocab.encode("Cafés!茶"), [101, 1, 5, 2, 3, 102]);
        assert_eq!(
            vocab.encode("CAFE\u{301}\t[MASK]cafeX"),
            [101, 1, 103, 100, 102]
        );
        assert_eq!(vocab.encode(&"a".repeat(1000)), [101, 100, 102]);
    }
}
