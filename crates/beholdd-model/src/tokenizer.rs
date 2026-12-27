//! Native GPT-2 byte-level BPE tokenizers as stored in GGUF metadata.
//!
//! `qwen2` and `qwen35` use distinct pretokenizers. Qwen3.5 joins Unicode combining
//! marks to letter runs. Phi-4 Mini uses the ordered GPT-4o case and mark rules.
//!
//! Token pieces are bytes, not independently valid UTF-8 strings. In particular, one
//! Unicode scalar may be split across several tokens. Use [`Qwen2Tokenizer::append_token_bytes`]
//! while streaming, and validate UTF-8 only after complete pieces have been joined.

mod gpt4o;

use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use beholdd_format::gguf::{Gguf, Value};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

const TOKEN_NORMAL: u64 = 1;
const TOKEN_UNKNOWN: u64 = 2;
const TOKEN_CONTROL: u64 = 3;
const TOKEN_USER_DEFINED: u64 = 4;
const TOKEN_UNUSED: u64 = 5;
const TOKEN_BYTE: u64 = 6;
const MAX_SPECIAL_TOKENS: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

#[derive(Debug)]
struct Token {
    text: String,
    kind: TokenKind,
}

#[derive(Debug)]
struct SpecialToken {
    text: String,
    id: u32,
    kind: TokenKind,
}

#[derive(Debug, Clone, Copy)]
struct Merge {
    rank: u32,
    result: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokenizer {
    Qwen2,
    Qwen35,
    Dbrx,
    Gpt4o,
    Pixtral,
}

/// A GPT-2 byte-level BPE tokenizer loaded from GGUF metadata.
///
/// The historical type name is retained; the exact word splitting profile
/// is selected by metadata. No Unicode normalization is introduced: the pinned
/// llama.cpp GGUF BPE path splits the original text, unlike some HF JSON tokenizers.
///
/// `encode` obeys the checkpoint's `add_bos_token` and `add_eos_token` flags. The
/// Qwen3-Coder checkpoint used by beholdd sets `add_bos_token = false`, has no usable
/// BOS ID, and declares `<|im_end|>` (151645) as EOS.
#[derive(Debug)]
pub struct Qwen2Tokenizer {
    pretokenizer: PreTokenizer,
    tokens: Vec<Token>,
    // Only Pixtral looks up whole pretokens at runtime. All other profiles
    // need just the single-byte alphabet and prevalidated pair transitions.
    whole_tokens: HashMap<String, u32>,
    byte_ids: Box<[Option<u32>; 256]>,
    merges: HashMap<(u32, u32), Merge>,
    specials: Vec<SpecialToken>,
    bos_token_id: Option<u32>,
    eos_token_id: u32,
    padding_token_id: Option<u32>,
    add_bos_token: bool,
    add_eos_token: bool,
    chat_template: Option<String>,
}

impl Qwen2Tokenizer {
    /// Load the tokenizer vocabulary, merge ranks, and token policy from a GGUF.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let meta = gguf.metadata();
        let model = required_str(meta, "tokenizer.ggml.model")?;
        if model != "gpt2" {
            bail!("unsupported tokenizer.ggml.model {model:?}; expected \"gpt2\"");
        }
        let pre = required_str(meta, "tokenizer.ggml.pre")?;
        let pretokenizer = match pre {
            "qwen2" => PreTokenizer::Qwen2,
            "qwen35" => PreTokenizer::Qwen35,
            "dbrx" if gguf.arch() == Some("phi3") => PreTokenizer::Dbrx,
            "gpt-4o"
                if gguf.arch() == Some("phi3")
                    && meta.get("general.name").and_then(Value::as_str)
                        == Some("Phi 4 Mini Instruct") =>
            {
                PreTokenizer::Gpt4o
            }
            "pixtral" if matches!(gguf.arch(), Some("nemotron_h" | "nemotron_h_moe")) => {
                PreTokenizer::Pixtral
            }
            _ => bail!("unsupported tokenizer.ggml.pre {pre:?} for this architecture"),
        };

        let token_values = required_array(meta, "tokenizer.ggml.tokens")?;
        let type_values = required_array(meta, "tokenizer.ggml.token_type")?;
        if token_values.len() != type_values.len() {
            bail!(
                "tokenizer has {} token strings but {} token types",
                token_values.len(),
                type_values.len()
            );
        }
        let _ = u32::try_from(token_values.len())
            .context("tokenizer vocabulary has more than u32::MAX entries")?;

        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(token_values.len())
            .map_err(|error| anyhow!("cannot allocate tokenizer vocabulary: {error}"))?;
        // Borrow metadata during validation; the index is not part of the
        // ordinary resident tokenizer. Phi's extra spelling lives as long as it.
        let mut phi_spelling = String::new();
        let mut token_to_id: HashMap<&str, u32> = HashMap::new();
        token_to_id
            .try_reserve(token_values.len())
            .map_err(|error| anyhow!("cannot allocate tokenizer token index: {error}"))?;
        let mut specials = Vec::new();
        specials
            .try_reserve(token_values.len().min(256))
            .map_err(|error| anyhow!("cannot allocate tokenizer special-token index: {error}"))?;

        for (index, (text_value, type_value)) in
            token_values.iter().zip(type_values.iter()).enumerate()
        {
            let text = value_str(text_value, "tokenizer.ggml.tokens", index)?;
            let token_type = type_value.as_u64().ok_or_else(|| {
                anyhow!("tokenizer.ggml.token_type[{index}] is not a non-negative integer")
            })?;
            let id = u32::try_from(index).context("token ID does not fit u32")?;
            let kind = match token_type {
                TOKEN_NORMAL => TokenKind::Normal,
                TOKEN_UNKNOWN => TokenKind::Unknown,
                TOKEN_CONTROL => TokenKind::Control,
                TOKEN_USER_DEFINED => TokenKind::UserDefined,
                TOKEN_UNUSED => TokenKind::Unused,
                TOKEN_BYTE => TokenKind::Byte,
                0 => TokenKind::Unused,
                _ => bail!("unsupported GGUF token type {token_type} at ID {id}"),
            };
            let owned = clone_string(text, "token text")?;
            if token_to_id.insert(text, id).is_some() {
                bail!("duplicate tokenizer token text at ID {id}: {text:?}");
            }
            if matches!(
                kind,
                TokenKind::Unknown | TokenKind::Control | TokenKind::UserDefined
            ) {
                if specials.len() == MAX_SPECIAL_TOKENS {
                    bail!(
                        "tokenizer has more than {MAX_SPECIAL_TOKENS} special tokens; refusing pathological partition cost"
                    );
                }
                if text.is_empty() {
                    bail!("special token ID {id} has empty text");
                }
                specials.push(SpecialToken {
                    text: clone_string(text, "special token text")?,
                    id,
                    kind,
                });
            }
            tokens.push(Token { text: owned, kind });
        }
        specials.sort_unstable_by(|left, right| {
            right
                .text
                .len()
                .cmp(&left.text.len())
                .then_with(|| left.id.cmp(&right.id))
        });

        // This exact export marks U+FFFD as control 5809, while seven BPE
        // entries still reference its reversible GPT-2 byte spelling. Give
        // those entries the same ID, including when 5809 is an intermediate
        // merge. Preserve strict missing-symbol rejection everywhere else.
        if pretokenizer == PreTokenizer::Dbrx
            && gguf.metadata().get("general.name").and_then(Value::as_str)
                == Some("Phi 4 Reasoning Plus")
            && meta
                .get("tokenizer.ggml.unknown_token_id")
                .and_then(Value::as_u64)
                == Some(5809)
            && matches!(tokens.get(5809), Some(token) if token.text == "\u{fffd}" && matches!(token.kind, TokenKind::Control))
        {
            phi_spelling.extend("\u{fffd}".bytes().map(|b| byte_to_unicode()[b as usize]));
            anyhow::ensure!(
                token_to_id.insert(&phi_spelling, 5809).is_none(),
                "ambiguous byte spelling for Phi-4 replacement token"
            );
        }
        let merge_values = required_array(meta, "tokenizer.ggml.merges")?;
        let mut merges = HashMap::new();
        merges
            .try_reserve(merge_values.len())
            .map_err(|error| anyhow!("cannot allocate tokenizer merge table: {error}"))?;
        let mut merged = String::new();
        for (rank, value) in merge_values.iter().enumerate() {
            let merge = value_str(value, "tokenizer.ggml.merges", rank)?;
            let (left, right) = merge.split_once(' ').ok_or_else(|| {
                anyhow!("tokenizer.ggml.merges[{rank}] is not a two-token merge: {merge:?}")
            })?;
            if left.is_empty() || right.is_empty() || right.contains(' ') {
                bail!("tokenizer.ggml.merges[{rank}] is not a two-token merge: {merge:?}");
            }
            let &left_id = token_to_id
                .get(left)
                .ok_or_else(|| anyhow!("merge {rank} references unknown left token {left:?}"))?;
            let &right_id = token_to_id
                .get(right)
                .ok_or_else(|| anyhow!("merge {rank} references unknown right token {right:?}"))?;
            merged.clear();
            merged
                .try_reserve(merge.len())
                .context("reserving BPE merge text")?;
            merged.push_str(left);
            merged.push_str(right);
            let &declared = token_to_id
                .get(merged.as_str())
                .ok_or_else(|| anyhow!("merge {rank} produces unknown token {merged:?}"))?;
            // A BPE symbol that reaches 5809 through byte merges still has
            // its reversible spelling. A literal U+FFFD in a subsequent rule
            // names that same ID, but is not the text to concatenate.
            let result = if !phi_spelling.is_empty() && (left == "\u{fffd}" || right == "\u{fffd}")
            {
                merged.clear();
                merged.push_str(if left_id == 5809 { &phi_spelling } else { left });
                merged.push_str(if right_id == 5809 {
                    &phi_spelling
                } else {
                    right
                });
                *token_to_id.get(merged.as_str()).with_context(|| {
                    format!("merge {rank} produces unknown byte spelling {merged:?}")
                })?
            } else {
                declared
            };
            let transition = Merge {
                rank: u32::try_from(rank)?,
                result,
            };
            if merges.insert((left_id, right_id), transition).is_some() {
                bail!("duplicate tokenizer merge pair at rank {rank}: {merge:?}");
            }
        }

        // Metadata may omit bytes that this model never encounters. Keep
        // rejection lazy, including for synthetic and restricted vocabularies.
        let byte_ids = Box::new(byte_to_unicode().map(|ch| {
            let mut buf = [0; 4];
            let spelling: &str = ch.encode_utf8(&mut buf);
            token_to_id.get(spelling).copied()
        }));
        let mut whole_tokens = HashMap::new();
        if pretokenizer == PreTokenizer::Pixtral {
            whole_tokens
                .try_reserve(token_to_id.len())
                .context("reserving Pixtral token index")?;
            for (text, id) in token_to_id {
                whole_tokens.insert(clone_string(text, "Pixtral token text")?, id);
            }
        }

        let eos_token_id = required_token_id(meta, "tokenizer.ggml.eos_token_id", tokens.len())?;
        let bos_token_id = optional_token_id(meta, "tokenizer.ggml.bos_token_id", tokens.len())?;
        let padding_token_id =
            optional_token_id(meta, "tokenizer.ggml.padding_token_id", tokens.len())?;
        let add_bos_token = optional_bool(meta, "tokenizer.ggml.add_bos_token")?.unwrap_or(false);
        let add_eos_token = optional_bool(meta, "tokenizer.ggml.add_eos_token")?.unwrap_or(false);
        if add_bos_token && bos_token_id.is_none() {
            bail!("tokenizer requests a BOS token but has no tokenizer.ggml.bos_token_id");
        }
        let chat_template = meta
            .get("tokenizer.chat_template")
            .map(|value| {
                let template = value
                    .as_str()
                    .ok_or_else(|| anyhow!("tokenizer.chat_template is not a string"))?;
                clone_string(template, "chat template")
            })
            .transpose()?;

        Ok(Self {
            pretokenizer,
            tokens,
            whole_tokens,
            byte_ids,
            merges,
            specials,
            bos_token_id,
            eos_token_id,
            padding_token_id,
            add_bos_token,
            add_eos_token,
            chat_template,
        })
    }

    /// Encode UTF-8 text into token IDs.
    ///
    /// If `parse_special` is true, control-token spellings such as `<|im_start|>` are
    /// recognized as one token. User-defined tokens are recognized in either mode, as
    /// required by the GGUF token-type contract and llama.cpp behavior.
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        let mut output = Vec::new();
        output
            .try_reserve(text.len().saturating_add(2))
            .map_err(|error| anyhow!("cannot allocate token output: {error}"))?;
        if self.add_bos_token {
            output.push(self.bos_token_id.expect("validated BOS metadata"));
        }

        let mut cursor = 0;
        while cursor < text.len() {
            let next = self.next_special(&text[cursor..], parse_special);
            let Some((relative, special)) = next else {
                self.encode_plain(&text[cursor..], &mut output)?;
                break;
            };
            let position = cursor
                .checked_add(relative)
                .context("special-token position overflow")?;
            self.encode_plain(&text[cursor..position], &mut output)?;
            output.push(special.id);
            cursor = position
                .checked_add(special.text.len())
                .context("special-token end overflow")?;
        }
        if self.add_eos_token {
            output.push(self.eos_token_id);
        }
        Ok(output)
    }

    /// Decode token IDs to their original bytes.
    ///
    /// With `render_special = false`, control and unknown tokens (including EOS) are
    /// omitted. User-defined tokens remain literal in both modes. Undefined and unused
    /// vocabulary entries never render.
    pub fn decode_bytes(&self, ids: &[u32], render_special: bool) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for &id in ids {
            self.append_token_bytes(id, render_special, &mut bytes)?;
        }
        Ok(bytes)
    }

    /// Append one token's raw bytes using the same rendering policy as [`Self::decode_bytes`].
    /// On error the original bytes and length of `output` are preserved.
    pub fn append_token_bytes(
        &self,
        id: u32,
        render_special: bool,
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let token = self
            .tokens
            .get(usize::try_from(id).context("token ID does not fit usize")?)
            .ok_or_else(|| anyhow!("token ID {id} is outside the vocabulary"))?;
        match token.kind {
            TokenKind::Normal => {
                let start = output.len();
                output
                    .try_reserve(token.text.len())
                    .map_err(|error| anyhow!("cannot allocate decoded bytes: {error}"))?;
                let reverse = unicode_to_byte();
                for character in token.text.chars() {
                    let Some(&Some(byte)) = reverse.get(character as usize) else {
                        output.truncate(start);
                        bail!("normal token ID {id} contains non-GPT-2 character {character:?}");
                    };
                    output.push(byte);
                }
            }
            TokenKind::Byte => append_bytes(output, &[parse_byte_token(&token.text, id)?])?,
            TokenKind::UserDefined => append_bytes(output, token.text.as_bytes())?,
            TokenKind::Unknown | TokenKind::Control if render_special => {
                append_bytes(output, token.text.as_bytes())?;
            }
            TokenKind::Unknown | TokenKind::Control | TokenKind::Unused => {}
        }
        Ok(())
    }

    /// Decode token IDs and require the complete result to be valid UTF-8.
    pub fn decode(&self, ids: &[u32], render_special: bool) -> Result<String> {
        String::from_utf8(self.decode_bytes(ids, render_special)?)
            .context("decoded token sequence is not valid UTF-8")
    }

    /// Number of entries in the vocabulary.
    pub fn vocab_len(&self) -> usize {
        self.tokens.len()
    }

    /// Exact GGUF pretokenizer profile, useful when reporting tokenizer provenance.
    pub fn pretokenizer(&self) -> &'static str {
        match self.pretokenizer {
            PreTokenizer::Qwen2 => "qwen2",
            PreTokenizer::Qwen35 => "qwen35",
            PreTokenizer::Dbrx => "dbrx",
            PreTokenizer::Gpt4o => "gpt-4o",
            PreTokenizer::Pixtral => "pixtral",
        }
    }

    /// Optional BOS token ID declared by the checkpoint.
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// EOS token ID declared by the checkpoint.
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Optional padding token ID declared by the checkpoint.
    pub fn padding_token_id(&self) -> Option<u32> {
        self.padding_token_id
    }

    /// Whether the checkpoint requests automatic BOS insertion.
    pub fn adds_bos_token(&self) -> bool {
        self.add_bos_token
    }

    /// Whether the checkpoint requests automatic EOS insertion.
    pub fn adds_eos_token(&self) -> bool {
        self.add_eos_token
    }

    /// The checkpoint's raw Jinja chat template, if present.
    ///
    /// This crate does not interpret Jinja. Callers needing tools or arbitrary chat
    /// template behavior must render this template before passing the result to
    /// [`Self::encode`] with `parse_special = true`.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    fn next_special<'a>(
        &'a self,
        text: &str,
        parse_special: bool,
    ) -> Option<(usize, &'a SpecialToken)> {
        let mut best: Option<(usize, &SpecialToken)> = None;
        for special in &self.specials {
            if !parse_special && matches!(special.kind, TokenKind::Unknown | TokenKind::Control) {
                continue;
            }
            let Some(position) = text.find(&special.text) else {
                continue;
            };
            match best {
                None => best = Some((position, special)),
                Some((best_position, best_special))
                    if position < best_position
                        || (position == best_position
                            && special.text.len() > best_special.text.len()) =>
                {
                    best = Some((position, special));
                }
                _ => {}
            }
        }
        best
    }

    fn encode_plain(&self, text: &str, output: &mut Vec<u32>) -> Result<()> {
        // Each pretoken can emit at most one ID per input byte. Use the tail
        // of the caller's output as the merge workspace, never crossing a
        // pretoken or an already emitted special token.
        let mut whole = String::new();
        for word in bpe_words(text, self.pretokenizer) {
            if self.pretokenizer == PreTokenizer::Pixtral {
                let map = byte_to_unicode();
                whole.clear();
                whole.extend(word.bytes().map(|b| map[usize::from(b)]));
                if let Some(&id) = self.whole_tokens.get(&whole) {
                    if matches!(self.tokens[id as usize].kind, TokenKind::Normal) {
                        output.push(id);
                        continue;
                    }
                }
            }
            let start = output.len();
            for byte in word.bytes() {
                let id = self.byte_ids[usize::from(byte)].ok_or_else(|| {
                    anyhow!("tokenizer vocabulary is missing byte token {byte:#04x}")
                })?;
                output.push(id);
            }
            loop {
                // Equal ranks must merge leftmost first. A merge can enable a
                // higher-priority pair on either side, so reconsider both.
                let mut best: Option<(usize, Merge)> = None;
                for (index, pair) in output[start..].windows(2).enumerate() {
                    let Some(&merge) = self.merges.get(&(pair[0], pair[1])) else {
                        continue;
                    };
                    if best.is_none_or(|(_, prev)| merge.rank < prev.rank) {
                        best = Some((start + index, merge));
                    }
                }
                let Some((index, merge)) = best else {
                    break;
                };
                output[index] = merge.result;
                output.remove(index + 1);
            }
        }
        Ok(())
    }
}

fn required_str<'a>(
    meta: &'a std::collections::BTreeMap<String, Value>,
    key: &str,
) -> Result<&'a str> {
    meta.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("missing or non-string GGUF metadata {key}"))
}

fn required_array<'a>(
    meta: &'a std::collections::BTreeMap<String, Value>,
    key: &str,
) -> Result<&'a [Value]> {
    meta.get(key)
        .and_then(Value::as_arr)
        .ok_or_else(|| anyhow!("missing or non-array GGUF metadata {key}"))
}

fn value_str<'a>(value: &'a Value, key: &str, index: usize) -> Result<&'a str> {
    value
        .as_str()
        .ok_or_else(|| anyhow!("{key}[{index}] is not a string"))
}

fn required_token_id(
    meta: &std::collections::BTreeMap<String, Value>,
    key: &str,
    vocab_len: usize,
) -> Result<u32> {
    optional_token_id(meta, key, vocab_len)?.ok_or_else(|| anyhow!("missing GGUF metadata {key}"))
}

fn optional_token_id(
    meta: &std::collections::BTreeMap<String, Value>,
    key: &str,
    vocab_len: usize,
) -> Result<Option<u32>> {
    let Some(value) = meta.get(key) else {
        return Ok(None);
    };
    let raw = value
        .as_u64()
        .ok_or_else(|| anyhow!("GGUF metadata {key} is not a non-negative integer"))?;
    let id = u32::try_from(raw).with_context(|| format!("GGUF metadata {key} does not fit u32"))?;
    if usize::try_from(id).context("token ID does not fit usize")? >= vocab_len {
        bail!("GGUF metadata {key}={id} is outside vocabulary length {vocab_len}");
    }
    Ok(Some(id))
}

fn optional_bool(
    meta: &std::collections::BTreeMap<String, Value>,
    key: &str,
) -> Result<Option<bool>> {
    match meta.get(key) {
        None => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => bail!("GGUF metadata {key} is not a boolean"),
    }
}

fn clone_string(value: &str, description: &str) -> Result<String> {
    let mut cloned = String::new();
    cloned
        .try_reserve_exact(value.len())
        .map_err(|error| anyhow!("cannot allocate {description}: {error}"))?;
    cloned.push_str(value);
    Ok(cloned)
}

fn append_bytes(output: &mut Vec<u8>, value: &[u8]) -> Result<()> {
    output
        .try_reserve(value.len())
        .map_err(|error| anyhow!("cannot allocate decoded bytes: {error}"))?;
    output.extend_from_slice(value);
    Ok(())
}

fn parse_byte_token(text: &str, id: u32) -> Result<u8> {
    let digits = text
        .strip_prefix("<0x")
        .and_then(|rest| rest.strip_suffix('>'))
        .filter(|digits| digits.len() == 2)
        .with_context(|| format!("byte token ID {id} is not written as <0xXX>: {text:?}"))?;
    u8::from_str_radix(digits, 16)
        .with_context(|| format!("byte token ID {id} has invalid hexadecimal text {text:?}"))
}

fn byte_to_unicode() -> &'static [char; 256] {
    static MAP: OnceLock<[char; 256]> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = ['\0'; 256];
        for byte in 0x21u8..=0x7e {
            map[usize::from(byte)] = char::from(byte);
        }
        for byte in 0xa1u8..=0xac {
            map[usize::from(byte)] = char::from(byte);
        }
        for byte in 0xaeu8..=0xff {
            map[usize::from(byte)] = char::from(byte);
        }
        let mut extra = 0u32;
        for byte in 0u8..=u8::MAX {
            if map[usize::from(byte)] == '\0' {
                map[usize::from(byte)] =
                    char::from_u32(0x100 + extra).expect("GPT-2 byte map is valid Unicode");
                extra += 1;
            }
        }
        map
    })
}

fn unicode_to_byte() -> &'static [Option<u8>; 0x200] {
    // Each byte maps to itself or to U+0100 plus a byte-sized offset.
    static MAP: OnceLock<[Option<u8>; 0x200]> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = [None; 0x200];
        for (byte, &character) in (0u8..=u8::MAX).zip(byte_to_unicode()) {
            map[character as usize] = Some(byte);
        }
        map
    })
}

fn is_letter(character: char) -> bool {
    character.general_category_group() == GeneralCategoryGroup::Letter
}

fn is_number(character: char) -> bool {
    character.general_category_group() == GeneralCategoryGroup::Number
}

/// Qwen, DBRX and Pixtral follow llama.cpp b11223 (4da633776). Qwen35
/// includes marks in words and excludes them from punctuation. Its optional
/// prefix still excludes only CR, LF, L and N. Contractions are ASCII case
/// insensitive. The common rules keep Qwen's single-digit segmentation and
/// DBRX/Pixtral's groups of up to three digits. GPT-4o changes the letter
/// alternatives, attaches contractions, and accepts slash after a newline.
fn bpe_words(text: &str, profile: PreTokenizer) -> Vec<&str> {
    let include_marks = profile == PreTokenizer::Qwen35;
    let gpt4o = profile == PreTokenizer::Gpt4o;
    let number_limit = match profile {
        PreTokenizer::Qwen2 | PreTokenizer::Qwen35 => 1,
        PreTokenizer::Dbrx | PreTokenizer::Pixtral | PreTokenizer::Gpt4o => 3,
    };
    let is_word = |character: char| {
        is_letter(character)
            || (include_marks && character.general_category_group() == GeneralCategoryGroup::Mark)
    };
    let characters: Vec<(usize, char)> = text.char_indices().collect();
    let mut ranges = Vec::new();
    let mut start = 0usize;
    let mut position = 0usize;

    let end_byte = |index: usize| characters.get(index).map_or(text.len(), |&(byte, _)| byte);
    let character = |index: usize| characters.get(index).map(|&(_, value)| value);
    let push = |end: usize, start: &mut usize, ranges: &mut Vec<(usize, usize)>| {
        let end = end_byte(end);
        if *start < end {
            ranges.push((*start, end));
        }
        *start = end;
    };

    while position < characters.len() {
        let current = characters[position].1;

        if gpt4o {
            if let Some(len) = gpt4o::word_len(&characters[position..]) {
                position += len;
                push(position, &mut start, &mut ranges);
                continue;
            }
        } else if current == '\'' {
            if let Some(next) = character(position + 1).map(|value| value.to_ascii_lowercase()) {
                if matches!(next, 's' | 't' | 'm' | 'd') {
                    position += 2;
                    push(position, &mut start, &mut ranges);
                    continue;
                }
                if let Some(after) = character(position + 2).map(|value| value.to_ascii_lowercase())
                {
                    if matches!((next, after), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                        position += 3;
                        push(position, &mut start, &mut ranges);
                        continue;
                    }
                }
            }
        }

        if !gpt4o
            && current != '\r'
            && current != '\n'
            && !is_number(current)
            && (is_word(current) || character(position + 1).is_some_and(is_word))
        {
            position += 1;
            while character(position).is_some_and(is_word) {
                position += 1;
            }
            push(position, &mut start, &mut ranges);
            continue;
        }

        if is_number(current) {
            let first = position;
            position += 1;
            while position - first < number_limit && character(position).is_some_and(is_number) {
                position += 1;
            }
            push(position, &mut start, &mut ranges);
            continue;
        }

        let first_non_space = if current == ' ' {
            character(position + 1)
        } else {
            Some(current)
        };
        if first_non_space
            .is_some_and(|value| !value.is_whitespace() && !is_word(value) && !is_number(value))
        {
            if current == ' ' {
                position += 1;
            }
            while character(position)
                .is_some_and(|value| !value.is_whitespace() && !is_word(value) && !is_number(value))
            {
                position += 1;
            }
            while matches!(character(position), Some('\r' | '\n'))
                || (gpt4o && character(position) == Some('/'))
            {
                position += 1;
            }
            push(position, &mut start, &mut ranges);
            continue;
        }

        let mut whitespace_count = 0usize;
        let mut last_newline_end = None;
        while let Some(value) =
            character(position + whitespace_count).filter(|value| value.is_whitespace())
        {
            whitespace_count += 1;
            if matches!(value, '\r' | '\n') {
                last_newline_end = position.checked_add(whitespace_count);
            }
        }
        if let Some(end) = last_newline_end {
            position = end;
            push(position, &mut start, &mut ranges);
            continue;
        }
        if whitespace_count > 1 && position + whitespace_count < characters.len() {
            position += whitespace_count - 1;
            push(position, &mut start, &mut ranges);
            continue;
        }
        if whitespace_count > 0 {
            position += whitespace_count;
            push(position, &mut start, &mut ranges);
            continue;
        }

        position += 1;
        push(position, &mut start, &mut ranges);
    }
    ranges
        .into_iter()
        .map(|(begin, end)| &text[begin..end])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen2_words(text: &str) -> Vec<&str> {
        bpe_words(text, PreTokenizer::Qwen2)
    }

    fn qwen35_words(text: &str) -> Vec<&str> {
        bpe_words(text, PreTokenizer::Qwen35)
    }

    struct TokenizerFixture {
        path: std::path::PathBuf,
    }

    impl Drop for TokenizerFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    impl TokenizerFixture {
        fn build() -> Result<Self> {
            Self::with_profile("qwen2", &[])
        }

        fn with_profile(pre: &str, extra_merges: &[(String, String)]) -> Result<Self> {
            Self::with_identity(pre, extra_merges, None)
        }

        fn with_identity(
            pre: &str,
            extra_merges: &[(String, String)],
            identity: Option<(&str, &str)>,
        ) -> Result<Self> {
            let mut tokens = byte_to_unicode()
                .iter()
                .map(char::to_string)
                .collect::<Vec<_>>();
            tokens.push("ab".to_owned());
            let mut merges = vec!["a b".to_owned()];
            for (left, right) in extra_merges {
                tokens.push(format!("{left}{right}"));
                merges.push(format!("{left} {right}"));
            }
            Self::with_vocabulary(pre, identity, tokens, merges, None)
        }

        fn with_vocabulary(
            pre: &str,
            identity: Option<(&str, &str)>,
            mut tokens: Vec<String>,
            merges: Vec<String>,
            unknown: Option<u32>,
        ) -> Result<Self> {
            static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            tokens.push("<eos>".to_owned());
            let mut token_types = vec![u32::try_from(TOKEN_NORMAL)?; tokens.len()];
            if let Some(id) = unknown {
                token_types[id as usize] = u32::try_from(TOKEN_CONTROL)?;
            }
            *token_types
                .last_mut()
                .context("fixture vocabulary is empty")? = u32::try_from(TOKEN_CONTROL)?;
            let eos = u32::try_from(tokens.len() - 1)?;

            let mut bytes = Vec::new();
            bytes.extend_from_slice(b"GGUF");
            bytes.extend_from_slice(&3u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
            let fields = if identity.is_some() { 12_u64 } else { 10 };
            bytes.extend_from_slice(&(fields + u64::from(unknown.is_some())).to_le_bytes());
            if let Some(id) = unknown {
                push_u32_metadata(&mut bytes, "tokenizer.ggml.unknown_token_id", id);
            }
            if let Some((arch, name)) = identity {
                push_string_metadata(&mut bytes, "general.architecture", arch);
                push_string_metadata(&mut bytes, "general.name", name);
            }
            push_string_metadata(&mut bytes, "tokenizer.ggml.model", "gpt2");
            push_string_metadata(&mut bytes, "tokenizer.ggml.pre", pre);
            push_string_array_metadata(&mut bytes, "tokenizer.ggml.tokens", &tokens);
            push_u32_array_metadata(&mut bytes, "tokenizer.ggml.token_type", &token_types);
            push_string_array_metadata(&mut bytes, "tokenizer.ggml.merges", &merges);
            push_u32_metadata(&mut bytes, "tokenizer.ggml.eos_token_id", eos);
            push_u32_metadata(&mut bytes, "tokenizer.ggml.padding_token_id", eos);
            push_bool_metadata(&mut bytes, "tokenizer.ggml.add_bos_token", false);
            push_bool_metadata(&mut bytes, "tokenizer.ggml.add_eos_token", true);
            push_string_metadata(
                &mut bytes,
                "tokenizer.chat_template",
                "fixture {{ messages }}",
            );

            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "beholdd-tokenizer-{}-{id}.gguf",
                std::process::id()
            ));
            std::fs::write(&path, bytes)?;
            Ok(Self { path })
        }
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn push_key(bytes: &mut Vec<u8>, key: &str, value_type: u32) {
        push_string(bytes, key);
        bytes.extend_from_slice(&value_type.to_le_bytes());
    }

    fn push_string_metadata(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_key(bytes, key, 8);
        push_string(bytes, value);
    }

    fn push_u32_metadata(bytes: &mut Vec<u8>, key: &str, value: u32) {
        push_key(bytes, key, 4);
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_bool_metadata(bytes: &mut Vec<u8>, key: &str, value: bool) {
        push_key(bytes, key, 7);
        bytes.push(u8::from(value));
    }

    fn push_string_array_metadata(bytes: &mut Vec<u8>, key: &str, values: &[String]) {
        push_key(bytes, key, 9);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            push_string(bytes, value);
        }
    }

    fn push_u32_array_metadata(bytes: &mut Vec<u8>, key: &str, values: &[u32]) {
        push_key(bytes, key, 9);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }

    #[test]
    fn gpt2_byte_map_round_trips_every_byte() {
        let reverse = unicode_to_byte();
        for byte in 0u8..=u8::MAX {
            let character = byte_to_unicode()[usize::from(byte)];
            assert_eq!(reverse[character as usize], Some(byte));
        }
        assert_eq!(reverse.iter().flatten().count(), 256);
        assert_eq!(reverse[' ' as usize], None);
    }

    #[test]
    fn dbrx_and_pixtral_numeric_groups_are_three_unicode_scalars() {
        assert_eq!(
            bpe_words("1234567890 ١٢٣٤𝟜", PreTokenizer::Dbrx),
            ["123", "456", "789", "0", " ", "١٢٣", "٤𝟜"]
        );
        assert_eq!(
            bpe_words("I'm e\u{301}x!\r\n", PreTokenizer::Dbrx),
            ["I", "'m", " e", "\u{301}x", "!\r\n"]
        );
        assert_eq!(qwen2_words("1234"), ["1", "2", "3", "4"]);
    }

    #[test]
    fn pixtral_can_choose_a_whole_pretoken_before_applying_merge_ranks() -> Result<()> {
        let file = TokenizerFixture::with_identity("pixtral", &[], Some(("nemotron_h", "test")))?;
        let mut tokenizer = Qwen2Tokenizer::from_gguf(&Gguf::open(&file.path)?)?;
        tokenizer.merges.clear();
        assert_eq!(tokenizer.whole_tokens.len(), tokenizer.vocab_len());
        assert_eq!(tokenizer.encode("ab", false)?, [256, 257]);
        tokenizer.pretokenizer = PreTokenizer::Dbrx;
        assert_eq!(tokenizer.encode("ab", false)?, [97, 98, 257]);
        Ok(())
    }

    #[test]
    fn compact_bpe_uses_rank_then_leftmost_pair_and_respects_pretoken_boundaries() -> Result<()> {
        let extra = [
            ("a".into(), "a".into()),
            ("aa".into(), "a".into()),
            ("ab".into(), "ab".into()),
            ("1".into(), "2".into()),
        ];
        let file = TokenizerFixture::with_profile("qwen2", &extra)?;
        let mut tokenizer = Qwen2Tokenizer::from_gguf(&Gguf::open(&file.path)?)?;
        let eos = tokenizer.eos_token_id();
        assert_eq!(tokenizer.whole_tokens.capacity(), 0);
        assert_eq!(tokenizer.encode("aaa", false)?, [258, eos]);
        assert_eq!(tokenizer.encode("aaaa", false)?, [257, 257, eos]);
        assert_eq!(tokenizer.encode("aab", false)?, [97, 256, eos]);
        assert_eq!(tokenizer.encode("abab", false)?, [259, eos]);
        assert_eq!(tokenizer.encode("12", false)?, [49, 50, eos]);
        assert_eq!(tokenizer.encode("ab<eos>ab", true)?, [256, eos, 256, eos]);
        tokenizer.byte_ids[usize::from(b'b')] = None;
        assert!(tokenizer
            .encode("ab", false)
            .unwrap_err()
            .to_string()
            .contains("0x62"));
        assert_eq!(tokenizer.encode("aaa", false)?, [258, eos]);
        Ok(())
    }

    #[test]
    fn phi_replacement_alias_keeps_its_byte_spelling_through_intermediate_merges() -> Result<()> {
        let alphabet = byte_to_unicode();
        let [a, b, c] = [alphabet[0xef], alphabet[0xbf], alphabet[0xbd]];
        let spelling = format!("{a}{b}{c}");
        let mut tokens: Vec<_> = alphabet.iter().map(char::to_string).collect();
        tokens.push(format!("{a}{b}"));
        tokens.push(format!("{spelling}!"));
        tokens.push("�!".into());
        tokens.extend((tokens.len()..5809).map(|i| format!("unused-{i}")));
        tokens.push("�".into());
        for operand in [spelling.as_str(), "�"] {
            let file = TokenizerFixture::with_vocabulary(
                "dbrx",
                Some(("phi3", "Phi 4 Reasoning Plus")),
                tokens.clone(),
                vec![
                    format!("{a} {b}"),
                    format!("{a}{b} {c}"),
                    format!("{operand} !"),
                ],
                Some(5809),
            )?;
            let tokenizer = Qwen2Tokenizer::from_gguf(&Gguf::open(&file.path)?)?;
            let eos = tokenizer.eos_token_id();
            assert_eq!(tokenizer.encode("�!", false)?, [257, eos]);
            assert_eq!(tokenizer.encode("�!", true)?, [5809, 33, eos]);
            assert_eq!(tokenizer.decode(&[257], false)?, "�!");
        }
        Ok(())
    }

    #[test]
    fn mini_profile_keeps_strict_gguf_merges_and_special_handling() -> Result<()> {
        let mini = Some(("phi3", "Phi 4 Mini Instruct"));
        let merges = [
            ("'".to_string(), "s".to_string()),
            ("ab".to_string(), "'s".to_string()),
            ("ab".to_string(), "C".to_string()),
            ("1".to_string(), "2".to_string()),
            ("12".to_string(), "3".to_string()),
            ("123".to_string(), "4".to_string()),
        ];
        let file = TokenizerFixture::with_identity("gpt-4o", &merges, mini)?;
        let t = Qwen2Tokenizer::from_gguf(&Gguf::open(&file.path)?)?;
        assert_eq!(t.pretokenizer(), "gpt-4o");
        // This synthetic vocabulary appends <eos> automatically.
        let eos = t.eos_token_id();
        assert_eq!(t.encode("ab's", false)?, [258, eos]);
        assert_eq!(t.encode("abC", false)?, [256, 67, eos]);
        assert_eq!(t.encode("1234", false)?, [261, 52, eos]);
        assert_eq!(t.encode("ab<eos>ab", true)?, [256, eos, 256, eos]);
        let text = "ab's <eos> e\u{301} 甲🙂\n";
        let ids = t.encode(text, false)?;
        assert_eq!(t.decode(&ids, false)?, text);
        assert_eq!(t.decode(&[eos], true)?, "<eos>");
        let bad = [("missing".to_owned(), "s".to_owned())];
        let file = TokenizerFixture::with_identity("gpt-4o", &bad, mini)?;
        let err = Qwen2Tokenizer::from_gguf(&Gguf::open(&file.path)?).unwrap_err();
        assert!(err.to_string().contains("unknown left token"));
        for identity in [
            None,
            Some(("phi3", "Phi 4")),
            Some(("qwen2", "Phi 4 Mini Instruct")),
        ] {
            let file = TokenizerFixture::with_identity("gpt-4o", &[], identity)?;
            let err = Qwen2Tokenizer::from_gguf(&Gguf::open(&file.path)?).unwrap_err();
            assert!(err.to_string().contains("unsupported tokenizer.ggml.pre"));
        }
        Ok(())
    }

    #[test]
    fn qwen2_pretokenizer_matches_reference_boundaries() {
        assert_eq!(
            qwen2_words("I'm can't won't we're I'd you've shouldn't've"),
            [
                "I", "'m", " can", "'t", " won", "'t", " we", "'re", " I", "'d", " you", "'ve",
                " shouldn", "'t", "'ve"
            ]
        );
        assert_eq!(
            qwen2_words(" leading and  multiple spaces\tline\n"),
            [
                " leading",
                " and",
                " ",
                " multiple",
                " spaces",
                "\tline",
                "\n"
            ]
        );
        assert_eq!(qwen2_words("012345"), ["0", "1", "2", "3", "4", "5"]);
        assert_eq!(
            qwen2_words("line1\r\nline2\n\n"),
            ["line", "1", "\r\n", "line", "2", "\n\n"]
        );
    }

    /// Goldens were generated by an independent regex engine from the pinned llama.cpp
    /// expressions, not by this scanner. Includes Mn/Mc/Me marks and decomposed input.
    #[test]
    fn both_pretokenizers_match_independent_unicode_boundary_goldens() -> Result<()> {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("tokenizer_fixtures/qwen35_oracle.json"))?;
        for case in fixture["cases"].as_array().context("oracle cases")? {
            let text = case["text"].as_str().context("oracle text")?;
            for (key, actual) in [
                ("qwen2Words", qwen2_words(text)),
                ("qwen35Words", qwen35_words(text)),
            ] {
                let expected: Vec<&str> = case[key]
                    .as_array()
                    .context("oracle words")?
                    .iter()
                    .map(|v| v.as_str().expect("oracle string"))
                    .collect();
                assert_eq!(actual, expected, "{key}: {text:?}");
                assert_eq!(
                    actual.concat(),
                    text,
                    "segmentation must preserve all input bytes"
                );
            }
        }
        assert_eq!(qwen2_words("a\u{301}b"), ["a", "\u{301}b"]);
        assert_eq!(qwen35_words("a\u{301}b"), ["a\u{301}b"]);
        Ok(())
    }

    #[test]
    fn qwen35_bpe_can_merge_across_marks_without_changing_qwen2_or_normalizing() -> Result<()> {
        let first = byte_to_unicode()[0xcc].to_string();
        let second = byte_to_unicode()[0x81].to_string();
        let merges = [
            ("e".to_owned(), first.clone()),
            (format!("e{first}"), second),
        ];
        for pre in ["qwen2", "qwen35"] {
            let file = TokenizerFixture::with_profile(pre, &merges)?;
            let tokenizer = Qwen2Tokenizer::from_gguf(&Gguf::open(&file.path)?)?;
            assert_eq!(tokenizer.pretokenizer(), pre);
            let expected = if pre == "qwen35" {
                vec![258, 259]
            } else {
                vec![101, 204, 129, 259]
            };
            assert_eq!(tokenizer.encode("e\u{301}", false)?, expected);
            assert_eq!(tokenizer.decode(&expected, false)?, "e\u{301}");
            assert_eq!(tokenizer.encode("é", false)?, [195, 169, 259]);
            assert_eq!(tokenizer.encode("<eos>", true)?, [259, 259]);
            assert_ne!(tokenizer.encode("<eos>", false)?, [259, 259]);
        }
        let file = TokenizerFixture::with_profile("qwen35-unknown", &[])?;
        assert!(Qwen2Tokenizer::from_gguf(&Gguf::open(&file.path)?)
            .unwrap_err()
            .to_string()
            .contains("unsupported tokenizer.ggml.pre"));
        Ok(())
    }

    /// Uses only tokenizer metadata from the GGUF. Expected IDs come from the independent
    /// regex/BPE oracle script, which never reads weights or creates an inference context.
    #[test]
    #[ignore = "requires BEHOLDD_QWEN35_MODEL; reads only tokenizer metadata"]
    fn real_qwen35_matches_independent_gguf_token_id_goldens() -> Result<()> {
        let path = std::path::PathBuf::from(
            std::env::var_os("BEHOLDD_QWEN35_MODEL").context("set BEHOLDD_QWEN35_MODEL")?,
        );
        let tokenizer = Qwen2Tokenizer::from_gguf(&Gguf::open(path)?)?;
        assert_eq!(tokenizer.pretokenizer(), "qwen35");
        assert_eq!(tokenizer.vocab_len(), 248_320);
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("tokenizer_fixtures/qwen35_oracle.json"))?;
        for case in fixture["cases"].as_array().context("oracle cases")? {
            let text = case["text"].as_str().context("oracle text")?;
            for (key, parse_special) in [("specialIds", true), ("literalIds", false)] {
                let expected: Vec<u32> = case[key]
                    .as_array()
                    .context("oracle IDs")?
                    .iter()
                    .map(|id| {
                        u32::try_from(id.as_u64().expect("oracle integer")).expect("oracle u32")
                    })
                    .collect();
                assert_eq!(
                    tokenizer.encode(text, parse_special)?,
                    expected,
                    "{key}: {text:?}"
                );
                assert_eq!(tokenizer.decode(&expected, true)?, text);
            }
        }
        assert_ne!(
            tokenizer.encode("é", false)?,
            tokenizer.encode("e\u{301}", false)?
        );
        Ok(())
    }

    #[test]
    fn byte_pieces_are_joined_before_utf8_validation() {
        let tokenizer = Qwen2Tokenizer {
            pretokenizer: PreTokenizer::Qwen2,
            tokens: vec![
                Token {
                    text: [0xf0u8, 0x90, 0x8d]
                        .into_iter()
                        .map(|byte| byte_to_unicode()[usize::from(byte)])
                        .collect::<String>(),
                    kind: TokenKind::Normal,
                },
                Token {
                    text: byte_to_unicode()[usize::from(0x88u8)].to_string(),
                    kind: TokenKind::Normal,
                },
            ],
            whole_tokens: HashMap::new(),
            byte_ids: Box::new([None; 256]),
            merges: HashMap::new(),
            specials: Vec::new(),
            bos_token_id: None,
            eos_token_id: 0,
            padding_token_id: None,
            add_bos_token: false,
            add_eos_token: false,
            chat_template: None,
        };
        assert_eq!(tokenizer.decode(&[0, 1], false).unwrap(), "𐍈");
        assert!(tokenizer.decode(&[0], false).is_err());
    }

    fn decode_fixture() -> Qwen2Tokenizer {
        Qwen2Tokenizer {
            pretokenizer: PreTokenizer::Qwen2,
            tokens: vec![
                Token {
                    text: "<unk>".into(),
                    kind: TokenKind::Unknown,
                },
                Token {
                    text: "<control>".into(),
                    kind: TokenKind::Control,
                },
                Token {
                    text: "<user>".into(),
                    kind: TokenKind::UserDefined,
                },
                Token {
                    text: "[UNUSED]".into(),
                    kind: TokenKind::Unused,
                },
                Token {
                    text: "<0xF0>".into(),
                    kind: TokenKind::Byte,
                },
                Token {
                    text: "ab".into(),
                    kind: TokenKind::Normal,
                },
            ],
            whole_tokens: HashMap::new(),
            byte_ids: Box::new([None; 256]),
            merges: HashMap::new(),
            specials: Vec::new(),
            bos_token_id: None,
            eos_token_id: 0,
            padding_token_id: None,
            add_bos_token: false,
            add_eos_token: false,
            chat_template: None,
        }
    }

    #[test]
    fn token_kinds_follow_gguf_decode_semantics() {
        let tokenizer = decode_fixture();
        assert_eq!(
            tokenizer.decode_bytes(&[0, 1, 2, 3, 4], false).unwrap(),
            b"<user>\xf0"
        );
        assert_eq!(
            tokenizer.decode_bytes(&[0, 1, 2, 3, 4], true).unwrap(),
            b"<unk><control><user>\xf0"
        );
        assert!(parse_byte_token("not-a-byte", 9).is_err());
    }

    #[test]
    fn appending_tokens_preserves_existing_bytes_and_special_policy() -> Result<()> {
        let tokenizer = decode_fixture();
        let mut output = b"prefix:\xff".to_vec();
        for id in 0..=5 {
            tokenizer.append_token_bytes(id, false, &mut output)?;
        }
        assert_eq!(output, b"prefix:\xff<user>\xf0ab");
        for id in 0..=5 {
            tokenizer.append_token_bytes(id, true, &mut output)?;
        }
        assert_eq!(output, b"prefix:\xff<user>\xf0ab<unk><control><user>\xf0ab");
        Ok(())
    }

    #[test]
    fn invalid_token_appends_leave_no_partial_bytes() {
        let mut tokenizer = decode_fixture();
        let mut output = b"prefix:\xf0".to_vec();
        tokenizer.tokens[4].text = "<0xGG>".into();
        for id in [u32::MAX, 4] {
            assert!(tokenizer.append_token_bytes(id, true, &mut output).is_err());
            assert_eq!(output, b"prefix:\xf0");
        }
        // A gap inside the table and a scalar beyond it, both after valid bytes.
        for malformed in ["ab ", "ab𐍈"] {
            tokenizer.tokens[5].text = malformed.into();
            assert!(tokenizer.append_token_bytes(5, false, &mut output).is_err());
            assert_eq!(output, b"prefix:\xf0");
        }
    }

    #[test]
    fn loads_and_executes_bpe_from_a_metadata_only_gguf() -> Result<()> {
        let fixture = TokenizerFixture::build()?;
        let gguf = Gguf::open(&fixture.path)?;
        let tokenizer = Qwen2Tokenizer::from_gguf(&gguf)?;

        assert_eq!(tokenizer.vocab_len(), 258);
        assert_eq!(tokenizer.bos_token_id(), None);
        assert!(!tokenizer.adds_bos_token());
        assert_eq!(tokenizer.eos_token_id(), 257);
        assert_eq!(tokenizer.padding_token_id(), Some(257));
        assert!(tokenizer.adds_eos_token());
        assert_eq!(tokenizer.chat_template(), Some("fixture {{ messages }}"));

        assert_eq!(tokenizer.encode("ab", false)?, [256, 257]);
        assert_eq!(tokenizer.decode(&[256, 257], false)?, "ab");
        assert_eq!(tokenizer.decode(&[256, 257], true)?, "ab<eos>");
        assert_eq!(tokenizer.encode("<eos>", true)?, [257, 257]);
        assert_ne!(tokenizer.encode("<eos>", false)?, [257, 257]);
        Ok(())
    }

    /// Real-checkpoint probe against frozen oracle values; no llama.cpp runtime is used.
    /// Kept out of the ordinary suite because the checkpoint may be on a remote mount.
    #[test]
    #[ignore = "requires BEHOLDD_QWEN3_CODER_MODEL pointing to Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf"]
    fn real_qwen3_coder_matches_recorded_llama_cpp_oracle() -> Result<()> {
        let model_path = std::path::PathBuf::from(
            std::env::var_os("BEHOLDD_QWEN3_CODER_MODEL").context(
                "set BEHOLDD_QWEN3_CODER_MODEL to the Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf checkpoint",
            )?,
        );
        if !model_path.is_file() {
            bail!(
                "BEHOLDD_QWEN3_CODER_MODEL is not a checkpoint file: {}",
                model_path.display()
            );
        }
        let gguf = Gguf::open(&model_path)?;
        let tokenizer = Qwen2Tokenizer::from_gguf(&gguf)?;

        assert_eq!(tokenizer.vocab_len(), 151_936);
        assert_eq!(tokenizer.bos_token_id(), None);
        assert!(!tokenizer.adds_bos_token());
        assert_eq!(tokenizer.eos_token_id(), 151_645);
        assert_eq!(tokenizer.padding_token_id(), Some(151_643));
        assert_eq!(tokenizer.encode("", true)?, Vec::<u32>::new());
        assert_eq!(
            tokenizer.encode("Hello, world!", true)?,
            [9707, 11, 1879, 0]
        );
        assert_eq!(
            tokenizer.encode(" leading and  multiple spaces\tline\n", true)?,
            [6388, 323, 220, 5248, 12621, 27109, 198]
        );
        assert_eq!(
            tokenizer.encode("I'm can't won't we're I'd you've shouldn't've", true)?,
            [40, 2776, 646, 944, 2765, 944, 582, 2299, 358, 4172, 498, 3003, 13133, 944, 3003]
        );
        assert_eq!(
            tokenizer.encode("café naïve — 中文🙂", true)?,
            [924, 58858, 94880, 586, 1959, 72858, 16744, 145080]
        );
        assert_eq!(tokenizer.encode("𐍈", true)?, [126190, 230]);
        assert_eq!(tokenizer.decode(&[126190, 230], false)?, "𐍈");

        let chat = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(
            tokenizer.encode(chat, true)?,
            [151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]
        );
        assert_eq!(
            tokenizer.encode(chat, false)?,
            [
                27, 91, 318, 4906, 91, 29, 872, 198, 9707, 27, 91, 318, 6213, 91, 397, 27, 91, 318,
                4906, 91, 29, 77091, 198
            ]
        );
        Ok(())
    }
}
