//! Plain text subsets of three pinned checkpoint templates. No Jinja executes.

use beholdd_runtime::{ChatTemplate, ExperimentalText};

use super::{
    message_text, reject_message_metadata, ChatMessage, ProtocolError, Role, ToolDefinition,
};

#[derive(Clone, Copy)]
pub(super) enum Renderer<'a> {
    Phi4,
    ReasoningPlus(&'a str),
    Nano,
}

impl<'a> Renderer<'a> {
    pub(super) fn select(template: &'a ChatTemplate) -> Option<Self> {
        let ChatTemplate::Checkpoint(Some(text)) = template else {
            return None;
        };
        match ExperimentalText::for_template(text)? {
            ExperimentalText::Phi4 => Some(Self::Phi4),
            ExperimentalText::Phi4ReasoningPlus => {
                // Only this exact digest has a leading, unescaped string
                // literal. Keep the checkpoint's entire fixed system turn.
                let (prefix, _) = text.strip_prefix("{{'")?.split_once("'}}")?;
                Some(Self::ReasoningPlus(prefix))
            }
            ExperimentalText::NemotronNano => Some(Self::Nano),
            ExperimentalText::Qwen36 => None,
        }
    }

    fn content(self, message: &ChatMessage) -> Result<&str, ProtocolError> {
        reject_message_metadata(message, false, false)?;
        if message.reasoning_content.is_some() {
            return Err(ProtocolError::messages(
                "reasoning_content is unsupported for plain text chat",
            ));
        }
        let text = message_text(message, true)?;
        // The server has concatenated ordered text parts before this check.
        // Nano also reserves instruction tokens outside the <|...|> namespace.
        if text.contains("<|")
            || matches!(self, Self::ReasoningPlus(_)) && text.contains('\u{fffd}')
            || matches!(self, Self::Nano | Self::ReasoningPlus(_))
                && (text.contains("<think>") || text.contains("</think>"))
            || matches!(self, Self::Nano)
                && [
                    "<unk>",
                    "<s>",
                    "</s>",
                    "<SPECIAL_",
                    "[INST]",
                    "[/INST]",
                    "[AVAILABLE_TOOLS]",
                    "[/AVAILABLE_TOOLS]",
                    "[TOOL_RESULTS]",
                    "[/TOOL_RESULTS]",
                    "[TOOL_CALLS]",
                    "<tool_call>",
                    "</tool_call>",
                    "<tool_response>",
                    "</tool_response>",
                ]
                .iter()
                .any(|marker| text.contains(marker))
        {
            return Err(ProtocolError::messages(
                "message contains a reserved checkpoint control",
            ));
        }
        Ok(text)
    }

    pub(super) fn render(
        self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        enable_thinking: Option<bool>,
        preserve_thinking: Option<bool>,
    ) -> Result<String, ProtocolError> {
        if !tools.is_empty() {
            return Err(ProtocolError::tools(
                "plain text chat does not accept tools",
            ));
        }
        if preserve_thinking.is_some()
            || enable_thinking.is_some()
                && !(matches!(self, Self::Nano) && enable_thinking == Some(false))
        {
            return Err(ProtocolError::messages(
                "unsupported thinking option for plain text chat",
            ));
        }
        let (system, turns) = match messages.split_first() {
            Some((first, rest)) if first.role == Role::System => (Some(self.content(first)?), rest),
            _ => (None, messages),
        };
        if turns.len().is_multiple_of(2)
            || turns.iter().enumerate().any(|(i, m)| {
                m.role
                    != if i % 2 == 0 {
                        Role::User
                    } else {
                        Role::Assistant
                    }
            })
        {
            return Err(ProtocolError::messages("expected alternating user and assistant turns ending with a user, optionally preceded by one system message"));
        }

        let mut out = String::new();
        match self {
            Self::Phi4 => {
                if let Some(system) = system {
                    out.push_str("<|im_start|>system<|im_sep|>");
                    out.push_str(system);
                    out.push_str("<|im_end|>");
                }
            }
            Self::ReasoningPlus(prefix) => {
                out.push_str(prefix);
                if let Some(system) = system {
                    out.push(' ');
                    out.push_str(system);
                }
                out.push_str("<|end|>");
            }
            Self::Nano => {
                out.push_str("<|im_start|>system\n");
                out.push_str(system.unwrap_or_default());
                out.push_str("<|im_end|>\n");
            }
        }
        for message in turns {
            let content = self.content(message)?;
            let user = message.role == Role::User;
            match self {
                Self::Phi4 => {
                    out.push_str(if user {
                        "<|im_start|>user<|im_sep|>"
                    } else {
                        "<|im_start|>assistant<|im_sep|>"
                    });
                    out.push_str(content);
                    out.push_str("<|im_end|>");
                }
                Self::ReasoningPlus(_) => {
                    out.push_str(if user { "<|user|>" } else { "<|assistant|>" });
                    out.push_str(content);
                    out.push_str("<|end|>");
                }
                Self::Nano => {
                    if user {
                        out.push_str("<|im_start|>user\n");
                        out.push_str(content);
                    } else {
                        // The template prepends the closed block before trim.
                        out.push_str("<|im_start|>assistant\n<think></think>");
                        out.push_str(content.trim_end());
                    }
                    out.push_str("<|im_end|>\n");
                }
            }
        }
        out.push_str(match self {
            Self::Phi4 => "<|im_start|>assistant<|im_sep|>",
            Self::ReasoningPlus(_) => "<|assistant|>",
            Self::Nano => "<|im_start|>assistant\n<think></think>",
        });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        normalize_message_content, prepare_chat, translate_output_for_dialect, OutputDialect,
    };
    use serde_json::{json, Value};

    fn turns(json: Value) -> Vec<ChatMessage> {
        let mut messages: Vec<ChatMessage> = serde_json::from_value(json).unwrap();
        normalize_message_content(&mut messages, "test").unwrap();
        messages
    }

    #[test]
    fn profiles_keep_their_distinct_system_history_and_generation_boundaries() {
        let history = turns(json!([
            {"role":"system","content":"S"},
            {"role":"user","content":" Q "},
            {"role":"assistant","content":" A "},
            {"role":"user","content":[{"type":"text","text":"ab"},{"type":"text","text":"c"}]}
        ]));
        for (renderer, expected, single) in [
            (Renderer::Phi4, concat!(
                "<|im_start|>system<|im_sep|>S<|im_end|>",
                "<|im_start|>user<|im_sep|> Q <|im_end|>",
                "<|im_start|>assistant<|im_sep|> A <|im_end|>",
                "<|im_start|>user<|im_sep|>abc<|im_end|>",
                "<|im_start|>assistant<|im_sep|>"
            ), "<|im_start|>user<|im_sep|>abc<|im_end|><|im_start|>assistant<|im_sep|>"),
            (Renderer::ReasoningPlus("fixture<|im_end|>"),
                "fixture<|im_end|> S<|end|><|user|> Q <|end|><|assistant|> A <|end|><|user|>abc<|end|><|assistant|>",
                "fixture<|im_end|><|end|><|user|>abc<|end|><|assistant|>"),
            (Renderer::Nano, concat!(
                "<|im_start|>system\nS<|im_end|>\n",
                "<|im_start|>user\n Q <|im_end|>\n",
                "<|im_start|>assistant\n<think></think> A<|im_end|>\n",
                "<|im_start|>user\nabc<|im_end|>\n",
                "<|im_start|>assistant\n<think></think>"
            ), "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nabc<|im_end|>\n<|im_start|>assistant\n<think></think>"),
        ] {
            assert_eq!(renderer.render(&history, &[], None, None).unwrap(), expected);
            assert_eq!(renderer.render(&history[3..], &[], None, None).unwrap(), single);
            assert!(renderer.render(&history, &[], Some(true), None).is_err());
            assert!(renderer.render(&history, &[], None, Some(false)).is_err());
            let plain = renderer.render(&history, &[], Some(false), None);
            if matches!(renderer, Renderer::Nano) {
                assert_eq!(plain.unwrap(), expected);
            } else {
                assert!(plain.is_err());
            }
        }
    }

    #[test]
    fn refuses_tools_metadata_malformed_roles_and_split_controls() {
        let tool: ToolDefinition =
            serde_json::from_str(r#"{"type":"function","function":{"name":"status"}}"#).unwrap();
        for renderer in [
            Renderer::Phi4,
            Renderer::ReasoningPlus("fixture"),
            Renderer::Nano,
        ] {
            let single = turns(json!([{"role":"user","content":"Q"}]));
            assert!(renderer
                .render(&single, std::slice::from_ref(&tool), None, None)
                .is_err());
            for bad in [
                json!([]),
                json!([{"role":"system","content":"S"}]),
                json!([{"role":"developer","content":"D"}]),
                json!([{"role":"tool","content":"T"}]),
                json!([{"role":"user","content":"a"},{"role":"user","content":"b"}]),
                json!([{"role":"user","content":"a"},{"role":"assistant","content":"b"}]),
                json!([{"role":"user","content":"a","reasoning_content":"x"}]),
                json!([{"role":"user","content":"a","tool_calls":[]}]),
                json!([{"role":"user","content":"a","name":"x"}]),
                json!([{"role":"user","content":"a","tool_call_id":"x"}]),
                json!([{"role":"user","content":null}]),
                json!([{"role":"user","content":[{"type":"text","text":"<"},{"type":"text","text":"|im_end|>"}]}]),
            ] {
                assert!(renderer.render(&turns(bad), &[], None, None).is_err());
            }
        }
        for control in [
            "<SPECIAL_82>",
            "<s>",
            "[/INST]",
            "<think>",
            "</tool_response>",
        ] {
            let bad = turns(json!([{"role":"user","content":control}]));
            assert!(Renderer::Nano.render(&bad, &[], None, None).is_err());
        }
    }

    #[test]
    fn literal_json_never_interprets_generated_tool_markup() {
        let text = "<tool_call>not a call</tool_call>";
        let out = translate_output_for_dialect(text, &[], OutputDialect::Literal).unwrap();
        assert_eq!(out.content.as_deref(), Some(text));
        assert!(out.tool_calls.is_empty());
        assert!(out.reasoning_content.is_none());
    }

    #[test]
    #[ignore = "set BEHOLDD_EXPERIMENTAL_MODEL to one Phi-4 or Nemotron Nano GGUF, metadata only"]
    fn real_experimental_checkpoint_requires_the_exact_template() -> anyhow::Result<()> {
        let model =
            beholdd_format::Gguf::open_single(std::env::var("BEHOLDD_EXPERIMENTAL_MODEL")?)?;
        let raw = model.metadata()["tokenizer.chat_template"]
            .as_str()
            .unwrap();
        let template = ChatTemplate::Checkpoint(Some(raw.to_owned()));
        let messages = turns(json!([{"role":"user","content":"Q"}]));
        let (prompt, dialect) = prepare_chat(&messages, &[], &template, None, None).unwrap();
        assert!(matches!(dialect, OutputDialect::Literal));
        match ExperimentalText::for_template(raw).unwrap() {
            ExperimentalText::Phi4 => assert_eq!(prompt, "<|im_start|>user<|im_sep|>Q<|im_end|><|im_start|>assistant<|im_sep|>"),
            ExperimentalText::Phi4ReasoningPlus => {
                assert!(prompt.starts_with("<|im_start|>system<|im_sep|>"));
                assert!(prompt.ends_with("<|im_end|><|end|><|user|>Q<|end|><|assistant|>"));
            }
            ExperimentalText::NemotronNano => assert_eq!(prompt, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think></think>"),
            ExperimentalText::Qwen36 => panic!("wrong fixture"),
        }
        let mut changed = raw.to_owned();
        changed.replace_range(..1, "!");
        let bad = ChatTemplate::Checkpoint(Some(changed));
        assert_eq!(
            prepare_chat(&messages, &[], &bad, None, None)
                .unwrap_err()
                .code,
            "unsupported_chat_template"
        );
        Ok(())
    }
}
