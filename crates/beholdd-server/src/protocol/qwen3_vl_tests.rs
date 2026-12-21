use super::*;
use serde_json::json;

fn turns(value: Value) -> Vec<ChatMessage> {
    let mut messages: Vec<ChatMessage> = serde_json::from_value(value).unwrap();
    normalize_message_content(&mut messages, "text-only").unwrap();
    messages
}

fn definition() -> ToolDefinition {
    serde_json::from_str(r#"{"type":"function","function":{"name":"status","description":"温度"}}"#)
        .unwrap()
}

#[test]
fn literal_history_preserves_every_assistant_and_never_injects_reasoning() {
    let messages = turns(json!([
        {"role":"system","content":[{"type":"text","text":"Be "},{"type":"text","text":"clear."}]},
        {"role":"user","content":"First"},
        {"role":"assistant","content":"<think>literal</think>\n\nAnswer"},
        {"role":"user","content":"Continue /no_think"},
        {"role":"assistant","content":"\nlast"}
    ]));
    let prompt = render_qwen3(&messages, &[], QwenHistory::Literal).unwrap();
    assert_eq!(
        prompt,
        concat!(
            "<|im_start|>system\nBe clear.<|im_end|>\n",
            "<|im_start|>user\nFirst<|im_end|>\n",
            "<|im_start|>assistant\n<think>literal</think>\n\nAnswer<|im_end|>\n",
            "<|im_start|>user\nContinue /no_think<|im_end|>\n",
            "<|im_start|>assistant\n\nlast<|im_end|>\n",
            "<|im_start|>assistant\n"
        )
    );
    assert_ne!(
        prompt,
        render_qwen3(&messages, &[], QwenHistory::Thinking).unwrap()
    );
}

#[test]
fn literal_history_keeps_ordered_json_calls_and_groups_results() {
    let messages = turns(json!([
        {"role":"system","content":"S"},
        {"role":"user","content":"Q"},
        {"role":"assistant","content":"<think>example</think>\nA","tool_calls":[
            {"id":"a","type":"function","function":{"name":"status","arguments":"{ \"x\":1 }"}},
            {"id":"b","type":"function","function":{"name":"status","arguments":"{}"}}
        ]},
        {"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"R1"}]},
        {"role":"tool","tool_call_id":"b","content":"R2"}
    ]));
    let prompt = render_qwen3(&messages, &[definition()], QwenHistory::Literal).unwrap();
    assert!(prompt.starts_with("<|im_start|>system\nS\n\n# Tools\n"));
    assert!(prompt.contains(concat!(
        "<tools>\n",
        r#"{"type": "function", "function": {"name": "status", "description": "温度"}}"#,
        "\n</tools>\n"
    )));
    assert!(prompt.ends_with(concat!(
        "<|im_start|>user\nQ<|im_end|>\n",
        "<|im_start|>assistant\n<think>example</think>\nA\n",
        "<tool_call>\n{\"name\": \"status\", \"arguments\": { \"x\":1 }}\n</tool_call>\n",
        "<tool_call>\n{\"name\": \"status\", \"arguments\": {}}\n</tool_call><|im_end|>\n",
        "<|im_start|>user\n<tool_response>\nR1\n</tool_response>",
        "\n<tool_response>\nR2\n</tool_response><|im_end|>\n",
        "<|im_start|>assistant\n"
    )));
    assert!(render_qwen3(&messages[..4], &[], QwenHistory::Literal).is_err());
}

#[test]
fn literal_tool_separator_uses_original_content_truthiness() {
    for (content, separator) in [
        (json!(""), ""),
        (json!([]), ""),
        (json!([{"type":"text","text":""}]), "\n"),
    ] {
        let messages = turns(json!([
            {"role":"assistant","content":content,"tool_calls":[
                {"id":"a","type":"function","function":{"name":"status","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"a","content":"ok"}
        ]));
        let prompt = render_qwen3(&messages, &[], QwenHistory::Literal).unwrap();
        assert!(prompt.starts_with(&format!("<|im_start|>assistant\n{separator}<tool_call>\n")));
    }
}

#[test]
fn literal_chat_refuses_media_placeholders_and_unsupported_metadata() {
    for kind in ["image", "image_url", "video", "video_url"] {
        let mut messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role":"user","content":[{"type":kind}]}
        ]))
        .unwrap();
        assert_eq!(
            normalize_message_content(&mut messages, "text-only")
                .unwrap_err()
                .code,
            "unsupported_content_type"
        );
    }
    for marker in [
        "vision_start",
        "vision_end",
        "vision_pad",
        "image_pad",
        "video_pad",
    ] {
        let messages = turns(json!([{"role":"user","content":[
            {"type":"text","text":"<|"}, {"type":"text","text":format!("{marker}|>")}
        ]}]));
        assert_eq!(
            render_qwen3(&messages, &[], QwenHistory::Literal)
                .unwrap_err()
                .code,
            "unsupported_content_type"
        );
    }
    for messages in [
        json!([{"role":"developer","content":"ignored"}]),
        json!([{"role":"assistant","reasoning_content":"ignored","content":"A"}]),
    ] {
        assert!(render_qwen3(&turns(messages), &[], QwenHistory::Literal).is_err());
    }
    let unknown = ChatTemplate::Checkpoint(Some("x".repeat(5292)));
    assert_eq!(
        output_dialect_for_template(&unknown).unwrap_err().code,
        "unsupported_chat_template"
    );
}

#[test]
#[ignore = "requires BEHOLDD_QWEN3_VL_MODEL pointing to the original local GGUF"]
fn real_qwen3_vl_template_selects_literal_history_and_json_only() -> anyhow::Result<()> {
    let model = beholdd_format::Gguf::open(std::env::var("BEHOLDD_QWEN3_VL_MODEL")?)?;
    let text = model.metadata()["tokenizer.chat_template"]
        .as_str()
        .unwrap();
    let template = ChatTemplate::Checkpoint(Some(text.to_owned()));
    let messages = turns(json!([
        {"role":"user","content":"Q"},
        {"role":"assistant","content":"<think>text</think>\nA"},
        {"role":"user","content":"next"}
    ]));
    let tools = [definition()];
    let (prompt, dialect) = prepare_chat(&messages, &tools, &template, None, None).unwrap();
    assert!(matches!(dialect, OutputDialect::Qwen3Json));
    assert!(prompt.contains("<|im_start|>assistant\n<think>text</think>\nA<|im_end|>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));
    let response = translate_output_for_dialect(
        r#"<tool_call>{"name":"status","arguments":{}}</tool_call>"#,
        &tools,
        dialect,
    )
    .unwrap();
    assert_eq!(response.tool_calls[0].name, "status");
    assert!(translate_output_for_dialect(
        "<tool_call>\n<function=status>\n</function>\n</tool_call>",
        &tools,
        dialect,
    )
    .is_err());
    for value in [Some(true), Some(false)] {
        assert!(prepare_chat(&messages, &tools, &template, value, None).is_err());
        assert!(prepare_chat(&messages, &tools, &template, None, value).is_err());
    }
    let changed = ChatTemplate::Checkpoint(Some(text.replacen(' ', "\t", 1)));
    assert_eq!(
        prepare_chat(&messages, &tools, &changed, None, None)
            .unwrap_err()
            .code,
        "unsupported_chat_template"
    );
    Ok(())
}

#[test]
#[ignore = "requires BEHOLDD_QWEN36_MODEL metadata"]
fn real_qwen36_text_chat_uses_checkpoint_turns_and_rejects_unsupported_options(
) -> anyhow::Result<()> {
    let file = beholdd_format::Gguf::open_single(std::env::var("BEHOLDD_QWEN36_MODEL")?)?;
    let text = file.metadata()["tokenizer.chat_template"].as_str().unwrap();
    let template = ChatTemplate::Checkpoint(Some(text.to_owned()));
    let messages = turns(json!([
        {"role": "system", "content": "  Be brief. "},
        {"role": "user", "content": " Hello! "},
    ]));
    let (actual, dialect) = prepare_chat(&messages, &[], &template, None, None).unwrap();
    assert_eq!(
        actual,
        concat!(
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n",
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    );
    assert!(matches!(
        dialect,
        OutputDialect::OpenMythos { thinking: false }
    ));
    let (enabled, _) = prepare_chat(&messages, &[], &template, Some(true), None).unwrap();
    assert!(enabled.ends_with("<|im_start|>assistant\n<think>\n"));
    assert!(prepare_chat(&messages, &[definition()], &template, None, None).is_err());
    assert!(prepare_chat(&messages, &[], &template, None, Some(true)).is_err());
    let responses =
        turns(json!([{"role": "user", "content":" <tool_response>result</tool_response> "}]));
    assert!(prepare_chat(&responses, &[], &template, None, None).is_err());
    let changed = ChatTemplate::Checkpoint(Some(format!("{text} ")));
    assert!(prepare_chat(&messages, &[], &changed, None, None).is_err());
    Ok(())
}
