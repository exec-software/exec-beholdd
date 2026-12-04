use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde_json::{Map, Value};

pub(crate) const DEFAULT_MAX_TOKENS: usize = 512;
pub(crate) const MAX_TOKENS: usize = 8_192;

const DEFAULT_TOOL_SYSTEM: &str =
    "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";
const TOOL_INSTRUCTIONS: &str = "\n\nYou have access to the following functions:\n\n<tools>";
const TOOL_FORMAT: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChatRequest {
    pub(crate) model: String,
    pub(crate) messages: Vec<ChatMessage>,
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) temperature: Option<f64>,
    #[serde(default)]
    pub(crate) tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub(crate) stream: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChatMessage {
    pub(crate) role: Role,
    #[serde(default)]
    pub(crate) content: Option<Value>,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) tool_call_id: Option<String>,
    #[serde(default)]
    pub(crate) tool_calls: Option<Vec<AssistantToolCall>>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AssistantToolCall {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) _kind: FunctionKind,
    pub(crate) function: AssistantFunctionCall,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum FunctionKind {
    Function,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AssistantFunctionCall {
    pub(crate) name: String,
    pub(crate) arguments: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ToolDefinition {
    #[serde(rename = "type")]
    pub(crate) _kind: FunctionKind,
    pub(crate) function: FunctionDefinition,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FunctionDefinition {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) description: Option<String>,
    #[serde(default)]
    pub(crate) parameters: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolCall {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TranslatedOutput {
    pub(crate) content: Option<String>,
    pub(crate) tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProtocolError {
    pub(crate) message: String,
    pub(crate) param: Option<&'static str>,
    pub(crate) code: &'static str,
}

impl ProtocolError {
    fn messages(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            param: Some("messages"),
            code: "invalid_request",
        }
    }

    fn unsupported_message_content(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            param: Some("messages"),
            code: "unsupported_content_type",
        }
    }

    fn tools(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            param: Some("tools"),
            code: "invalid_request",
        }
    }

    fn generated(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            param: None,
            code: "tool_call_parse_error",
        }
    }
}

/// Normalize OpenAI text content parts before the text-only prompt renderer runs.
///
/// Image parts are recognized so current completion-only models return a specific
/// capability error rather than the old generic "content must be a string" failure.
pub(crate) fn normalize_message_content(
    messages: &mut [ChatMessage],
    model: &str,
) -> Result<(), ProtocolError> {
    for (message_index, message) in messages.iter_mut().enumerate() {
        let Some(Value::Array(parts)) = message.content.as_ref() else {
            continue;
        };
        let mut text = String::new();
        for (part_index, part) in parts.iter().enumerate() {
            let path = format!("messages[{message_index}].content[{part_index}]");
            let object = part
                .as_object()
                .ok_or_else(|| ProtocolError::messages(format!("{path} must be an object")))?;
            let kind = object
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| ProtocolError::messages(format!("{path}.type must be a string")))?;
            match kind {
                "text" => {
                    if object.len() != 2 || !object.contains_key("text") {
                        return Err(ProtocolError::messages(format!(
                            "{path} text parts must contain exactly type and text"
                        )));
                    }
                    let part_text =
                        object.get("text").and_then(Value::as_str).ok_or_else(|| {
                            ProtocolError::messages(format!("{path}.text must be a string"))
                        })?;
                    text.push_str(part_text);
                }
                "image_url" => {
                    return Err(ProtocolError::unsupported_message_content(format!(
                        "{path}: model {model:?} does not support image input"
                    )));
                }
                other => {
                    return Err(ProtocolError::unsupported_message_content(format!(
                        "{path}: content part type {other:?} is unsupported"
                    )));
                }
            }
        }
        message.content = Some(Value::String(text));
    }
    Ok(())
}

pub(crate) fn render_byte_prompt(
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
) -> Result<String, ProtocolError> {
    let _ = render_prompt(messages, tools)?;
    let conversation = if messages[0].role == Role::System {
        &messages[1..]
    } else {
        messages
    };
    if let [message] = conversation {
        if message.role == Role::User && tools.is_empty() {
            return Ok(message_text(message, true)?.to_owned());
        }
    }

    let mut prompt = String::new();
    if !tools.is_empty() {
        prompt.push_str("Available tools:");
        for tool in tools {
            prompt.push(' ');
            prompt.push_str(&tool.function.name);
        }
        prompt.push('\n');
    }
    for message in messages {
        prompt.push_str(match message.role {
            Role::System => "System: ",
            Role::User => "User: ",
            Role::Assistant => "Assistant: ",
            Role::Tool => "Tool result: ",
        });
        if let Some(content) = optional_message_text(message)? {
            prompt.push_str(content);
        }
        for call in message.tool_calls.as_deref().unwrap_or_default() {
            prompt.push(' ');
            prompt.push_str(&call.function.name);
            prompt.push(' ');
            prompt.push_str(&call.function.arguments);
        }
        prompt.push('\n');
    }
    prompt.push_str("Assistant:");
    Ok(prompt)
}

pub(crate) fn render_prompt(
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
) -> Result<String, ProtocolError> {
    if messages.is_empty() {
        return Err(ProtocolError::messages("messages must not be empty"));
    }
    validate_tools(tools)?;

    let mut prompt = String::new();
    let mut at = 0;
    if tools.is_empty() {
        if messages[0].role == Role::System {
            let content = message_text(&messages[0], true)?;
            reject_message_metadata(&messages[0], false, false)?;
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(content);
            prompt.push_str("<|im_end|>\n");
            at = 1;
        }
    } else {
        let system = if messages[0].role == Role::System {
            reject_message_metadata(&messages[0], false, false)?;
            at = 1;
            message_text(&messages[0], true)?
        } else {
            DEFAULT_TOOL_SYSTEM
        };
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(system);
        prompt.push_str(TOOL_INSTRUCTIONS);
        for tool in tools {
            render_tool_definition(&mut prompt, tool)?;
        }
        prompt.push_str("\n</tools>");
        prompt.push_str(TOOL_FORMAT);
        prompt.push_str("<|im_end|>\n");
    }

    let mut pending_calls: BTreeMap<String, String> = BTreeMap::new();
    let mut in_tool_results = false;
    for (index, message) in messages.iter().enumerate().skip(at) {
        if message.role == Role::System {
            return Err(ProtocolError::messages(format!(
                "messages[{index}]: system is only valid as the first message"
            )));
        }

        if message.role != Role::Tool && !pending_calls.is_empty() {
            return Err(ProtocolError::messages(format!(
                "messages[{index}]: missing tool results for {}",
                pending_calls.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        }

        match message.role {
            Role::System => unreachable!(),
            Role::User => {
                reject_message_metadata(message, false, false)?;
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(message_text(message, true)?);
                prompt.push_str("<|im_end|>\n");
                in_tool_results = false;
            }
            Role::Assistant => {
                reject_message_metadata(message, true, false)?;
                prompt.push_str("<|im_start|>assistant");
                let calls = message.tool_calls.as_deref().unwrap_or_default();
                if calls.is_empty() {
                    prompt.push('\n');
                    prompt.push_str(message_text(message, true)?);
                } else {
                    if let Some(content) = optional_message_text(message)? {
                        let content = content.trim();
                        if !content.is_empty() {
                            prompt.push('\n');
                            prompt.push_str(content);
                        }
                    }
                    let mut ids = BTreeSet::new();
                    for call in calls {
                        if call.id.trim().is_empty() || !ids.insert(call.id.clone()) {
                            return Err(ProtocolError::messages(format!(
                                "messages[{index}]: tool call ids must be non-empty and unique"
                            )));
                        }
                        validate_name(&call.function.name).map_err(ProtocolError::messages)?;
                        let arguments: Value = serde_json::from_str(&call.function.arguments)
                            .map_err(|error| {
                                ProtocolError::messages(format!(
                                    "messages[{index}]: tool arguments are not JSON: {error}"
                                ))
                            })?;
                        let arguments = arguments.as_object().ok_or_else(|| {
                            ProtocolError::messages(format!(
                                "messages[{index}]: tool arguments must be a JSON object"
                            ))
                        })?;
                        prompt.push_str("\n<tool_call>\n<function=");
                        prompt.push_str(&call.function.name);
                        prompt.push('>');
                        for (name, value) in arguments {
                            validate_name(name).map_err(ProtocolError::messages)?;
                            prompt.push_str("\n<parameter=");
                            prompt.push_str(name);
                            prompt.push_str(">\n");
                            match value {
                                Value::String(value) => prompt.push_str(value),
                                other => prompt.push_str(&compact_json(other)?),
                            }
                            prompt.push_str("\n</parameter>");
                        }
                        prompt.push_str("\n</function>\n</tool_call>");
                        pending_calls.insert(call.id.clone(), call.function.name.clone());
                    }
                }
                prompt.push_str("<|im_end|>\n");
                in_tool_results = false;
            }
            Role::Tool => {
                reject_message_metadata(message, false, true)?;
                let call_id = message.tool_call_id.as_deref().ok_or_else(|| {
                    ProtocolError::messages(format!(
                        "messages[{index}]: tool requires tool_call_id"
                    ))
                })?;
                let expected_name = pending_calls.remove(call_id).ok_or_else(|| {
                    ProtocolError::messages(format!(
                        "messages[{index}]: tool_call_id {call_id:?} has no pending call"
                    ))
                })?;
                if let Some(name) = message.name.as_deref() {
                    if name != expected_name {
                        return Err(ProtocolError::messages(format!(
                            "messages[{index}]: tool name {name:?} does not match {expected_name:?}"
                        )));
                    }
                }
                if !in_tool_results {
                    prompt.push_str("<|im_start|>user\n");
                }
                prompt.push_str("<tool_response>\n");
                prompt.push_str(message_text(message, true)?);
                prompt.push_str("\n</tool_response>\n");
                in_tool_results = true;

                let next_is_tool = messages
                    .get(index + 1)
                    .is_some_and(|next| next.role == Role::Tool);
                if !next_is_tool {
                    if !pending_calls.is_empty() {
                        return Err(ProtocolError::messages(format!(
                            "messages[{index}]: missing tool results for {}",
                            pending_calls.keys().cloned().collect::<Vec<_>>().join(", ")
                        )));
                    }
                    prompt.push_str("<|im_end|>\n");
                    in_tool_results = false;
                }
            }
        }
    }

    if !pending_calls.is_empty() {
        return Err(ProtocolError::messages(format!(
            "missing tool results for {}",
            pending_calls.keys().cloned().collect::<Vec<_>>().join(", ")
        )));
    }
    if in_tool_results {
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    Ok(prompt)
}

fn reject_message_metadata(
    message: &ChatMessage,
    allow_calls: bool,
    allow_tool_metadata: bool,
) -> Result<(), ProtocolError> {
    if !allow_calls && message.tool_calls.is_some() {
        return Err(ProtocolError::messages(
            "tool_calls is only valid on assistant messages",
        ));
    }
    if !allow_tool_metadata && (message.tool_call_id.is_some() || message.name.is_some()) {
        return Err(ProtocolError::messages(
            "name and tool_call_id are only valid on tool messages",
        ));
    }
    Ok(())
}

fn message_text(message: &ChatMessage, required: bool) -> Result<&str, ProtocolError> {
    match message.content.as_ref() {
        Some(Value::String(content)) => Ok(content),
        None | Some(Value::Null) if !required => Ok(""),
        None | Some(Value::Null) => Err(ProtocolError::messages(format!(
            "{:?} message content must be a string",
            message.role
        ))),
        Some(_) => Err(ProtocolError::messages(
            "only string or null message content is supported",
        )),
    }
}

fn optional_message_text(message: &ChatMessage) -> Result<Option<&str>, ProtocolError> {
    match message.content.as_ref() {
        Some(Value::String(content)) => Ok(Some(content)),
        None | Some(Value::Null) => Ok(None),
        Some(_) => Err(ProtocolError::messages(
            "only string or null message content is supported",
        )),
    }
}

fn validate_tools(tools: &[ToolDefinition]) -> Result<(), ProtocolError> {
    let mut names = BTreeSet::new();
    for tool in tools {
        validate_name(&tool.function.name).map_err(ProtocolError::tools)?;
        if !names.insert(tool.function.name.clone()) {
            return Err(ProtocolError::tools(format!(
                "duplicate function name {:?}",
                tool.function.name
            )));
        }
        if let Some(parameters) = tool.function.parameters.as_ref() {
            validate_schema(parameters, "parameters", true)?;
        }
    }
    Ok(())
}

fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(format!(
            "function and parameter names must match [A-Za-z0-9_.-]{{1,128}}: {name:?}"
        ));
    }
    Ok(())
}

fn validate_schema(schema: &Value, path: &str, top_level: bool) -> Result<(), ProtocolError> {
    let object = schema
        .as_object()
        .ok_or_else(|| ProtocolError::tools(format!("{path} must be a JSON Schema object")))?;
    const SUPPORTED: &[&str] = &[
        "type",
        "description",
        "enum",
        "properties",
        "items",
        "additionalProperties",
        "required",
    ];
    for key in object.keys() {
        if !SUPPORTED.contains(&key.as_str()) {
            return Err(ProtocolError::tools(format!(
                "{path}: unsupported JSON Schema keyword {key:?}"
            )));
        }
    }
    if top_level && object.get("type").and_then(Value::as_str) != Some("object") {
        return Err(ProtocolError::tools(format!(
            "{path}.type must be \"object\""
        )));
    }
    if let Some(kind) = object.get("type") {
        let valid = match kind {
            Value::String(kind) => schema_type_is_supported(kind),
            Value::Array(kinds) => {
                !kinds.is_empty()
                    && kinds
                        .iter()
                        .all(|kind| kind.as_str().is_some_and(schema_type_is_supported))
            }
            _ => false,
        };
        if !valid {
            return Err(ProtocolError::tools(format!(
                "{path}.type is not a supported JSON Schema type"
            )));
        }
    }
    if object
        .get("description")
        .is_some_and(|value| !value.is_string())
    {
        return Err(ProtocolError::tools(format!(
            "{path}.description must be a string"
        )));
    }
    if let Some(values) = object.get("enum") {
        let values = values.as_array().ok_or_else(|| {
            ProtocolError::tools(format!("{path}.enum must be an array of strings"))
        })?;
        if values.iter().any(|value| !value.is_string()) {
            return Err(ProtocolError::tools(format!(
                "{path}.enum must be an array of strings"
            )));
        }
    }
    if let Some(properties) = object.get("properties") {
        let properties = properties
            .as_object()
            .ok_or_else(|| ProtocolError::tools(format!("{path}.properties must be an object")))?;
        for (name, property) in properties {
            validate_name(name).map_err(ProtocolError::tools)?;
            validate_schema(property, &format!("{path}.properties.{name}"), false)?;
        }
    }
    if let Some(items) = object.get("items") {
        validate_schema(items, &format!("{path}.items"), false)?;
    }
    if let Some(additional) = object.get("additionalProperties") {
        match additional {
            Value::Bool(_) => {}
            Value::Object(_) => {
                validate_schema(additional, &format!("{path}.additionalProperties"), false)?;
            }
            _ => {
                return Err(ProtocolError::tools(format!(
                    "{path}.additionalProperties must be a boolean or schema"
                )))
            }
        }
    }
    if let Some(required) = object.get("required") {
        let required = required.as_array().ok_or_else(|| {
            ProtocolError::tools(format!("{path}.required must be an array of strings"))
        })?;
        if required.iter().any(|value| !value.is_string()) {
            return Err(ProtocolError::tools(format!(
                "{path}.required must be an array of strings"
            )));
        }
        let mut names = BTreeSet::new();
        for required in required.iter().filter_map(Value::as_str) {
            if !names.insert(required) {
                return Err(ProtocolError::tools(format!(
                    "{path}.required contains duplicate name {required:?}"
                )));
            }
            if let Some(properties) = object.get("properties").and_then(Value::as_object) {
                if !properties.contains_key(required) {
                    return Err(ProtocolError::tools(format!(
                        "{path}.required names undeclared property {required:?}"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn schema_type_is_supported(kind: &str) -> bool {
    matches!(
        kind,
        "string" | "integer" | "number" | "boolean" | "object" | "array" | "null"
    )
}

fn render_tool_definition(prompt: &mut String, tool: &ToolDefinition) -> Result<(), ProtocolError> {
    prompt.push_str("\n<function>\n<name>");
    prompt.push_str(&tool.function.name);
    prompt.push_str("</name>\n<description>");
    prompt.push_str(
        tool.function
            .description
            .as_deref()
            .unwrap_or_default()
            .trim(),
    );
    prompt.push_str("</description>");
    prompt.push_str("\n<parameters>");
    let parameters = tool.function.parameters.as_ref().and_then(Value::as_object);
    if let Some(properties) = parameters
        .and_then(|parameters| parameters.get("properties"))
        .and_then(Value::as_object)
    {
        for (name, schema) in properties {
            prompt.push_str("\n<parameter>\n<name>");
            prompt.push_str(name);
            prompt.push_str("</name>");
            let schema = schema
                .as_object()
                .expect("schema validated before rendering");
            for key in ["type", "description", "enum"] {
                if let Some(value) = schema.get(key) {
                    render_schema_tag(prompt, key, value)?;
                }
            }
            for (key, value) in schema {
                if matches!(key.as_str(), "type" | "description" | "enum" | "required") {
                    continue;
                }
                render_schema_tag(prompt, &normalize_tag(key), value)?;
            }
            if let Some(required) = schema.get("required") {
                render_required_tag(prompt, required)?;
            }
            prompt.push_str("\n</parameter>");
        }
    }
    if let Some(required) = parameters.and_then(|parameters| parameters.get("required")) {
        render_required_tag(prompt, required)?;
    }
    prompt.push_str("\n</parameters>\n</function>");
    Ok(())
}

fn render_schema_tag(prompt: &mut String, tag: &str, value: &Value) -> Result<(), ProtocolError> {
    if tag == "enum" {
        return render_backtick_list(prompt, "enum", value);
    }
    prompt.push_str("\n<");
    prompt.push_str(tag);
    prompt.push('>');
    match value {
        Value::String(value) => prompt.push_str(value),
        other => prompt.push_str(&compact_json(other)?),
    }
    prompt.push_str("</");
    prompt.push_str(tag);
    prompt.push('>');
    Ok(())
}

fn render_required_tag(prompt: &mut String, required: &Value) -> Result<(), ProtocolError> {
    render_backtick_list(prompt, "required", required)
}

fn render_backtick_list(
    prompt: &mut String,
    tag: &str,
    values: &Value,
) -> Result<(), ProtocolError> {
    let values = values.as_array().expect("list validated before rendering");
    prompt.push_str("\n<");
    prompt.push_str(tag);
    prompt.push_str(">[");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            prompt.push_str(", ");
        }
        prompt.push('`');
        prompt.push_str(value.as_str().expect("list entries validated"));
        prompt.push('`');
    }
    prompt.push_str("]</");
    prompt.push_str(tag);
    prompt.push('>');
    Ok(())
}

fn normalize_tag(key: &str) -> String {
    key.chars()
        .filter_map(|character| match character {
            '$' => None,
            '-' | ' ' => Some('_'),
            other => Some(other),
        })
        .collect()
}

fn compact_json(value: &Value) -> Result<String, ProtocolError> {
    serde_json::to_string(value)
        .map_err(|error| ProtocolError::tools(format!("cannot encode JSON Schema: {error}")))
}

pub(crate) fn translate_output(
    output: &str,
    tools: &[ToolDefinition],
) -> Result<TranslatedOutput, ProtocolError> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let Some(first) = output.find(OPEN) else {
        if looks_like_tool_markup(output) {
            return Err(ProtocolError::generated(
                "model emitted malformed native tool-call markup",
            ));
        }
        return Ok(TranslatedOutput {
            content: Some(output.to_owned()),
            tool_calls: Vec::new(),
        });
    };

    let prefix = output[..first].trim();
    let mut calls = Vec::new();
    let mut rest = &output[first..];
    while !rest.trim_start().is_empty() {
        rest = rest.trim_start();
        if !rest.starts_with(OPEN) {
            return Err(ProtocolError::generated(
                "model emitted text after a native tool call",
            ));
        }
        let body_start = OPEN.len();
        let close_at = rest[body_start..]
            .find(CLOSE)
            .ok_or_else(|| ProtocolError::generated("model emitted an unterminated <tool_call>"))?
            + body_start;
        let body = &rest[body_start..close_at];
        let (name, arguments) = parse_native_function(body, tools)?;
        calls.push(ToolCall {
            id: format!("call_{}", calls.len() + 1),
            name,
            arguments: serde_json::to_string(&Value::Object(arguments)).map_err(|error| {
                ProtocolError::generated(format!("cannot encode tool arguments: {error}"))
            })?,
        });
        rest = &rest[close_at + CLOSE.len()..];
    }
    if calls.is_empty() {
        return Err(ProtocolError::generated(
            "model emitted an empty native tool-call response",
        ));
    }
    Ok(TranslatedOutput {
        content: (!prefix.is_empty()).then(|| prefix.to_owned()),
        tool_calls: calls,
    })
}

fn looks_like_tool_markup(output: &str) -> bool {
    [
        "<tool_call",
        "</tool_call",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
    ]
    .iter()
    .any(|marker| output.contains(marker))
}

fn parse_native_function(
    body: &str,
    tools: &[ToolDefinition],
) -> Result<(String, Map<String, Value>), ProtocolError> {
    const FUNCTION: &str = "<function=";
    const FUNCTION_CLOSE: &str = "</function>";
    const PARAMETER: &str = "<parameter=";
    const PARAMETER_CLOSE: &str = "</parameter>";

    let body = body.trim();
    if !body.starts_with(FUNCTION) {
        return Err(ProtocolError::generated(
            "<tool_call> must contain one <function=name> block",
        ));
    }
    let name_end = body[FUNCTION.len()..]
        .find('>')
        .map(|offset| offset + FUNCTION.len())
        .ok_or_else(|| ProtocolError::generated("unterminated <function=name> tag"))?;
    let name = body[FUNCTION.len()..name_end].trim();
    validate_name(name).map_err(ProtocolError::generated)?;
    let after_name = &body[name_end + 1..];
    let close_at = after_name.rfind(FUNCTION_CLOSE).ok_or_else(|| {
        ProtocolError::generated(format!("function {name:?} is missing </function>"))
    })?;
    if !after_name[close_at + FUNCTION_CLOSE.len()..]
        .trim()
        .is_empty()
    {
        return Err(ProtocolError::generated(
            "unexpected markup after </function>",
        ));
    }
    let mut parameters = &after_name[..close_at];
    let tool = tools
        .iter()
        .find(|tool| tool.function.name == name)
        .ok_or_else(|| {
            ProtocolError::generated(format!("model requested unknown function {name:?}"))
        })?;
    let schema = tool.function.parameters.as_ref().and_then(Value::as_object);
    let properties = schema
        .and_then(|schema| schema.get("properties"))
        .and_then(Value::as_object);
    let mut arguments = Map::new();

    while !parameters.trim().is_empty() {
        parameters = parameters.trim_start();
        if !parameters.starts_with(PARAMETER) {
            return Err(ProtocolError::generated(format!(
                "function {name:?} contains malformed parameter markup"
            )));
        }
        let parameter_end = parameters[PARAMETER.len()..]
            .find('>')
            .map(|offset| offset + PARAMETER.len())
            .ok_or_else(|| ProtocolError::generated("unterminated <parameter=name> tag"))?;
        let parameter_name = parameters[PARAMETER.len()..parameter_end].trim();
        validate_name(parameter_name).map_err(ProtocolError::generated)?;
        let after_parameter = &parameters[parameter_end + 1..];
        let value_end = after_parameter.find(PARAMETER_CLOSE).ok_or_else(|| {
            ProtocolError::generated(format!(
                "parameter {parameter_name:?} is missing </parameter>"
            ))
        })?;
        let raw_value = strip_native_value_framing(&after_parameter[..value_end]);
        if arguments.contains_key(parameter_name) {
            return Err(ProtocolError::generated(format!(
                "function {name:?} repeats parameter {parameter_name:?}"
            )));
        }
        let declared_schema = properties.and_then(|properties| properties.get(parameter_name));
        let parameter_schema = if declared_schema.is_some() {
            declared_schema
        } else {
            match schema.and_then(|schema| schema.get("additionalProperties")) {
                Some(Value::Bool(false)) => {
                    return Err(ProtocolError::generated(format!(
                        "function {name:?} has unknown parameter {parameter_name:?}"
                    )))
                }
                Some(Value::Object(_)) => {
                    schema.and_then(|schema| schema.get("additionalProperties"))
                }
                _ => None,
            }
        };
        let value = coerce_value(raw_value, parameter_schema)?;
        arguments.insert(parameter_name.to_owned(), value);
        parameters = &after_parameter[value_end + PARAMETER_CLOSE.len()..];
    }

    if let Some(required) = schema
        .and_then(|schema| schema.get("required"))
        .and_then(Value::as_array)
    {
        for required in required {
            let required = required.as_str().expect("required entries validated");
            if !arguments.contains_key(required) {
                return Err(ProtocolError::generated(format!(
                    "function {name:?} is missing required parameter {required:?}"
                )));
            }
        }
    }
    Ok((name.to_owned(), arguments))
}

fn coerce_value(raw: &str, schema: Option<&Value>) -> Result<Value, ProtocolError> {
    let allowed_types = schema
        .and_then(Value::as_object)
        .and_then(|schema| schema.get("type"));
    let mut candidates = match allowed_types {
        Some(Value::String(kind)) => vec![kind.as_str()],
        Some(Value::Array(kinds)) => kinds.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if candidates.is_empty() {
        candidates.extend([
            "object", "array", "integer", "number", "boolean", "null", "string",
        ]);
    }

    let mut last_error = None;
    for kind in candidates {
        let parsed = match kind {
            // The Qwen native grammar carries string values as text between the
            // parameter tags, not as JSON string literals. Quotes and edge whitespace
            // can be meaningful file content, so preserve them verbatim.
            "string" => Ok(Value::String(raw.to_owned())),
            "integer" => serde_json::from_str::<Value>(raw)
                .ok()
                .filter(|value| value.as_i64().is_some() || value.as_u64().is_some())
                .ok_or_else(|| "expected an integer".to_owned()),
            "number" => serde_json::from_str::<Value>(raw)
                .ok()
                .filter(Value::is_number)
                .ok_or_else(|| "expected a number".to_owned()),
            "boolean" => serde_json::from_str::<Value>(raw)
                .ok()
                .filter(Value::is_boolean)
                .ok_or_else(|| "expected true or false".to_owned()),
            "object" => serde_json::from_str::<Value>(raw)
                .ok()
                .filter(Value::is_object)
                .ok_or_else(|| "expected a JSON object".to_owned()),
            "array" => serde_json::from_str::<Value>(raw)
                .ok()
                .filter(Value::is_array)
                .ok_or_else(|| "expected a JSON array".to_owned()),
            "null" => (raw == "null")
                .then_some(Value::Null)
                .ok_or_else(|| "expected null".to_owned()),
            _ => continue,
        };
        match parsed {
            Ok(value) => match validate_value(&value, schema, "argument") {
                Ok(()) => return Ok(value),
                Err(error) => last_error = Some(error.message),
            },
            Err(error) => last_error = Some(error),
        }
    }
    Err(ProtocolError::generated(last_error.unwrap_or_else(|| {
        "parameter value does not match its JSON Schema type".to_owned()
    })))
}

fn strip_native_value_framing(raw: &str) -> &str {
    let raw = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    raw.strip_suffix("\r\n")
        .or_else(|| raw.strip_suffix('\n'))
        .unwrap_or(raw)
}

fn validate_value(value: &Value, schema: Option<&Value>, path: &str) -> Result<(), ProtocolError> {
    let Some(schema) = schema.and_then(Value::as_object) else {
        return Ok(());
    };
    if let Some(kind) = schema.get("type") {
        let matches = match kind {
            Value::String(kind) => value_matches_type(value, kind),
            Value::Array(kinds) => kinds
                .iter()
                .filter_map(Value::as_str)
                .any(|kind| value_matches_type(value, kind)),
            _ => false,
        };
        if !matches {
            return Err(ProtocolError::generated(format!(
                "{path} does not match its declared JSON Schema type"
            )));
        }
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        if !values.contains(value) {
            return Err(ProtocolError::generated(format!(
                "{path} is not one of the allowed enum values"
            )));
        }
    }
    if let Some(object) = value.as_object() {
        let properties = schema.get("properties").and_then(Value::as_object);
        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            for required in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(required) {
                    return Err(ProtocolError::generated(format!(
                        "{path} is missing required property {required:?}"
                    )));
                }
            }
        }
        for (name, child) in object {
            if let Some(child_schema) = properties.and_then(|properties| properties.get(name)) {
                validate_value(child, Some(child_schema), &format!("{path}.{name}"))?;
            } else {
                match schema.get("additionalProperties") {
                    Some(Value::Bool(false)) => {
                        return Err(ProtocolError::generated(format!(
                            "{path} has unknown property {name:?}"
                        )))
                    }
                    Some(Value::Object(_)) => validate_value(
                        child,
                        schema.get("additionalProperties"),
                        &format!("{path}.{name}"),
                    )?,
                    _ => {}
                }
            }
        }
    }
    if let (Some(array), Some(items)) = (value.as_array(), schema.get("items")) {
        for (index, child) in array.iter().enumerate() {
            validate_value(child, Some(items), &format!("{path}[{index}]"))?;
        }
    }
    Ok(())
}

fn value_matches_type(value: &Value, kind: &str) -> bool {
    match kind {
        "string" => value.is_string(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "null" => value.is_null(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tool() -> ToolDefinition {
        serde_json::from_value(json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": " Write a file. ",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target"},
                        "content": {"type": "string"},
                        "mode": {"type": "string", "enum": ["create", "replace"]},
                        "priority": {"type": "integer"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "metadata": {
                            "type": "object",
                            "properties": {"executable": {"type": "boolean"}},
                            "additionalProperties": false
                        }
                    },
                    "required": ["path", "content"]
                }
            }
        }))
        .unwrap()
    }

    fn messages(value: Value) -> Vec<ChatMessage> {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn prompt_snapshots_tool_definitions_and_replay() {
        let messages = messages(json!([
            {"role":"system", "content":"Be precise."},
            {"role":"user", "content":"Make it."},
            {"role":"assistant", "content":null, "tool_calls":[{
                "id":"abc", "type":"function",
                "function":{"name":"write_file", "arguments":"{\"path\":\"x.rs\",\"content\":\"fn main() {}\"}"}
            }]},
            {"role":"tool", "tool_call_id":"abc", "name":"write_file", "content":"ok"},
            {"role":"user", "content":"Continue."}
        ]));
        let prompt = render_prompt(&messages, &[tool()]).unwrap();
        assert!(prompt.starts_with("<|im_start|>system\nBe precise.\n\nYou have access"));
        assert!(prompt.contains("<description>Write a file.</description>"));
        assert!(prompt.contains("<enum>[`create`, `replace`]</enum>"));
        assert!(prompt.contains("<required>[`path`, `content`]</required>"));
        assert!(prompt.contains("<function=write_file>\n<parameter=content>\nfn main() {}"));
        assert!(
            prompt.contains("<|im_start|>user\n<tool_response>\nok\n</tool_response>\n<|im_end|>")
        );
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn prompt_rejects_content_parts_and_unpaired_tool_results() {
        let content_parts =
            messages(json!([{"role":"user", "content":[{"type":"text","text":"x"}]}]));
        assert!(render_prompt(&content_parts, &[])
            .unwrap_err()
            .message
            .contains("string or null"));

        let unpaired = messages(json!([{
            "role":"tool", "tool_call_id":"missing", "content":"x"
        }]));
        assert!(render_prompt(&unpaired, &[])
            .unwrap_err()
            .message
            .contains("no pending call"));
    }

    #[test]
    fn native_tool_calls_are_coerced_and_validated() {
        let output = "thinking first\n<tool_call>\n<function=write_file>\n\
            <parameter=path>\nx.rs\n</parameter>\n\
            <parameter=content>\nfn main() {}\n</parameter>\n\
            <parameter=priority>\n3\n</parameter>\n\
            <parameter=tags>\n[\"rust\",\"cli\"]\n</parameter>\n\
            <parameter=metadata>\n{\"executable\":true}\n</parameter>\n\
            </function>\n</tool_call>";
        let translated = translate_output(output, &[tool()]).unwrap();
        assert_eq!(translated.content.as_deref(), Some("thinking first"));
        assert_eq!(translated.tool_calls[0].name, "write_file");
        assert_eq!(
            serde_json::from_str::<Value>(&translated.tool_calls[0].arguments).unwrap(),
            json!({
                "path":"x.rs",
                "content":"fn main() {}",
                "priority":3,
                "tags":["rust", "cli"],
                "metadata":{"executable":true}
            })
        );
    }

    #[test]
    fn native_string_arguments_preserve_quotes_and_meaningful_edge_whitespace() {
        let output = "<tool_call>\n<function=write_file>\n\
            <parameter=path>\nscript.js\n</parameter>\n\
            <parameter=content>\n  \"use strict\";  \n</parameter>\n\
            </function>\n</tool_call>";
        let translated = translate_output(output, &[tool()]).unwrap();
        let arguments = serde_json::from_str::<Value>(&translated.tool_calls[0].arguments).unwrap();
        assert_eq!(arguments["content"], json!("  \"use strict\";  "));

        let output = "<tool_call>\n<function=write_file>\n\
            <parameter=path>\nmodule.py\n</parameter>\n\
            <parameter=content>\n\n\"\"\"doc\"\"\"\nbody\n\n</parameter>\n\
            </function>\n</tool_call>";
        let translated = translate_output(output, &[tool()]).unwrap();
        let arguments = serde_json::from_str::<Value>(&translated.tool_calls[0].arguments).unwrap();
        assert_eq!(arguments["content"], json!("\n\"\"\"doc\"\"\"\nbody\n"));
    }

    #[test]
    fn union_coercion_tries_later_types_after_schema_validation_fails() {
        let schema = json!({"type":["integer", "string"], "enum":["1"]});
        assert_eq!(coerce_value("1", Some(&schema)).unwrap(), json!("1"));
    }

    #[test]
    fn malformed_or_schema_invalid_tool_calls_never_become_prose() {
        for output in [
            "<tool_call><function=write_file>",
            "<tool_call><function=unknown></function></tool_call>",
            "<tool_call><function=write_file><parameter=path>x</parameter></function></tool_call>",
            "answer <function=write_file></function>",
            "<tool_call><function=write_file><parameter=path>x</parameter><parameter=content>y</parameter><parameter=metadata>{\"executable\":1}</parameter></function></tool_call>",
        ] {
            assert!(translate_output(output, &[tool()]).is_err(), "{output}");
        }
    }

    #[test]
    fn ordinary_output_remains_content() {
        assert_eq!(
            translate_output("ordinary answer", &[tool()]).unwrap(),
            TranslatedOutput {
                content: Some("ordinary answer".to_owned()),
                tool_calls: vec![],
            }
        );
    }
}
