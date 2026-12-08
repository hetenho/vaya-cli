use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Anthropic,
    OpenAi,
}

impl Provider {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "anthropic" | "claude" => Ok(Self::Anthropic),
            "openai" | "openai-compat" | "local" => Ok(Self::OpenAi),
            other => anyhow::bail!("Unsupported provider `{other}` (use `anthropic` or `openai`)"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheControl {
    #[serde(rename = "type")]
    pub kind: String,
}

impl CacheControl {
    pub fn ephemeral() -> Self {
        Self {
            kind: "ephemeral".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemBlock {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

impl SystemBlock {
    pub fn cached(text: String) -> Self {
        Self {
            kind: "text".to_string(),
            text,
            cache_control: Some(CacheControl::ephemeral()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ContentBlock {
    #[serde(rename = "text")]
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MessageRequest {
    pub model: String,
    pub max_tokens: u32,
    pub system: Vec<SystemBlock>,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Tool>,
    pub stream: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cache_creation_input_tokens: u64,
    #[serde(default)]
    pub cache_read_input_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct MessageResponse {
    pub content: Vec<ContentBlock>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Copy)]
pub struct Pricing {
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
    pub cache_write_per_mtok: f64,
    pub cache_read_per_mtok: f64,
}

impl Pricing {
    pub fn for_model(model: &str) -> Self {
        let m = model.to_ascii_lowercase();
        if m.contains("haiku") {
            Self {
                input_per_mtok: 0.80,
                output_per_mtok: 4.00,
                cache_write_per_mtok: 1.00,
                cache_read_per_mtok: 0.08,
            }
        } else if m.contains("opus") {
            Self {
                input_per_mtok: 15.00,
                output_per_mtok: 75.00,
                cache_write_per_mtok: 18.75,
                cache_read_per_mtok: 1.50,
            }
        } else if m.contains("sonnet") || m.contains("claude") {
            Self {
                input_per_mtok: 3.00,
                output_per_mtok: 15.00,
                cache_write_per_mtok: 3.75,
                cache_read_per_mtok: 0.30,
            }
        } else {
            Self {
                input_per_mtok: 0.0,
                output_per_mtok: 0.0,
                cache_write_per_mtok: 0.0,
                cache_read_per_mtok: 0.0,
            }
        }
    }

    pub fn cost_usd(&self, u: &Usage) -> f64 {
        (u.input_tokens as f64 * self.input_per_mtok
            + u.output_tokens as f64 * self.output_per_mtok
            + u.cache_creation_input_tokens as f64 * self.cache_write_per_mtok
            + u.cache_read_input_tokens as f64 * self.cache_read_per_mtok)
            / 1_000_000.0
    }
}

pub fn minimal_tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "bash".to_string(),
            description: "Run a bash command.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" }
                },
                "required": ["command"]
            }),
            cache_control: None,
        },
        Tool {
            name: "edit".to_string(),
            description: "Create file (empty old_str) or replace unique old_str with new_str."
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "old_str": { "type": "string" },
                    "new_str": { "type": "string" }
                },
                "required": ["path", "old_str", "new_str"]
            }),
            cache_control: Some(CacheControl::ephemeral()),
        },
    ]
}

#[derive(Clone)]
pub struct LlmClient {
    http: Client,
    provider: Provider,
    base_url: String,
    api_key: String,
}

impl LlmClient {
    pub fn new(provider: Provider, base_url: Option<String>, api_key: String) -> Self {
        let base_url = base_url.unwrap_or_else(|| match provider {
            Provider::Anthropic => "https://api.anthropic.com".to_string(),
            Provider::OpenAi => "https://api.openai.com/v1".to_string(),
        });
        Self {
            http: Client::new(),
            provider,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
        }
    }

    pub async fn stream_message<F>(
        &self,
        req: &MessageRequest,
        on_text: F,
    ) -> Result<MessageResponse>
    where
        F: FnMut(&str),
    {
        match self.provider {
            Provider::Anthropic => self.stream_anthropic(req, on_text).await,
            Provider::OpenAi => self.stream_openai(req, on_text).await,
        }
    }

    async fn stream_anthropic<F>(
        &self,
        req: &MessageRequest,
        mut on_text: F,
    ) -> Result<MessageResponse>
    where
        F: FnMut(&str),
    {
        let url = format!("{}/v1/messages", self.base_url);
        let mut resp = self
            .http
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(req)
            .send()
            .await
            .context("Failed to send request to Anthropic API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Anthropic API error ({status}): {body}");
        }

        enum PendingBlock {
            Text(String),
            ToolUse {
                id: String,
                name: String,
                json_buf: String,
            },
        }

        let mut pending: Vec<PendingBlock> = Vec::new();
        let mut usage = Usage::default();
        let mut line_buf: Vec<u8> = Vec::new();

        while let Some(chunk) = resp.chunk().await.context("Stream read error")? {
            line_buf.extend_from_slice(&chunk);
            while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                let raw_line: Vec<u8> = line_buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&raw_line);
                let line = line.trim();
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data == "[DONE]" {
                    continue;
                }
                let Ok(ev) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                match ev["type"].as_str().unwrap_or("") {
                    "message_start" => {
                        if let Some(u) = ev.pointer("/message/usage") {
                            usage.input_tokens = u["input_tokens"].as_u64().unwrap_or(0);
                            usage.cache_creation_input_tokens =
                                u["cache_creation_input_tokens"].as_u64().unwrap_or(0);
                            usage.cache_read_input_tokens =
                                u["cache_read_input_tokens"].as_u64().unwrap_or(0);
                        }
                    }
                    "content_block_start" => {
                        let block = &ev["content_block"];
                        match block["type"].as_str().unwrap_or("") {
                            "text" => {
                                let initial = block["text"].as_str().unwrap_or("").to_string();
                                if !initial.is_empty() {
                                    on_text(&initial);
                                }
                                pending.push(PendingBlock::Text(initial));
                            }
                            "tool_use" => {
                                pending.push(PendingBlock::ToolUse {
                                    id: block["id"].as_str().unwrap_or("").to_string(),
                                    name: block["name"].as_str().unwrap_or("").to_string(),
                                    json_buf: String::new(),
                                });
                            }
                            _ => {}
                        }
                    }
                    "content_block_delta" => {
                        let idx = ev["index"].as_u64().unwrap_or(0) as usize;
                        let delta = &ev["delta"];
                        if let Some(slot) = pending.get_mut(idx) {
                            match (slot, delta["type"].as_str().unwrap_or("")) {
                                (PendingBlock::Text(buf), "text_delta") => {
                                    if let Some(t) = delta["text"].as_str() {
                                        buf.push_str(t);
                                        on_text(t);
                                    }
                                }
                                (PendingBlock::ToolUse { json_buf, .. }, "input_json_delta") => {
                                    if let Some(p) = delta["partial_json"].as_str() {
                                        json_buf.push_str(p);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    "message_delta" => {
                        if let Some(out) = ev.pointer("/usage/output_tokens").and_then(Value::as_u64)
                        {
                            usage.output_tokens = out;
                        }
                    }
                    "error" => {
                        anyhow::bail!("Anthropic stream error: {}", ev["error"]);
                    }
                    _ => {}
                }
            }
        }

        let mut content = Vec::with_capacity(pending.len());
        for block in pending {
            match block {
                PendingBlock::Text(text) => {
                    if !text.is_empty() {
                        content.push(ContentBlock::Text {
                            text,
                            cache_control: None,
                        });
                    }
                }
                PendingBlock::ToolUse { id, name, json_buf } => {
                    let trimmed = json_buf.trim();
                    let input = if trimmed.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(trimmed).unwrap_or_else(|_| json!({}))
                    };
                    content.push(ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        cache_control: None,
                    });
                }
            }
        }

        Ok(MessageResponse { content, usage })
    }

    async fn stream_openai<F>(
        &self,
        req: &MessageRequest,
        mut on_text: F,
    ) -> Result<MessageResponse>
    where
        F: FnMut(&str),
    {
        let mut oai_messages: Vec<Value> = Vec::new();
        let system_text: String = req
            .system
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        if !system_text.is_empty() {
            oai_messages.push(json!({ "role": "system", "content": system_text }));
        }

        for msg in &req.messages {
            match msg.role {
                Role::User => {
                    let mut text_parts = Vec::new();
                    for block in &msg.content {
                        match block {
                            ContentBlock::Text { text, .. } => text_parts.push(text.clone()),
                            ContentBlock::ToolResult {
                                tool_use_id,
                                content,
                                ..
                            } => {
                                oai_messages.push(json!({
                                    "role": "tool",
                                    "tool_call_id": tool_use_id,
                                    "content": content,
                                }));
                            }
                            ContentBlock::ToolUse { .. } => {}
                        }
                    }
                    if !text_parts.is_empty() {
                        oai_messages.push(json!({
                            "role": "user",
                            "content": text_parts.join("\n"),
                        }));
                    }
                }
                Role::Assistant => {
                    let mut text_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for block in &msg.content {
                        match block {
                            ContentBlock::Text { text, .. } => text_parts.push(text.clone()),
                            ContentBlock::ToolUse {
                                id, name, input, ..
                            } => {
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": input.to_string(),
                                    }
                                }));
                            }
                            ContentBlock::ToolResult { .. } => {}
                        }
                    }
                    let mut obj = json!({
                        "role": "assistant",
                        "content": if text_parts.is_empty() { Value::Null } else { Value::String(text_parts.join("\n")) },
                    });
                    if !tool_calls.is_empty() {
                        obj["tool_calls"] = Value::Array(tool_calls);
                    }
                    oai_messages.push(obj);
                }
            }
        }

        let mut payload = json!({
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": oai_messages,
            "stream": true,
            "stream_options": { "include_usage": true },
        });

        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.input_schema,
                        }
                    })
                })
                .collect();
            payload["tools"] = Value::Array(tools);
        }

        let url = format!("{}/chat/completions", self.base_url);
        let mut builder = self
            .http
            .post(&url)
            .header("content-type", "application/json")
            .json(&payload);
        if !self.api_key.is_empty() {
            builder = builder.header("authorization", format!("Bearer {}", self.api_key));
        }

        let mut resp = builder
            .send()
            .await
            .context("Failed to send request to OpenAI-compatible API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("OpenAI-compatible API error ({status}): {body}");
        }

        struct PendingTool {
            id: String,
            name: String,
            args: String,
        }

        let mut text_buf = String::new();
        let mut tools: Vec<PendingTool> = Vec::new();
        let mut usage = Usage::default();
        let mut line_buf: Vec<u8> = Vec::new();

        while let Some(chunk) = resp.chunk().await.context("Stream read error")? {
            line_buf.extend_from_slice(&chunk);
            while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                let raw_line: Vec<u8> = line_buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&raw_line);
                let line = line.trim();
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data == "[DONE]" {
                    continue;
                }
                let Ok(ev) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(u) = ev.get("usage").filter(|v| v.is_object()) {
                    usage.input_tokens = u["prompt_tokens"].as_u64().unwrap_or(usage.input_tokens);
                    usage.output_tokens =
                        u["completion_tokens"].as_u64().unwrap_or(usage.output_tokens);
                }
                if let Some(delta) = ev.pointer("/choices/0/delta") {
                    if let Some(t) = delta["content"].as_str() {
                        text_buf.push_str(t);
                        on_text(t);
                    }
                    if let Some(calls) = delta["tool_calls"].as_array() {
                        for call in calls {
                            let idx = call["index"].as_u64().unwrap_or(0) as usize;
                            while tools.len() <= idx {
                                tools.push(PendingTool {
                                    id: String::new(),
                                    name: String::new(),
                                    args: String::new(),
                                });
                            }
                            if let Some(id) = call["id"].as_str() {
                                tools[idx].id = id.to_string();
                            }
                            if let Some(name) = call.pointer("/function/name").and_then(Value::as_str)
                            {
                                tools[idx].name.push_str(name);
                            }
                            if let Some(args) =
                                call.pointer("/function/arguments").and_then(Value::as_str)
                            {
                                tools[idx].args.push_str(args);
                            }
                        }
                    }
                }
            }
        }

        let mut content = Vec::new();
        if !text_buf.is_empty() {
            content.push(ContentBlock::Text {
                text: text_buf,
                cache_control: None,
            });
        }
        for (i, t) in tools.into_iter().enumerate() {
            let trimmed = t.args.trim();
            let input = if trimmed.is_empty() {
                json!({})
            } else {
                serde_json::from_str(trimmed).unwrap_or_else(|_| json!({}))
            };
            let id = if t.id.is_empty() {
                format!("call_{i}")
            } else {
                t.id
            };
            content.push(ContentBlock::ToolUse {
                id,
                name: t.name,
                input,
                cache_control: None,
            });
        }

        Ok(MessageResponse { content, usage })
    }
}
