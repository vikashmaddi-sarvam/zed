use anyhow::{Result, anyhow};
use futures::{
    AsyncBufReadExt, AsyncReadExt,
    io::BufReader,
    stream::{BoxStream, StreamExt},
};
use http_client::{
    AsyncBody, CustomHeaders, HttpClient, Method, Request as HttpRequest, RequestBuilderExt,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::convert::TryFrom;

pub const SARVAM_API_URL: &str = "https://api.sarvam.ai/v2";

#[derive(Clone, Copy, Serialize, Deserialize, Debug, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    System,
    Tool,
}

impl TryFrom<String> for Role {
    type Error = anyhow::Error;

    fn try_from(value: String) -> Result<Self> {
        match value.as_str() {
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "system" => Ok(Self::System),
            "tool" => Ok(Self::Tool),
            _ => anyhow::bail!("invalid role '{value}'"),
        }
    }
}

impl From<Role> for String {
    fn from(val: Role) -> Self {
        match val {
            Role::User => "user".to_owned(),
            Role::Assistant => "assistant".to_owned(),
            Role::System => "system".to_owned(),
            Role::Tool => "tool".to_owned(),
        }
    }
}

#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub enum Model {
    #[serde(rename = "sarvam-105b")]
    #[default]
    Sarvam105B,
    #[serde(rename = "sarvam-105b-conversations")]
    Sarvam105BConversations,
    #[serde(rename = "glm5.3")]
    Glm53,
    #[serde(rename = "glm5.3-flash")]
    Glm53Flash,
    #[serde(rename = "gemma4")]
    Gemma4,
    #[serde(rename = "deepseekv4.1-flash-1017")]
    DeepSeekV41Flash1017,
    #[serde(rename = "deepseekv4.1-flash-1017-interactive")]
    DeepSeekV41Flash1017Interactive,
    #[serde(rename = "qwen38-27b")]
    Qwen3827B,
    #[serde(rename = "custom")]
    Custom {
        name: String,
        /// The name displayed in the UI, such as in the agent panel model dropdown menu.
        display_name: Option<String>,
        max_tokens: u64,
        max_output_tokens: Option<u64>,
    },
}

impl Model {
    pub fn default_fast() -> Self {
        Model::Glm53Flash
    }

    pub fn from_id(id: &str) -> Result<Self> {
        match id {
            "sarvam-105b" => Ok(Self::Sarvam105B),
            "sarvam-105b-conversations" => Ok(Self::Sarvam105BConversations),
            "glm5.3" => Ok(Self::Glm53),
            "glm5.3-flash" => Ok(Self::Glm53Flash),
            "gemma4" => Ok(Self::Gemma4),
            "deepseekv4.1-flash-1017" => Ok(Self::DeepSeekV41Flash1017),
            "deepseekv4.1-flash-1017-interactive" => Ok(Self::DeepSeekV41Flash1017Interactive),
            "qwen38-27b" => Ok(Self::Qwen3827B),
            _ => anyhow::bail!("invalid model id {id}"),
        }
    }

    pub fn id(&self) -> &str {
        match self {
            Self::Sarvam105B => "sarvam-105b",
            Self::Sarvam105BConversations => "sarvam-105b-conversations",
            Self::Glm53 => "glm5.3",
            Self::Glm53Flash => "glm5.3-flash",
            Self::Gemma4 => "gemma4",
            Self::DeepSeekV41Flash1017 => "deepseekv4.1-flash-1017",
            Self::DeepSeekV41Flash1017Interactive => "deepseekv4.1-flash-1017-interactive",
            Self::Qwen3827B => "qwen38-27b",
            Self::Custom { name, .. } => name,
        }
    }

    pub fn display_name(&self) -> &str {
        match self {
            Self::Sarvam105B => "Sarvam 105B",
            Self::Sarvam105BConversations => "Sarvam 105B Conversations",
            Self::Glm53 => "GLM 5.3",
            Self::Glm53Flash => "GLM 5.3 Flash",
            Self::Gemma4 => "Gemma 4 31B",
            Self::DeepSeekV41Flash1017 => "DeepSeek V4.1 Flash 1017",
            Self::DeepSeekV41Flash1017Interactive => "DeepSeek V4.1 Flash 1017 Interactive",
            Self::Qwen3827B => "Qwen 3.8 27B",
            Self::Custom {
                name, display_name, ..
            } => display_name.as_ref().unwrap_or(name).as_str(),
        }
    }

    pub fn supports_images(&self) -> bool {
        matches!(
            self,
            Self::Glm53Flash
                | Self::Gemma4
                | Self::DeepSeekV41Flash1017
                | Self::DeepSeekV41Flash1017Interactive
                | Self::Qwen3827B
        )
    }

    pub fn max_token_count(&self) -> u64 {
        match self {
            Self::Sarvam105B => 128_000,
            Self::Sarvam105BConversations => 32_000,
            Self::Glm53 | Self::Glm53Flash => 1_048_576,
            Self::Gemma4 => 262_144,
            Self::DeepSeekV41Flash1017 | Self::DeepSeekV41Flash1017Interactive => 1_048_576,
            Self::Qwen3827B => 262_144,
            Self::Custom { max_tokens, .. } => *max_tokens,
        }
    }

    pub fn max_output_tokens(&self) -> Option<u64> {
        match self {
            Self::Sarvam105B => Some(16_384),
            Self::Sarvam105BConversations => Some(2_048),
            Self::Glm53 | Self::Glm53Flash => Some(32_768),
            Self::Gemma4 => Some(8_192),
            Self::DeepSeekV41Flash1017 | Self::DeepSeekV41Flash1017Interactive => Some(32_768),
            Self::Qwen3827B => Some(32_768),
            Self::Custom {
                max_output_tokens, ..
            } => *max_output_tokens,
        }
    }

    pub fn reasoning(&self) -> Option<Reasoning> {
        match self {
            Self::Sarvam105B => Some(Reasoning {
                efforts: &["low", "medium", "high"],
                default_effort: "low",
                can_disable: true,
            }),
            Self::Sarvam105BConversations => None,
            Self::Glm53 => Some(Reasoning {
                efforts: &["low", "high", "max"],
                default_effort: "max",
                can_disable: false,
            }),
            Self::Glm53Flash => Some(Reasoning {
                efforts: &["low", "high", "max"],
                default_effort: "high",
                can_disable: false,
            }),
            Self::Gemma4 => Some(Reasoning {
                efforts: &["low", "high", "max"],
                default_effort: "low",
                can_disable: true,
            }),
            Self::DeepSeekV41Flash1017 | Self::DeepSeekV41Flash1017Interactive => Some(Reasoning {
                efforts: &["low", "high", "max"],
                default_effort: "high",
                can_disable: true,
            }),
            Self::Qwen3827B => Some(Reasoning {
                efforts: &["low", "high", "max"],
                default_effort: "high",
                can_disable: true,
            }),
            Self::Custom { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Reasoning {
    pub efforts: &'static [&'static str],
    pub default_effort: &'static str,
    pub can_disable: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Request {
    pub model: String,
    pub messages: Vec<RequestMessage>,
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    Max,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoice {
    None,
    Auto,
    Required,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolDefinition {
    Function { function: FunctionDefinition },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<Value>,
}

#[derive(Serialize, Deserialize, Debug, Eq, PartialEq)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum RequestMessage {
    Assistant {
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_content: Option<String>,
    },
    User {
        content: MessageContent,
    },
    System {
        content: String,
    },
    Tool {
        content: MessageContent,
        tool_call_id: String,
    },
}

#[derive(Serialize, Deserialize, Clone, Debug, Eq, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Plain(String),
    Multipart(Vec<MessagePart>),
}

impl MessageContent {
    pub fn push_part(&mut self, part: MessagePart) {
        match self {
            MessageContent::Plain(text) => {
                let text = std::mem::take(text);
                *self = MessageContent::Multipart(vec![MessagePart::Text { text }, part]);
            }
            MessageContent::Multipart(parts) => parts.push(part),
        }
    }
}

impl From<Vec<MessagePart>> for MessageContent {
    fn from(mut parts: Vec<MessagePart>) -> Self {
        if let [MessagePart::Text { text }] = parts.as_mut_slice() {
            MessageContent::Plain(std::mem::take(text))
        } else {
            MessageContent::Multipart(parts)
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Eq, PartialEq)]
#[serde(tag = "type")]
pub enum MessagePart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    Image { image_url: ImageUrl },
}

#[derive(Serialize, Deserialize, Clone, Debug, Eq, PartialEq)]
pub struct ImageUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Eq, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(flatten)]
    pub content: ToolCallContent,
}

#[derive(Serialize, Deserialize, Debug, Eq, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ToolCallContent {
    Function { function: FunctionContent },
}

#[derive(Serialize, Deserialize, Debug, Eq, PartialEq)]
pub struct FunctionContent {
    pub name: String,
    pub arguments: String,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct StreamResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<StreamChoice>,
    pub usage: Option<Usage>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct StreamChoice {
    pub index: u32,
    pub delta: StreamDelta,
    pub finish_reason: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Default)]
pub struct StreamDelta {
    pub role: Option<Role>,
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallChunk>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ToolCallChunk {
    pub index: usize,
    pub id: Option<String>,
    pub function: Option<FunctionChunk>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct FunctionChunk {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(default)]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Serialize, Deserialize, Debug, Default)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: u64,
}

#[derive(Serialize, Deserialize, Debug, Default)]
pub struct CompletionTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: u64,
}

pub async fn stream_completion(
    client: &dyn HttpClient,
    api_url: &str,
    api_key: &str,
    request: Request,
    extra_headers: &CustomHeaders,
) -> Result<BoxStream<'static, Result<StreamResponse>>> {
    let uri = format!("{api_url}/chat/completions");
    let request = HttpRequest::builder()
        .method(Method::POST)
        .uri(uri)
        .header("Content-Type", "application/json")
        .header("api-subscription-key", api_key.trim())
        .extra_headers(extra_headers)
        .body(AsyncBody::from(serde_json::to_string(&request)?))?;
    let mut response = client.send(request).await?;

    if response.status().is_success() {
        let reader = BufReader::new(response.into_body());
        Ok(reader
            .lines()
            .filter_map(|line| async move {
                match line {
                    Ok(line) => {
                        let line = line.strip_prefix("data: ")?;
                        if line == "[DONE]" {
                            None
                        } else {
                            Some(serde_json::from_str(line).map_err(Into::into))
                        }
                    }
                    Err(error) => Some(Err(anyhow!(error))),
                }
            })
            .boxed())
    } else {
        let mut body = String::new();
        response.body_mut().read_to_string(&mut body).await?;
        anyhow::bail!(
            "Failed to connect to Sarvam API: {} {}",
            response.status(),
            body,
        );
    }
}
