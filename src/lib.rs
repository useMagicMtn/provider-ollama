//! Inference through a locally running Ollama server.
//!
//! Supported task schemas:
//! - `chat`: `{"messages":[{"role":"user","content":"..."}]}` returns
//!   `{"message":{"role":"assistant","content":"..."}}`.
//! - `embedding`: `{"texts":["..."]}` returns `{"vectors":[[...]]}`.

/// Version of this independently released provider library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

use std::net::IpAddr;
use std::time::Duration;

use anyhow::{Result, ensure};
use magicmtn_sdk::plugin::rpc::MessageLimit;
use magicmtn_sdk::plugin::{ErrorCode, ProviderDiagnostics, ProviderError, ProviderFailure};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use url::{Host, Url};

use magicmtn_sdk::{BoxFuture, InferenceBackend, InferenceRequest, InferenceResponse};

fn failure(reason: &str, message: &str, action: &str, status: Option<u16>) -> anyhow::Error {
    ProviderFailure {
        error: ProviderError {
            code: if status.is_some()
                || matches!(
                    reason,
                    "connection_failed" | "request_timeout" | "invalid_response"
                ) {
                ErrorCode::UpstreamUnavailable
            } else {
                ErrorCode::InvalidRequest
            },
            retryable: false,
            message: message.into(),
        },
        diagnostics: ProviderDiagnostics {
            reason: reason.into(),
            upstream_status: status,
            retry_after_ms: None,
            action: Some(action.into()),
            context: [("operation".into(), "infer".into())].into(),
        },
    }
    .into()
}
fn invalid(message: &str) -> anyhow::Error {
    let response = message.starts_with("invalid Ollama")
        || message.starts_with("Ollama chat result")
        || message.starts_with("Ollama did not return")
        || message.starts_with("malformed Ollama")
        || message.starts_with("Ollama returned");
    failure(
        if response {
            "invalid_response"
        } else {
            "invalid_request"
        },
        message,
        if response {
            "Check the local Ollama version, model compatibility, and response schema."
        } else {
            "Use an installed local model and supported chat or embedding parameters; check messages and tool-call arguments."
        },
        None,
    )
}
macro_rules! check {
    ($condition:expr, $message:literal $(,)?) => {
        ensure!($condition, invalid($message))
    };
}

/// Capabilities of the credential-free local inference adapter.
/// Discovery declares task support without contacting Ollama or selecting a model.
pub fn capabilities() -> magicmtn_sdk::plugin::Capabilities {
    let mut capabilities =
        magicmtn_sdk::plugin::Capabilities::inference(vec!["chat".into(), "embedding".into()]);
    capabilities.inference_model_discovery = true;
    capabilities
}

#[derive(Clone)]
pub struct OllamaProvider {
    client: Client,
    base_url: Url,
}

impl OllamaProvider {
    /// Connect to the usual local Ollama listener. Ollama must already be running.
    pub fn localhost() -> Self {
        Self::new(Url::parse("http://127.0.0.1:11434/").expect("valid Ollama URL"))
            .expect("valid local Ollama URL")
    }

    /// Use another loopback listener, for example a local test server.
    pub fn new(base_url: Url) -> Result<Self> {
        let loopback = match base_url.host() {
            Some(Host::Domain("localhost")) => true,
            Some(Host::Ipv4(ip)) => IpAddr::V4(ip).is_loopback(),
            Some(Host::Ipv6(ip)) => IpAddr::V6(ip).is_loopback(),
            _ => false,
        };
        check!(
            base_url.scheme() == "http" && loopback,
            "Ollama URL must use local HTTP"
        );
        check!(
            base_url.username().is_empty() && base_url.password().is_none(),
            "Ollama URL must not contain credentials"
        );
        check!(
            base_url.path() == "/" && base_url.query().is_none(),
            "Ollama URL must be a base URL"
        );
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .timeout(Duration::from_secs(300))
            .build()?;
        Ok(Self { client, base_url })
    }

    async fn post(&self, path: &str, body: Value) -> Result<Value> {
        let limit = message_limit()?;
        let url = self.base_url.join(path)?;
        let response = self.client.post(url).json(&body).send().await.map_err(|error| {
            failure(if error.is_timeout() { "request_timeout" } else { "connection_failed" }, "Could not reach local Ollama", "Check the local Ollama listener and model loading state before retrying; request completion may be unknown.", None)
        })?;
        let status = response.status();
        if !status.is_success() {
            let (reason, action) = match status.as_u16() {
                404 => (
                    "model_not_found",
                    "Check the selected model with ollama list; install the intended local model explicitly.",
                ),
                429 => (
                    "capacity_exceeded",
                    "Wait for local inference capacity and reduce concurrent requests.",
                ),
                _ => (
                    "http_rejected",
                    "Inspect the local Ollama service logs and model memory requirements before retrying.",
                ),
            };
            return Err(failure(
                reason,
                "Ollama rejected the inference request",
                action,
                Some(status.as_u16()),
            ));
        }
        read_response(response, limit).await
    }

    async fn infer_inner(&self, request: &InferenceRequest) -> Result<InferenceResponse> {
        if let Some(provider) = &request.model.provider {
            check!(provider == "ollama", "model provider must be ollama");
        }
        check!(
            !request.model.model.trim().is_empty(),
            "model name is required"
        );
        check!(
            !request.model.model.ends_with(":cloud"),
            "Ollama cloud models are not supported by the local provider"
        );
        check!(
            request.model.version.is_none(),
            "put the model version in the Ollama model name"
        );
        check!(
            request.model.parameters.is_null()
                || request.model.parameters == json!({})
                || (request.task == "chat"
                    && request.model.parameters == json!({"temperature": 0})),
            "unsupported Ollama inference parameters"
        );

        let model = &request.model.model;
        match request.task.as_str() {
            "chat" => {
                let input: ChatInput =
                    serde_json::from_value(magicmtn_sdk::chat::normalize_input(&request.input)?)
                        .map_err(|_| {
                            invalid("chat input must contain messages with role and content")
                        })?;
                check!(
                    !input.messages.is_empty(),
                    "chat needs at least one message"
                );
                let mut body = json!({
                    "model": model, "messages": ollama_messages(input.messages)?, "tools": input.tools,
                    "stream": false, "think": model.starts_with("qwen3:")
                });
                let details = self.post("api/show", json!({"model":model})).await?;
                let (context_window, max_tokens) = model_limits(&details)?;
                body["options"] = json!({"num_ctx":context_window,"num_predict":max_tokens});
                if request.model.parameters == json!({"temperature": 0}) {
                    body["options"]["temperature"] = json!(0);
                }
                let raw = self.post("api/chat", body).await?;
                let result: ChatResult = serde_json::from_value(raw)
                    .map_err(|_| invalid("invalid Ollama chat result"))?;
                check!(result.done, "Ollama chat result is incomplete");
                check!(
                    result.message.role == "assistant",
                    "Ollama did not return an assistant message"
                );
                for call in &result.message.tool_calls {
                    check!(
                        call["function"]["name"]
                            .as_str()
                            .is_some_and(|name| !name.is_empty()),
                        "malformed Ollama tool name"
                    );
                    check!(
                        call["function"]["arguments"].is_object(),
                        "malformed Ollama tool arguments"
                    );
                }
                Ok(InferenceResponse {
                    model: result.model,
                    output: json!({"message": magicmtn_sdk::chat::normalize_message(
                        &json!({"role":"assistant","content":result.message.content,"tool_calls":result.message.tool_calls}),
                        &format!("call_{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()))?, "usage": result.usage}),
                })
            }
            "embedding" => {
                let input: EmbeddingInput = serde_json::from_value(request.input.clone())
                    .map_err(|_| invalid("embedding input must contain texts"))?;
                check!(!input.texts.is_empty(), "embedding needs at least one text");
                let count = input.texts.len();
                let raw = self
                    .post(
                        "api/embed",
                        json!({
                            "model": model, "input": input.texts, "truncate": false
                        }),
                    )
                    .await?;
                let result: EmbeddingResult = serde_json::from_value(raw)
                    .map_err(|_| invalid("invalid Ollama embedding result"))?;
                check!(
                    result.embeddings.len() == count,
                    "Ollama returned the wrong number of embeddings"
                );
                Ok(InferenceResponse {
                    model: result.model,
                    output: json!({"vectors": result.embeddings}),
                })
            }
            _ => Err(invalid(
                "Ollama does not support this task; use chat or embedding",
            )),
        }
    }
}

// Model defaults come from /api/show, not from provider policy. Missing or
// malformed native metadata must not create an invented token budget.
fn model_limits(details: &Value) -> Result<(u32, u32)> {
    let info = details["model_info"]
        .as_object()
        .ok_or_else(|| invalid("invalid Ollama model context window"))?;
    let architecture = info.get("general.architecture").and_then(Value::as_str);
    let native = if let Some(architecture) = architecture {
        info.get(&format!("{architecture}.context_length"))
    } else {
        let mut lengths = info
            .iter()
            .filter(|(key, _)| key.ends_with(".context_length"));
        let first = lengths.next().map(|(_, value)| value);
        check!(
            lengths.next().is_none(),
            "invalid Ollama model context window"
        );
        first
    }
    .and_then(Value::as_u64)
    .and_then(|value| u32::try_from(value).ok())
    .filter(|value| *value > 0)
    .ok_or_else(|| invalid("invalid Ollama model context window"))?;
    let parameters = match details.get("parameters") {
        None | Some(Value::Null) => "",
        Some(Value::String(parameters)) => parameters,
        _ => return Err(invalid("invalid Ollama model parameters")),
    };
    let mut context = None;
    let mut output = None;
    for line in parameters.lines() {
        let mut fields = line.split_whitespace();
        let target = match fields.next() {
            Some("num_ctx") => &mut context,
            Some("num_predict") => &mut output,
            _ => continue,
        };
        check!(target.is_none(), "invalid Ollama model parameters");
        let value = fields
            .next()
            .and_then(|value| value.parse::<i64>().ok())
            .ok_or_else(|| invalid("invalid Ollama model parameters"))?;
        check!(fields.next().is_none(), "invalid Ollama model parameters");
        *target = Some(value);
    }
    let context_window = match context {
        None => native,
        Some(value) => u32::try_from(value)
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(|| invalid("invalid Ollama model context window"))?
            .min(native),
    };
    let max_tokens = match output {
        None | Some(-1) | Some(-2) => context_window,
        Some(value) => u32::try_from(value)
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(|| invalid("invalid Ollama model output limit"))?
            .min(context_window),
    };
    Ok((context_window, max_tokens))
}

fn message_limit() -> Result<MessageLimit> {
    MessageLimit::from_env().map_err(|_| invalid("invalid Ollama host message budget"))
}

async fn read_response(mut response: reqwest::Response, limit: MessageLimit) -> Result<Value> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| invalid("invalid Ollama response"))?
    {
        check!(
            bytes.len().saturating_add(chunk.len()) as u64 <= limit.bytes(),
            "invalid Ollama response: host message budget exceeded"
        );
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).map_err(|_| invalid("invalid Ollama response"))
}

impl InferenceBackend for OllamaProvider {
    fn list_models(&self) -> BoxFuture<'_, Vec<magicmtn_sdk::plugin::DiscoveredModel>> {
        Box::pin(async move {
            use magicmtn_sdk::plugin::{DiscoveredModel, InferenceModel};
            let limit = message_limit()?;
            let response = self
                .client
                .get(self.base_url.join("api/tags")?)
                .timeout(Duration::from_secs(10))
                .send()
                .await
                .map_err(|_| {
                    failure(
                        "connection_failed",
                        "Could not list local Ollama models",
                        "Check the local Ollama listener and refresh the model catalog.",
                        None,
                    )
                })?;
            check!(
                response.status().is_success(),
                "invalid Ollama model catalog response"
            );
            let value = read_response(response, limit).await?;
            let entries = value["models"]
                .as_array()
                .ok_or_else(|| invalid("invalid Ollama model catalog entries"))?;
            check!(entries.len() <= 4096, "invalid Ollama model catalog size");
            let mut models = Vec::new();
            for entry in entries {
                let id = entry["name"]
                    .as_str()
                    .ok_or_else(|| invalid("invalid Ollama model identity"))?;
                if id.ends_with(":cloud") {
                    continue;
                }
                check!(
                    !id.is_empty() && id.len() <= 512 && !id.chars().any(char::is_control),
                    "invalid Ollama model identity"
                );
                let details = self.post("api/show", json!({"model":id})).await?;
                let capabilities = details["capabilities"]
                    .as_array()
                    .ok_or_else(|| invalid("invalid Ollama model capabilities"))?;
                if !capabilities.iter().any(|c| c == "completion")
                    || !capabilities.iter().any(|c| c == "tools")
                {
                    continue;
                }
                let (context_window, max_tokens) = model_limits(&details)?;
                models.push(DiscoveredModel {
                    model: InferenceModel {
                        id: id.into(),
                        name: id.into(),
                        context_window,
                        max_tokens,
                    },
                    deployment_required: false,
                });
            }
            Ok(models)
        })
    }

    fn infer<'a>(&'a self, request: &'a InferenceRequest) -> BoxFuture<'a, InferenceResponse> {
        Box::pin(async move {
            self.infer_inner(request).await.map_err(|error| {
            if error.downcast_ref::<ProviderFailure>().is_some() { error } else { invalid("Invalid Ollama chat input; check message roles, tool calls, and JSON arguments") }
        })
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatInput {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Vec<Value>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ChatMessage {
    role: ChatRole,
    content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

// Keep Ollama's native wire format behind the shared chat contract.
fn ollama_messages(messages: Vec<ChatMessage>) -> Result<Vec<Value>> {
    messages
        .into_iter()
        .map(|message| {
            let mut value = serde_json::to_value(message)?;
            if value["role"] == "tool" {
                if let Some(name) = value.get("name").cloned() {
                    value["tool_name"] = name;
                }
                value.as_object_mut().unwrap().remove("name");
                value.as_object_mut().unwrap().remove("tool_call_id");
            }
            if let Some(calls) = value.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls {
                    if let Some(encoded) = call["function"]["arguments"].as_str() {
                        call["function"]["arguments"] = serde_json::from_str(encoded)?;
                    }
                    call.as_object_mut()
                        .ok_or_else(|| invalid("tool call required"))?
                        .remove("id");
                    call.as_object_mut().unwrap().remove("type");
                }
            }
            Ok(value)
        })
        .collect()
}

#[derive(Deserialize)]
struct ChatResult {
    model: String,
    message: ChatResultMessage,
    done: bool,
    #[serde(flatten)]
    usage: std::collections::BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct ChatResultMessage {
    role: String,
    content: String,
    #[serde(default)]
    tool_calls: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddingInput {
    texts: Vec<String>,
}

#[derive(Deserialize)]
struct EmbeddingResult {
    model: String,
    embeddings: Vec<Vec<f32>>,
}

#[cfg(test)]
mod tests {
    use axum::{Router, extract::Json, routing::post};
    use serde_json::{Value, json};
    use tokio::net::TcpListener;

    use super::*;
    use magicmtn_sdk::inference::ModelConfiguration;

    fn request(model: &str, task: &str, input: Value) -> InferenceRequest {
        InferenceRequest {
            model: ModelConfiguration {
                model: model.into(),
                provider: Some("ollama".into()),
                version: None,
                parameters: Value::Null,
            },
            task: task.into(),
            input,
        }
    }

    fn chat_fixture() -> Router {
        Router::new().route(
            "/api/show",
            post(|| async { Json(json!({"model_info":{"fixture.context_length":8192}})) }),
        )
    }

    #[test]
    fn model_limits_follow_metadata_and_explicit_settings() {
        for (parameters, expected) in [
            ("", (131072, 131072)),
            ("num_ctx 32768\nnum_predict 16384", (32768, 16384)),
            ("num_ctx 262144\nnum_predict -1", (131072, 131072)),
            ("num_ctx 8192\nnum_predict -2", (8192, 8192)),
            ("num_predict 2048", (131072, 2048)),
        ] {
            let details = json!({"model_info":{"general.architecture":"fixture","fixture.context_length":131072,"other.context_length":1024},"parameters":parameters});
            assert_eq!(model_limits(&details).unwrap(), expected);
        }
        for details in [
            json!({}),
            json!({"model_info":{"fixture.context_length":0}}),
            json!({"model_info":{"fixture.context_length":4294967296_u64}}),
            json!({"model_info":{"fixture.context_length":8192,"other.context_length":16384}}),
            json!({"model_info":{"general.architecture":"missing","fixture.context_length":8192}}),
            json!({"model_info":{"fixture.context_length":8192},"parameters":"num_ctx 0"}),
            json!({"model_info":{"fixture.context_length":8192},"parameters":"num_predict 0"}),
            json!({"model_info":{"fixture.context_length":8192},"parameters":"num_ctx invalid"}),
            json!({"model_info":{"fixture.context_length":8192},"parameters":"num_ctx 4096\nnum_ctx 8192"}),
        ] {
            assert!(model_limits(&details).is_err(), "{details}");
        }
    }

    #[tokio::test]
    async fn catalog_lists_installed_tool_models_without_loading_them() {
        use axum::{
            Json, Router,
            routing::{get, post},
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let root = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let app=Router::new().route("/api/tags",get(||async {Json(json!({"models":[{"name":"fixture:tools"},{"name":"fixture:embedding"},{"name":"fixture:cloud"}]}))}))
            .route("/api/show",post(|Json(body):Json<Value>|async move {
                let capabilities=if body["model"]=="fixture:tools" {json!(["completion","tools"])} else {json!(["embedding"])};
                Json(json!({"capabilities":capabilities,"model_info":{"fixture.context_length":8192}}))
            }));
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let models = OllamaProvider::new(root)
            .unwrap()
            .list_models()
            .await
            .unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].model.id, "fixture:tools");
        assert!(!models[0].deployment_required);
        assert_eq!(models[0].model.context_window, 8192);
        assert_eq!(models[0].model.max_tokens, 8192);
        task.abort();
    }

    #[test]
    fn constructor_preserves_local_endpoint_policy() {
        for endpoint in [
            "http://127.0.0.1:11434/",
            "http://127.0.0.2:1234/",
            "http://localhost:11434/",
            "http://[::1]:11434/",
        ] {
            assert!(OllamaProvider::new(Url::parse(endpoint).unwrap()).is_ok());
        }
        for endpoint in [
            "http://192.0.2.1:11434/",
            "http://example.com/",
            "https://localhost/",
            "http://user:password@localhost/",
            "http://localhost/api/",
            "http://localhost/?model=test",
        ] {
            assert!(
                OllamaProvider::new(Url::parse(endpoint).unwrap()).is_err(),
                "accepted {endpoint}"
            );
        }
    }

    #[tokio::test]
    async fn rejects_unsupported_requests_before_contacting_ollama() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let provider = OllamaProvider::new(
            Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap(),
        )
        .unwrap();
        let app = Router::new().fallback(|| async { axum::http::StatusCode::IM_A_TEAPOT });
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let valid = request(
            "chat-model",
            "chat",
            json!({"messages":[{"role":"user","content":"Hello"}]}),
        );
        let mut cases = Vec::new();
        for (model, error) in [
            ("  ", "model name is required"),
            ("model:cloud", "cloud models are not supported"),
        ] {
            let mut invalid = valid.clone();
            invalid.model.model = model.into();
            cases.push((invalid, error));
        }
        let mut invalid = valid.clone();
        invalid.model.provider = Some("another-provider".into());
        cases.push((invalid, "model provider must be ollama"));
        let mut invalid = valid.clone();
        invalid.model.version = Some("v1".into());
        cases.push((invalid, "put the model version in the Ollama model name"));
        for parameters in [
            json!({"temperature": 1}),
            json!({"temperature": 0, "seed": 1}),
        ] {
            let mut invalid = valid.clone();
            invalid.model.parameters = parameters;
            cases.push((invalid, "unsupported Ollama inference parameters"));
        }
        cases.push((
            request("chat-model", "chat", json!({"messages":[]})),
            "chat needs at least one message",
        ));
        cases.push((
            request("embed-model", "embedding", json!({"texts":[]})),
            "embedding needs at least one text",
        ));
        let mut invalid = request("embed-model", "embedding", json!({"texts":["Hello"]}));
        invalid.model.parameters = json!({"temperature": 0});
        cases.push((invalid, "unsupported Ollama inference parameters"));
        for (invalid, expected) in cases {
            let error = provider.infer(&invalid).await.unwrap_err().to_string();
            assert!(
                error.contains(expected),
                "expected {expected:?}, got {error:?}"
            );
        }
        server.abort();
    }

    #[tokio::test]
    async fn rejects_failed_or_invalid_ollama_responses() {
        let chat = json!({"model":"chat-model","done":true,
            "message":{"role":"assistant","content":"Hello"}});
        let mut incomplete = chat.clone();
        incomplete["done"] = json!(false);
        let mut wrong_role = chat.clone();
        wrong_role["message"]["role"] = json!("user");
        let mut bad_name = chat.clone();
        bad_name["message"]["tool_calls"] = json!([{"function":{"name":"","arguments":{}}}]);
        let mut bad_arguments = chat;
        bad_arguments["message"]["tool_calls"] =
            json!([{"function":{"name":"tool","arguments":"{}"}}]);
        for (task, status, response, expected) in [
            ("chat", 500, json!({"error":"failed"}), "Ollama rejected"),
            ("chat", 200, json!({}), "invalid Ollama chat result"),
            ("chat", 200, incomplete, "result is incomplete"),
            ("chat", 200, wrong_role, "did not return an assistant"),
            ("chat", 200, bad_name, "malformed Ollama tool name"),
            (
                "chat",
                200,
                bad_arguments,
                "malformed Ollama tool arguments",
            ),
            (
                "embedding",
                200,
                json!({"model":"embed-model","embeddings":[]}),
                "wrong number of embeddings",
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let provider = OllamaProvider::new(
                Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap(),
            )
            .unwrap();
            let app = chat_fixture().fallback(move || async move {
                (
                    axum::http::StatusCode::from_u16(status).unwrap(),
                    Json(response),
                )
            });
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let input = if task == "chat" {
                json!({"messages":[{"role":"user","content":"Hello"}]})
            } else {
                json!({"texts":["Hello"]})
            };
            let error = provider
                .infer(&request("model", task, input))
                .await
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(expected),
                "expected {expected:?}, got {error:?}"
            );
            server.abort();
        }
    }

    #[tokio::test]
    async fn maps_chat_and_embeddings_without_changing_task_shapes() {
        let app = chat_fixture()
            .route(
                "/api/chat",
                post(|Json(body): Json<Value>| async move {
                    assert_eq!(body["model"], "chat-model");
                    assert_eq!(body["messages"][0]["content"], "Hello");
                    assert_eq!(body["stream"], false);
                    assert_eq!(body["options"], json!({"num_ctx":8192,"num_predict":8192}));
                    Json(json!({"model":"chat-model","done":true,
                    "message":{"role":"assistant","content":"Hi"}}))
                }),
            )
            .route(
                "/api/embed",
                post(|Json(body): Json<Value>| async move {
                    assert_eq!(body["model"], "embed-model");
                    assert_eq!(body["input"], json!(["first", "second"]));
                    assert_eq!(body["truncate"], false);
                    Json(json!({"model":"embed-model","embeddings":[[0.1,0.2],[0.3,0.4]]}))
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let provider = OllamaProvider::new(base_url).unwrap();

        let chat = provider
            .infer(&request(
                "chat-model",
                "chat",
                json!({
                    "messages":[{"role":"user","content":"Hello"}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(
            chat.output,
            json!({"message":{"role":"assistant","content":"Hi","tool_calls":[]},"usage":{}})
        );

        let embedding = provider
            .infer(&request(
                "embed-model",
                "embedding",
                json!({
                    "texts":["first", "second"]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(embedding.output["vectors"].as_array().unwrap().len(), 2);

        let unsupported = provider
            .infer(&request("chat-model", "decision", json!({})))
            .await;
        assert!(
            unsupported
                .unwrap_err()
                .to_string()
                .contains("does not support")
        );
        server.abort();
    }

    #[tokio::test]
    async fn shared_tool_ids_and_encoded_arguments_map_back_to_ollama() {
        let app = chat_fixture().route("/api/chat", post(|Json(body): Json<Value>| async move {
            let messages = &body["messages"];
            assert!(messages[0].get("tool_calls").is_none());
            assert_eq!(messages[1]["tool_calls"][0]["function"]["arguments"], json!({"program":"echo","args":["a\\b","雪"]}));
            assert!(messages[1]["tool_calls"][0].get("id").is_none());
            assert_eq!(messages[2]["tool_name"], "run_command");
            assert!(messages[2].get("tool_call_id").is_none());
            Json(json!({"model":"chat-model","done":true,"message":{"role":"assistant","content":"Done"}}))
        }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let provider = OllamaProvider::new(
            Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap(),
        )
        .unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let args = serde_json::to_string(&json!({"program":"echo","args":["a\\b","雪"]})).unwrap();
        let response = provider.infer(&request("chat-model","chat",json!({"messages":[
            {"role":"user","content":"echo"},
            {"role":"assistant","content":"","tool_calls":[{"id":"call_test","type":"function","function":{"name":"run_command","arguments":args}}]},
            {"role":"tool","tool_call_id":"call_test","name":"run_command","content":"done"}]
        }))).await.unwrap();
        assert_eq!(response.output["message"]["content"], "Done");
        server.abort();
    }

    #[tokio::test]
    async fn maps_tool_call_and_result_message() {
        let app = chat_fixture().route(
            "/api/chat",
            post(|Json(body): Json<Value>| async move {
                assert_eq!(body["messages"][1]["role"], "tool");
                assert_eq!(body["messages"][1]["tool_name"], "run_command");
                assert_eq!(
                    body["options"],
                    json!({"temperature": 0,"num_ctx":8192,"num_predict":8192})
                );
                assert_eq!(body["think"], true);
                Json(
                    json!({"model":"qwen3:0.6b","done":true,"prompt_eval_count":42,
                    "message":{"role":"assistant","content":"","tool_calls":[{
                        "function":{"name":"run_command","arguments":{"program":"pwd","args":[]}}
                    }]}}),
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let provider = OllamaProvider::new(base_url).unwrap();
        let mut input = request(
            "qwen3:0.6b",
            "chat",
            json!({
                "messages":[{"role":"user","content":"pwd"},{"role":"tool","tool_name":"run_command","content":"/tmp"}],
                "tools":[]
            }),
        );
        input.model.parameters = json!({"temperature": 0});
        let result = provider.infer(&input).await.unwrap();
        assert_eq!(
            result.output["message"]["tool_calls"][0]["function"]["name"],
            "run_command"
        );
        assert_eq!(result.output["usage"]["prompt_eval_count"], 42);
        server.abort();
    }
}
