use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::{
    Json, Router,
    routing::{get, post},
};
use magicmtn_provider_ollama::OllamaProvider;
use magicmtn_sdk::plugin::{
    Outcome, PROTOCOL_VERSION, ProviderFailure, Response, Value as RpcValue,
    rpc::{MAX_MESSAGE_BYTES_ENV, MessageLimit},
};
use magicmtn_sdk::{InferenceBackend, InferenceRequest, inference::ModelConfiguration};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use url::Url;

#[test]
fn host_message_budgets() {
    for (case, budget) in [
        ("default", None),
        ("large", Some("2097152")),
        ("small", Some("4096")),
        ("invalid", Some("invalid")),
    ] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "message_budget_child",
                "--ignored",
                "--nocapture",
            ])
            .env("OLLAMA_TEST_BUDGET_CASE", case)
            .env_remove(MAX_MESSAGE_BYTES_ENV);
        if let Some(budget) = budget {
            command.env(MAX_MESSAGE_BYTES_ENV, budget);
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{case}: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[tokio::test]
#[ignore = "run by host_message_budgets with isolated process environment"]
async fn message_budget_child() {
    let case = std::env::var("OLLAMA_TEST_BUDGET_CASE").unwrap();
    let large = "雪\\\"\n".repeat(150_000);
    for large_tags in [true, false] {
        let count = Arc::new(AtomicUsize::new(0));
        let observed = count.clone();
        let tags = json!({"models":[{"name":"fixture:tools"}], "padding": if large_tags { large.clone() } else { String::new() }});
        let details = json!({"capabilities":["completion","tools"],"model_info":{"fixture.context_length":32768},"parameters":"num_ctx 16384\nnum_predict 8192", "padding": if large_tags { String::new() } else { large.clone() }});
        let expected_history = large.clone();
        let chat = json!({"model":"fixture:tools","done":true,"message":{"role":"assistant","content":large}});
        let embedding = json!({"model":"fixture:tools","embeddings":[vec![0.5; 300_000]]});
        let app = Router::new()
            .route("/api/tags", get(move || async move { Json(tags) }))
            .route("/api/show", post(move || async move { Json(details) }))
            .route(
                "/api/chat",
                post(move |Json(body): Json<Value>| async move {
                    assert_eq!(body["messages"][0]["content"], expected_history);
                    assert_eq!(body["options"], json!({"num_ctx":16384,"num_predict":8192}));
                    Json(chat)
                }),
            )
            .route("/api/embed", post(move || async move { Json(embedding) }))
            .layer(axum::middleware::from_fn(
                move |request, next: axum::middleware::Next| {
                    observed.fetch_add(1, Ordering::SeqCst);
                    async move { next.run(request).await }
                },
            ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let provider = OllamaProvider::new(
            Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap(),
        )
        .unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let models = provider.list_models().await;
        if case == "small" || case == "invalid" {
            assert!(models.is_err());
        } else {
            let models = models.unwrap();
            assert_eq!(models[0].model.context_window, 16384);
            assert_eq!(models[0].model.max_tokens, 8192);
        }
        for (task, input) in [
            (
                "chat",
                json!({"messages":[{"role":"user","content":large}]}),
            ),
            ("embedding", json!({"texts":["Hello"]})),
        ] {
            let request = InferenceRequest {
                model: ModelConfiguration {
                    model: "fixture:tools".into(),
                    provider: Some("ollama".into()),
                    version: None,
                    parameters: Value::Null,
                },
                task: task.into(),
                input,
            };
            let result = provider.infer(&request).await;
            if case == "small" || case == "invalid" {
                let error = result.unwrap_err();
                let failure = error.downcast_ref::<ProviderFailure>().unwrap();
                assert!(!failure.error.retryable);
                assert!(failure.error.message.contains("budget"));
                assert!(!failure.error.message.contains('雪'));
            } else {
                let result = result.unwrap();
                let mut frame = Vec::new();
                let envelope = Response {
                    id: 1,
                    protocol_version: PROTOCOL_VERSION,
                    provider: "ollama".into(),
                    outcome: Outcome::Ok(RpcValue::Inference(result)),
                };
                let limit = MessageLimit::from_env().unwrap();
                limit.write_frame(&mut frame, &envelope).unwrap();
                let decoded = limit.read_frame(&mut frame.as_slice()).unwrap().unwrap();
                let decoded: Response = serde_json::from_slice(&decoded).unwrap();
                let Outcome::Ok(RpcValue::Inference(result)) = decoded.outcome else {
                    panic!("inference response");
                };
                assert!(frame.len() > 1024 * 1024);
                if task == "chat" {
                    assert_eq!(result.output["message"]["content"], large);
                } else {
                    assert_eq!(
                        result.output["vectors"][0].as_array().unwrap().len(),
                        300_000
                    );
                }
            }
        }
        assert_eq!(
            count.load(Ordering::SeqCst),
            match case.as_str() {
                "invalid" => 0,
                "small" => 4,
                _ => 5,
            }
        );
        server.abort();
    }
}
