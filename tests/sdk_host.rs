#![cfg(feature = "plugin")]

use magicmtn_provider_framework::host::{Client, Registry};
use magicmtn_provider_ollama::{VERSION, capabilities};
use magicmtn_sdk::{
    InferenceRequest,
    inference::ModelConfiguration,
    plugin::{Operation, ProviderError, ProviderFailure, ProviderManifest, Value},
};
use serde_json::json;
use std::{collections::BTreeMap, path::Path, time::Duration};

fn check_manifest(manifest: &ProviderManifest) {
    assert_eq!(manifest.provider_version, VERSION);
    assert!(manifest.credential.is_none());
    assert_eq!(manifest.capabilities, capabilities());
    assert_eq!(manifest.capabilities.inference_tasks, ["chat", "embedding"]);
    assert!(manifest.capabilities.setup.is_none());
    assert!(manifest.capabilities.inference_models.is_empty());
    assert!(
        manifest
            .capabilities
            .inference_deployment_operations
            .is_empty()
    );
}

fn invalid_inference() -> Operation {
    Operation::Infer {
        request: InferenceRequest {
            model: ModelConfiguration {
                model: "model:cloud".into(),
                provider: Some("ollama".into()),
                version: None,
                parameters: json!({}),
            },
            task: "chat".into(),
            input: json!({"messages":[{"role":"user","content":"private prompt"}]}),
        },
    }
}

#[tokio::test]
async fn current_sdk_discovers_without_ollama_and_keeps_process_after_errors() {
    let client = Client::start(
        Path::new(env!("CARGO_BIN_EXE_magicmtn-provider-ollama")),
        "ollama",
    )
    .await
    .unwrap();
    check_manifest(&client.manifest);
    let error = client
        .call(invalid_inference(), Duration::from_secs(2))
        .await
        .unwrap_err();
    let error = error.downcast_ref::<ProviderError>().unwrap();
    assert!(error.message.contains("cloud models"));
    assert!(!error.retryable);
    let error = client
        .call(
            Operation::ProviderConfigure {
                options: BTreeMap::new(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "provider does not support this operation"
    );
    let Value::Description(manifest) = client
        .call(Operation::Describe, Duration::from_secs(2))
        .await
        .unwrap()
    else {
        panic!("missing manifest")
    };
    check_manifest(&manifest);
    client.shutdown().await;
}

#[tokio::test]
#[ignore = "requires ./package.sh to build the native release archive"]
async fn maintainer_archive_installs_and_dispatches_with_current_sdk() {
    let root = tempfile::tempdir().unwrap();
    let registry = Registry::new(root.path().to_path_buf()).unwrap();
    let archive = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "dist/ollama-{VERSION}-{}-{}.tar.gz",
        std::env::consts::OS,
        std::env::consts::ARCH,
    ));
    let installed = registry
        .install(&std::fs::read(archive).unwrap())
        .await
        .unwrap();
    assert_eq!(installed.package.name, "ollama");
    assert_eq!(installed.package.version, VERSION);
    assert_eq!(installed.package.protocol_version, 5);
    check_manifest(&installed.manifest);
    let pin = installed.pin();
    let error = registry
        .call(
            &pin,
            "archive-test",
            invalid_inference(),
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
    assert_eq!(
        error
            .downcast_ref::<ProviderFailure>()
            .unwrap()
            .diagnostics
            .reason,
        "invalid_request"
    );
    let Value::Description(manifest) = registry
        .call(
            &pin,
            "archive-test",
            Operation::Describe,
            Duration::from_secs(2),
        )
        .await
        .unwrap()
    else {
        panic!("missing manifest")
    };
    check_manifest(&manifest);
    registry
        .call(
            &pin,
            "archive-test",
            Operation::Shutdown,
            Duration::from_secs(2),
        )
        .await
        .unwrap();
}

#[test]
fn local_protocol_five_reports_safe_details_and_preserves_dispatch() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new(env!("CARGO_BIN_EXE_magicmtn-provider-ollama"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for (i, operation) in [
        Operation::Describe,
        invalid_inference(),
        Operation::Describe,
        Operation::Shutdown,
    ]
    .into_iter()
    .enumerate()
    {
        serde_json::to_writer(
            &mut input,
            &magicmtn_sdk::plugin::Request {
                id: i as u64 + 1,
                protocol_version: 5,
                provider: "ollama".into(),
                operation,
            },
        )
        .unwrap();
        input.write_all(b"\n").unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains("private prompt"));
    let responses: Vec<magicmtn_sdk::plugin::Response> = text
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let magicmtn_sdk::plugin::Outcome::Failure(failure) = &responses[1].outcome else {
        panic!("missing diagnostics")
    };
    assert_eq!(failure.diagnostics.reason, "invalid_request");
    failure.validate().unwrap();
    assert!(matches!(
        responses[2].outcome,
        magicmtn_sdk::plugin::Outcome::Ok(_)
    ));
}
