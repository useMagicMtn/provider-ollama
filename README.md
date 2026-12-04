<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.svg">
    <img src=".github/assets/logo-light.svg" alt="MagicMtn logo" width="180" height="180">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/useMagicMtn/provider-ollama" alt="Apache 2.0 license"></a>
  <a href="https://app.codecov.io/gh/useMagicMtn/provider-ollama"><img src="https://codecov.io/gh/useMagicMtn/provider-ollama/branch/main/graph/badge.svg" alt="Code coverage"></a>
</p>

<p align="center"><a href="https://magicmtn.ai/registry/ollama">View in the Provider Registry</a> &nbsp;•&nbsp; <a href="CONTRIBUTING.md">Contributing</a></p>

# Ollama provider for MagicMtn

Run chat, tool calls, and text embeddings on your own hardware with MagicMtn and Ollama. This provider translates MagicMtn's shared inference format to Ollama's native API and runs as an independently installed executable.

## Requirements

- A self-hosted MagicMtn installation and the `magic` CLI.
- Ollama running at `http://127.0.0.1:11434` on the machine running the provider, with your chosen models already downloaded.

The provider connects to Ollama at the loopback address in its own network namespace. When running the provider in a container, make Ollama available at that address inside the container.

## Install

On an Apple silicon Mac, install from the MagicMtn Registry.

```sh
magic provider install ollama
magic provider list
```

Source builds use the public SDK revision pinned in [SDK_REVISION](SDK_REVISION). To build an archive for your host, follow the [source build setup](CONTRIBUTING.md#development-setup), then package and install it.

```sh
./package.sh
magic provider install --file dist/ollama-0.1.1-macos-aarch64.tar.gz
```

Use the archive filename printed by `package.sh`. Install it on the host that runs the provider. MagicMtn manages the executable after installation. The provider uses the SDK’s credential-free protocol v1 and connects directly to your local Ollama instance.

## Use

Start Ollama if it is not already running (`ollama serve`), download the models you intend to use with `ollama pull`, and check them with `ollama list`.

MagicMtn discovers installed chat models with tool support through the provider and caches the list. After pulling or removing a model outside MagicMtn, refresh the local catalog:

```sh
magic --local pi catalog --refresh
```

SDK hosts use `InferenceBackend::list_models` or the `inference_models_list` operation. Discovery lists installed models and inspects their capabilities without loading them for inference. The catalog uses each model's native context limit, reduced by an explicit `num_ctx` setting in the model's parameters. Output budgets use an explicit `num_predict` setting when present, up to the context window; otherwise they use the context window. Missing or invalid context metadata fails discovery instead of inventing a limit.

For explicit model registrations, use provider `ollama` and the full model name, including its tag. Put the tag in the model name rather than the separate model version field. Use an embedding model for embedding requests.

Supported behavior:

- Non-streaming chat, including tool calls and tool results.
- Batched text embeddings, without automatic truncation.
- Default model parameters, or exactly `{"temperature": 0}` for chat.

Use models downloaded to your local Ollama server. Requests have a five-minute HTTP timeout.

If inference fails, check that Ollama is reachable from the provider's host, the exact model name appears in `ollama list`, and the model supports the requested task.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development, the Rust library API, and packaging.

## License

[Apache License 2.0](LICENSE).

## Context and message limits

Chat requests inspect the selected model's metadata and explicitly send the same `num_ctx` and `num_predict` values used by discovery. This avoids relying on an Ollama server default that may differ from the advertised window. Discovery never loads a model. Larger windows require more memory when inference runs; set `PARAMETER num_ctx` and, optionally, `PARAMETER num_predict` in an [Ollama Modelfile](https://docs.ollama.com/modelfile) to choose a smaller window or output budget, then refresh the catalog.

Configure serialized message budgets in your MagicMtn server's TOML file:

```toml
[defaults.transport]
max_message_bytes = 67_108_864

[provider.ollama.transport]
max_message_bytes = 134_217_728
```

This example uses 64 MiB globally and 128 MiB for Ollama. The shared SDK default is 64 MiB when no override is configured. The host passes the resolved budget to the provider for catalog, model-detail, chat, embedding, and RPC responses. Byte budgets and model token limits apply independently.
