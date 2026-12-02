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

Register models in MagicMtn with provider `ollama` and the full Ollama model name, including its tag. Put the tag in the model name rather than the separate model version field. Choose a model with tool-call support for agents that execute tools, and an embedding model for embedding requests.

Supported behavior:

- Non-streaming chat, including tool calls and tool results.
- Batched text embeddings, without automatic truncation.
- Default model parameters, or exactly `{"temperature": 0}` for chat.

Use models downloaded to your local Ollama server. Requests have a five-minute HTTP timeout.

If inference fails, check that Ollama is reachable from the provider's host, the exact model name appears in `ollama list`, and the model supports the requested task.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development, the Rust library API, and packaging.

## License

[Apache License 2.0](LICENSE).
