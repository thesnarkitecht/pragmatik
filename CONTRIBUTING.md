# Contributing to Pragmatik

## Add a model

The CLI discovers model adapters through the Python entry-point group `pragmatik.models`. A provider chooses a short alias and exports a `hexa.adapters.ModelAdapter` instance. The CLI uses its model ID for discovery and chat. Local serving and deployment are optional hooks. Installing an adapter makes its alias available to `pragmatik models`. Each hook owns its model's weights, conversion and distributed runtime. [Adapter interface](hexa/adapters.py)

For an existing OpenAI-compatible server, a small package can register a client-only adapter.

```python
# example_adapter.py
from hexa.adapters import ModelAdapter

adapter = ModelAdapter("example/target", port=8300, context=65536)
```

```toml
# Add to the adapter package's pyproject.toml
[project.entry-points."pragmatik.models"]
example = "example_adapter:adapter"
```

To host a new architecture, supply `serve(run)`. The hook receives a resolved hostfile, HTTP port, context budget, and optional coordinator port. It should stay in the foreground and exit on failure. A `deploy(hostfile, checkout)` hook stages worker artifacts. Advertise optional draft widths only after target verification works. The HTTP server should expose its exact model ID at `/v1/models`, accept chat requests at `/v1/chat/completions` and terminate a streaming response with `[DONE]`. [Model conversion skill](skills/pragmatik-model-port/SKILL.md)

## Verify a change

On Apple Silicon, install the serving extras and build the native decoder before testing. Use Python 3.12 and a Rust toolchain.

```sh
python -m pip install -e '.[ergo,ernie]'
PYO3_PYTHON="$(command -v python)" scripts/ergo/build-native.sh
cargo test --locked --manifest-path native/ergo_decode/Cargo.toml
cargo test --locked --manifest-path native/ergo_bench/Cargo.toml
python -m unittest discover -s tests -p 'test_ergo*.py'
python -m unittest discover -s tests -p 'test_ernie*.py'
python -m unittest discover -s tests -p 'test_cli.py'
```

For a kernel change, compare against the same checkpoint, tokenizer, prompt, generation settings and cache state. Report time to first text, decode tokens per second, and full HTTP time. State what the output check covers. Run four and six physical ranks when claiming support for both. Record synthetic prompts and the returned text or its digest. Keep credentials, local hostfiles, device identifiers, user prompts and model weights outside pull requests.

## Build a distribution

```sh
python -m pip wheel --no-deps -w dist .
python -m zipfile -l dist/pragmatik-*.whl
```

The wheel contains the API servers, model adapters, kernels and worker build sources. Build and exercise it from a clean environment outside the checkout to catch source-only imports. For a change to the Ergo worker, compare the wheel's contents with `MODULES` and `DEPENDENCIES` in its attestation manifest. [Worker manifest](scripts/ergo/revision.py)
