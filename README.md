# LocalAI Scout

**Know what your computer can actually run.**

LocalAI Scout is an open-source, cross-platform hardware intelligence and local AI workload planning toolkit. It is designed to help people understand what their computers can run across language models, image generation, speech, embeddings, and vision workloads.

> **Development status:** early foundation. Current capabilities include CPU/RAM/OS discovery, NVIDIA detection through `nvidia-smi`, Linux DRM sysfs GPU inventory, Windows CIM display-adapter inventory, Apple Silicon GPU identification, runtime executable discovery, and a transparent first-pass LLM memory estimator. AMD/Intel/Apple detection depends on platform support and may not expose every memory metric.

## Why LocalAI Scout?

A model's parameter count is not a compatibility verdict. Actual memory use depends on the model artifact and quantization, context length, KV-cache layout, runtime buffers, and CPU/GPU placement.

Scout aims to make those assumptions visible. It will distinguish measured facts from estimates, attach provenance to catalog data, and report unknowns instead of inventing hardware capabilities.

## Install from source

Requires Python 3.12 or newer.

```bash
git clone https://github.com/sugxrF/localai-scout.git
cd localai-scout
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install the project:

```bash
python -m pip install -e ".[dev]"
```

## Quick start

Scan your computer:

```bash
scout scan
```

Export a machine-readable report:

```bash
scout scan --json
scout scan --output hardware.json
```

Get a hardware-aware recommendation using the model's attention architecture:

```bash
scout recommend --parameters 7 --bits 4 --context 4096 --layers 32 --kv-heads 8 --head-dim 128
scout recommend --parameters 7 --bits 4 --context 4096 --layers 32 --kv-heads 8 --head-dim 128 --json
```

The recommendation distinguishes dedicated VRAM, shared GPU memory, system RAM, and Apple unified memory. It can report comfortable, tight, CPU-only, conditionally possible with offloading, or not recommended. Offloading is never treated as guaranteed.

Estimate a decoder-only LLM memory budget:

```bash
scout estimate --parameters 7 --bits 4 --context 4096 --layers 32 --kv-heads 8 --head-dim 128
```

The estimator reports approximate weights, KV cache, runtime overhead allowance, and safety reserve. The architecture values must describe the model being evaluated.

## What works today?

| Capability | Status |
|---|---|
| CPU, RAM, OS and architecture discovery | Implemented |
| NVIDIA GPU and VRAM via `nvidia-smi` | Implemented when utility and driver are available |
| Linux AMD / Intel / NVIDIA inventory via DRM sysfs | Implemented; memory metrics are driver-dependent |
| Windows display adapter inventory via CIM | Implemented; VRAM intentionally left unknown |
| Apple Silicon GPU identification | Implemented; unified memory reported as system memory capacity |
| Basic runtime executable discovery | Implemented |
| Transparent decoder-only LLM memory estimate | Implemented, first-pass |
| Explainable LLM fit / placement assessment | Implemented, first-pass |
| Artifact-level model catalog | Schema foundation; no catalog-backed recommendations yet |
| Image, speech, embedding and VLM estimators | Planned |
| Measured performance database | Planned |
| Hardware upgrade advisor | Planned |
| Desktop application | Planned |

## Estimation limitations

The current LLM estimator is a planning tool, not a promise that a model will load. It approximates weight storage from parameter count and bit width, calculates a KV-cache estimate from the supplied attention dimensions, and applies configurable allowances for runtime overhead and safety reserve.

It does **not** currently model every architecture-specific buffer, allocator behavior, all quantization formats, runtime-specific offloading, throughput, or power consumption. Quantized artifacts also include metadata and block scales, so nominal bits-per-weight is not an exact file-size calculation.

GPU memory is explicitly typed as dedicated, shared, unified, or unknown. The scanner does not treat Windows' legacy 32-bit `AdapterRAM` field as reliable VRAM, and does not claim a GPU's shared-memory maximum is dedicated memory.

## Design principles

- **Local-first:** scans run locally; no telemetry or report upload.
- **Read-only:** no drivers, runtimes, or models are installed or modified.
- **Explainable:** expose assumptions and calculation components.
- **No fake precision:** memory fit is not a speed benchmark.
- **Unknown means unknown:** unsupported devices are not guessed.
- **Source-backed catalog:** model artifacts need source URLs, identifiers, licenses, and verification dates.

## Development

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
```

GitHub Actions runs the test and lint suite on Windows, Linux, and macOS with Python 3.12 and 3.13.

## Roadmap

1. Stabilize the hardware profile schema and platform adapters.
2. Add CPU instruction-set and memory-pressure reporting.
3. Build a sourced artifact catalog for GGUF, safetensors, diffusion, speech, embedding, and vision models.
4. Expand the first-pass LLM placement engine with artifact-specific metadata and runtime-aware validation.
5. Build upgrade comparisons for RAM, VRAM, GPU, and storage.
6. Add opt-in, privacy-preserving benchmark submissions with reproducible metadata.
7. Build a desktop UI on the same core engine.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). Include OS, hardware, driver/runtime versions, exact model artifact, context and batch settings, and reproducible measurements when reporting compatibility or performance. Remove personal data and secrets from reports.

## License

MIT. See [LICENSE](LICENSE).
