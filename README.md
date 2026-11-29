# LocalAI Scout

**Know what your computer can actually run.**

LocalAI Scout is an open-source, cross-platform project for understanding local AI workload requirements and making practical hardware decisions. It aims to cover language models, image generation, speech, embeddings, and vision—not just LLM parameter counts.

> Early development: hardware detection and a transparent first-pass LLM memory estimator are implemented. The model catalog, AMD/Intel adapters, workload-specific estimators, measured performance database, and upgrade advisor are not implemented yet.

## Why this exists

Choosing a local AI model is not as simple as comparing parameter count with GPU VRAM. Memory use depends on the exact artifact and quantization, context length, KV-cache layout, runtime buffers, and CPU/GPU placement. Scout is being designed to show its assumptions, sources, confidence, and unknowns instead of presenting guesses as facts.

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

Install and run:

```bash
python -m pip install -e ".[dev]"
scout scan
scout scan --json
scout scan --output hardware.json
```

## Estimate an LLM memory budget

Provide model and attention architecture details. This estimates weights, a GQA-aware KV cache, a configurable runtime-overhead allowance, and a safety reserve.

```bash
scout estimate --parameters 7 --bits 4 --context 4096 --layers 32 --kv-heads 8 --head-dim 128
```

This is a planning estimate, not a guarantee that a specific runtime will load the model. It does not predict tokens/second, output quality, or power consumption.

## Current support

| Capability | Status |
|---|---|
| CPU, RAM, OS discovery | Implemented |
| NVIDIA VRAM via `nvidia-smi` | Implemented when the utility is installed |
| AMD / Intel GPU adapters | Planned |
| Apple Silicon unified-memory adapter | Planned |
| Transparent LLM memory estimate | Implemented, first-pass |
| Artifact-level model catalog | Schema direction only; catalog intentionally empty |
| Image / speech / embedding / VLM estimators | Planned |
| Real-world benchmark collection | Planned |
| Hardware upgrade advisor | Planned |
| Desktop application | Planned |

## Design principles

- **Local-first:** hardware scans run locally; no telemetry or upload.
- **Read-only by default:** no drivers, runtimes, or models are installed or modified.
- **Explainable:** show the calculation, assumptions, provenance, and unknowns.
- **No fake precision:** memory fit is not a speed benchmark.
- **Cross-platform:** unsupported hardware should be reported as unknown, not silently guessed.
- **Source-backed catalog:** model artifacts need source URLs, verification dates, and license metadata before they can drive recommendations.

## Development

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
```

## Roadmap

1. Stabilize hardware profile schema and add Windows/Linux/macOS CI.
2. Add AMD, Intel, and Apple Silicon detection with explicit confidence levels.
3. Define a sourced artifact catalog (GGUF, safetensors, diffusion checkpoints, speech models, embedding models).
4. Implement task-specific estimators and explainable fit classifications.
5. Build upgrade comparisons: RAM vs VRAM vs GPU vs storage, with costs supplied by the user.
6. Add opt-in, privacy-preserving benchmark submissions with reproducible metadata.
7. Build a desktop UI on the same engine.

## Contributing

Issues and pull requests are welcome. Please include hardware, OS, driver/runtime versions, model artifact identifiers, context/batch settings, and reproducible measurements when reporting compatibility or performance. Never include personal data or API keys in reports.

## License

MIT. See [LICENSE](LICENSE).
