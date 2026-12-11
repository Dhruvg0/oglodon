# Oglodon

**Build. Train. Understand. Verify.**

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-yellow)](https://github.com/Dhruvg0/oglodon/blob/main/LICENSE)
[![Tests](https://github.com/Dhruvg0/oglodon/actions/workflows/tests.yml/badge.svg)](https://github.com/Dhruvg0/oglodon/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/oglodon-transformer)](https://pypi.org/project/oglodon-transformer/)

A lightweight PyTorch framework for developing, training and **behaviourally verifying decoder-only Transformers**. From raw text to a trained checkpoint, Oglodon exposes the model architecture, training pipeline, generation mechanics and numerical checks in one library.

A model can train successfully while its implementation is wrong. Future-token leakage, padding-dependent predictions and inconsistent KV caching are examples of errors that ordinary loss curves may not reveal. Oglodon's verification engine tests these behaviours directly on supported causal language models, including custom PyTorch modules, Hugging Face models and Oglodon checkpoints.

**[Quickstart](#quickstart) · [Verification](#verification) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Documentation](#documentation)**

> **Alpha software.** Intended for learning, controlled experiments and small-scale research. Not a production inference engine or a replacement for large-scale training frameworks.

## Benchmarks

Measured results from local CPU experiments and pretrained-model verification.

| Experiment | Result | Scope |
| --- | ---: | --- |
| Training throughput | 8,347 tokens/s | 824K-parameter model, CPU |
| Generation throughput | 456.12 tokens/s | Same model, CPU, batch 1 |
| KV-cache speedup | Up to 1.81× | Cached vs. uncached generation |
| GQA / MQA cache savings | 75% / 87.5% | Relative to 8-head MHA |
| Generation latency reduction | Up to 39.6% | MQA vs. MHA, 512-token prompt |
| INT8 weight-file reduction | 62.1% | Per-channel, 3.30 → 1.25 MB |
| INT8 next-token top-1 agreement | 99.6% | Evaluation text, 824K model |
| SmolLM2-135M verification | 23/23 passed | FP32, CPU |
| Pretrained logit difference | 4.96e-5 | SmolLM2-135M equivalence check |

### KV-cache scaling

At batch size 4, six layers, hidden dimension 256 and eight query heads, measured cache storage agrees exactly with the analytical formula for all nine tested configurations.

| Prompt length | MHA (8 KV heads) | GQA (2 KV heads) | MQA (1 KV head) |
| ---: | ---: | ---: | ---: |
| 128 | 6 MiB | 1.5 MiB | 0.75 MiB |
| 512 | 24 MiB | 6 MiB | 3 MiB |
| 1024 | 48 MiB | 12 MiB | 6 MiB |

These results come from distinct experimental configurations. Throughput on the 824K model does not represent throughput on pretrained models. The attention generation timing includes prefill; weight-file savings do not imply runtime memory or latency savings. No cross-framework speed superiority is claimed.

**[Full benchmark report →](docs/benchmark_results.md)** — configurations, methodology, raw-result references, reproduction commands and limitations.

## Quickstart

### Installation

```bash
pip install oglodon-transformer
```

Python 3.11+ and PyTorch 2.2+. Optional extras: `[hf]` for Hugging Face integration, `[viz]` for plots, `[yaml]` for YAML configs and `[dev]` for tests and linters.

```bash
pip install "oglodon-transformer[hf]"
```

For development from a clone:

```bash
git clone https://github.com/Dhruvg0/oglodon.git
cd oglodon
pip install -e ".[dev]"
```

### Train, generate and evaluate

Place `.txt` or `.md` files in `my_texts/`, then run:

```bash
oglodon train my_texts/ --out run1 --steps 500
oglodon generate run1 --prompt "Once upon a time" --seed 1
oglodon eval run1 --text my_texts/some_file.txt
oglodon verify --checkpoint run1
```

Replace `some_file.txt` with a real evaluation file; prefer held-out text for meaningful evaluation. Training builds a tokenizer and saves a checkpoint and report. A small model trained for minutes learns local patterns, not fluent language.

## Architecture

### End-to-end model lifecycle

```mermaid
flowchart TD
    subgraph BUILD["01 · Build and train"]
        A["Raw text"] --> B["Byte-level BPE tokenizer"]
        B --> C["Tokenized dataset"]
        C --> D["Transformer training"]
        D --> E["Model checkpoint"]
        D --> R["Training report"]
    end
    subgraph USE["02 · Evaluate and deploy artifacts"]
        E --> F["Streaming generation"]
        E --> G["Evaluation / perplexity"]
        E --> H["INT8 weight-only copy"]
        E --> I["Hugging Face export"]
    end
    subgraph VERIFY["03 · Check model behaviour"]
        E --> J["Verification engine"]
        K["Hugging Face model"] --> J
        L["Custom PyTorch causal LM"] --> J
        J --> M["Pass / fail / unsupported report"]
    end
    classDef core fill:#214c78,stroke:#78a9d6,color:#fff
    classDef check fill:#17685e,stroke:#69b9aa,color:#fff
    class E,D core
    class J,M check
```

### Decoder-only Transformer

The diagram shows the pre-normalized residual block. Attention, position handling, normalization and feed-forward variants are configurable.

```mermaid
flowchart TD
    T["Input token IDs"] --> EMB["Token embedding"]
    EMB --> X["Hidden states"]
    subgraph BLOCK["Decoder block × N"]
        X --> N1["RMSNorm / LayerNorm"]
        N1 --> Q["Q, K, V projections"]
        Q --> P["Position handling: RoPE / ALiBi / learned"]
        P --> A["Causal attention: MHA / GQA / MQA"]
        K["KV cache — generation"] <--> A
        A --> O["Output projection"]
        X --> ADD1((+))
        O --> ADD1
        ADD1 --> N2["RMSNorm / LayerNorm"]
        N2 --> FF["Feed-forward: SwiGLU / GeGLU / GELU / ReLU²"]
        FF --> ADD2((+))
        ADD1 --> ADD2
    end
    ADD2 --> N3["Final normalization"]
    N3 --> LM["Language-model head"]
    LM --> LOG["Vocabulary logits"]
    classDef core fill:#214c78,stroke:#78a9d6,color:#fff
    classDef cache fill:#17685e,stroke:#69b9aa,color:#fff
    class A,FF,LM core
    class K cache
```

Position handling is schematic: learned position embeddings are applied at the input, RoPE operates on queries and keys, and ALiBi biases attention scores.

## Verification

### Test a model independently of its training loss

```bash
oglodon verify --checkpoint run1
oglodon verify --hf HuggingFaceTB/SmolLM2-135M --cross-check --dtype float32
```

```mermaid
flowchart TD
    A["Oglodon / Hugging Face / custom causal LM"] --> B["Verification interface"]
    B --> C["Controlled input and numerical probes"]
    C --> D["Causality and padding"]
    C --> E["Cache and batching consistency"]
    C --> F["Numerics and gradients"]
    C --> G["Cross-framework equivalence — optional"]
    D --> H["Compare against expected invariants and tolerances"]
    E --> H
    F --> H
    G --> H
    H --> I["Passed"]
    H --> J["Failed — diagnostics"]
    H --> K["Skipped / unsupported"]
    classDef pass fill:#17685e,stroke:#69b9aa,color:#fff
    classDef fail fill:#8c3540,stroke:#db8993,color:#fff
    classDef skip fill:#555b66,stroke:#a4a9b3,color:#fff
    class I pass
    class J fail
    class K skip
```

| Check | Example failure it targets |
| --- | --- |
| Causality | Predictions change when future tokens change |
| Padding and batching | Padded or batched inputs disagree with individual inputs |
| KV cache | Cached decoding disagrees with a full forward pass |
| Numerics | Non-finite values or excessive precision drift |
| Gradients | Finite differences disagree with autograd, or parameters have dead gradients |
| Cross-check | Logits disagree between Oglodon and its Hugging Face counterpart |

Use the verification API in a test or CI pipeline (replace `MyModel` with your compatible model):

```python
from oglodon.verify import assert_causal_lm_ok

assert_causal_lm_ok(MyModel())
```

Unsupported and skipped checks are never counted as passed. Verification tests selected behaviours, not all possible model errors. See the [bug zoo](docs/verify.md#the-bug-zoo-what-verify-catches-and-what-it-cannot) for coverage and limitations.

### Pretrained-model results

| Model (FP32, CPU) | Passed | Failed | Unsupported | Pretrained logit difference | Greedy check |
| --- | ---: | ---: | ---: | ---: | --- |
| SmolLM2-135M | 23 | 0 | 0 | 4.96e-5 | Pass |
| SmolLM2-360M | 18 | 0 | 5 | 3.60e-5 | Pass |
| Qwen2.5-0.5B | 16 | 2 | 5 | 6.14e-4 | Pass |

Qwen failed prefix consistency and padding invariance in FP32. Four selected causality checks passed in a separate FP64 run, suggesting possible precision sensitivity without establishing its cause. The original failures remain recorded.

See [verified model results](verified_models.md) and the [benchmark report](docs/benchmark_results.md).

## What has been tested

| Tested | Not yet established |
| --- | --- |
| CPU test suite on Linux (Python 3.11–3.13) and Windows | macOS |
| Test suite, validation, verification and FP16/BF16 steps on Tesla T4 | Multi-GPU, other GPU architectures, FlashAttention kernels |
| Pretrained verification on SmolLM2-135M, SmolLM2-360M and Qwen2.5-0.5B | Broad model-family coverage or universal correctness |
| INT8 weight-only quantization on small trained models | Large-model or GPU quantization performance |
| Hugging Face export logit agreement around 1e-6 in tested configuration | Gemma, Phi, Mixtral converters, FSDP, 4-bit quantization |
| CPU attention and cached-inference benchmarks | GPU performance scaling and cross-framework throughput comparison |

See [limitations](docs/limitations.md) and [performance and scaling](docs/performance-and-scaling.md).

## Command reference

| Command | What it does |
|---|---|
| `oglodon train` | Text files to tokenizer, trained model and report. Exact `--resume`, data-parallel under `torchrun` |
| `oglodon generate` | Streams text: temperature, top-k, top-p, min-p, repetition penalty, stop strings, KV cache |
| `oglodon eval` | Perplexity, multiple-choice accuracy, generation sanity checks, saved as JSON |
| `oglodon verify` | Behaviour checks on supported causal LMs; `--cross-check` compares against a Hugging Face model |
| `oglodon validate` | Compares an Oglodon model with an independent float64 reference implementation |
| `oglodon compare` | Trains variants on identical data and seeds and writes reproducible comparison reports |
| `oglodon quantize` | Int8 weight-only copy of a checkpoint with a measured accuracy drift |
| `oglodon info` | Versions and whether CUDA is available |

Architecture options: MHA, GQA or MQA attention, RoPE, learned or ALiBi positions, RMSNorm or LayerNorm, SwiGLU,
GeGLU, GELU or ReLU² feed-forward, sliding window, qkv bias. Export to Llama, Mistral or Qwen2 format for
Hugging Face with `export_hf(model, "hf_dir")`.

## Documentation

| Topic | Guides |
| --- | --- |
| Getting started | [Quickstart](docs/getting-started.md) · [CLI reference](docs/cli.md) |
| Model development | [Architecture](docs/architecture.md) · [Configuration](docs/configuration.md) · [Python reference](docs/reference.md) |
| Training | [Training](docs/training.md) · [Data and tokenization](docs/data-and-tokenization.md) |
| Inference | [Generation](docs/generation.md) · [Evaluation](docs/evaluation.md) |
| Correctness | [Verification](docs/verify.md) · [Validation](docs/validation.md) · [Verified models](verified_models.md) |
| Optimization | [Quantization](docs/quantization.md) · [Performance and scaling](docs/performance-and-scaling.md) |
| Research | [Experiments](docs/experiments.md) · [Benchmark results](docs/benchmark_results.md) |
| Integration | [Hugging Face interoperability](docs/interoperability.md) · [Examples](examples/) |
| Support | [Troubleshooting](docs/troubleshooting.md) · [Limitations](docs/limitations.md) |

## Contributing and license

Contributions, reproducible bug reports, verification cases and documentation improvements are welcome. See the [contribution guide](docs/contributing.md).

Released under the [MIT license](LICENSE).

Oglodon is an independent project. It is not affiliated with, endorsed by or derived from NVIDIA or any hardware vendor.
