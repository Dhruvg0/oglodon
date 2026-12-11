
# Verified Models

This page documents pretrained models evaluated using Oglodon's
behavioural verification and Hugging Face cross-checking framework.

Each result records the experimental environment, verification status,
numerical differences and known limitations. Models awaiting evaluation
are explicitly marked as not run.

No correctness or compatibility claims are extrapolated to untested
models, checkpoints, precisions or hardware configurations.

## Experimental Environment

| Property | Configuration |
|---|---|
| Experiment date | 2026-12-06 |
| Operating system | Windows 11 (10.0.26300-SP0) |
| Python | 3.13.9 |
| Device | CPU |
| Precision | Float32 |
| Verification checks | 23 |
| Behavioural checks | 18 |
| Cross-framework equivalence checks | 5 |
| Reference framework | Hugging Face Transformers |

## Verification Summary

| Model | Architecture | Passed | Failed | Unsupported | Status |
|---|---|---:|---:|---:|---|
| `HuggingFaceTB/SmolLM2-135M` | Llama | 23 | 0 | 0 | Passed |
| `HuggingFaceTB/SmolLM2-360M` | Llama | 18 | 0 | 5 | Passed supported checks |
| `Qwen/Qwen2.5-0.5B` | Qwen2 | 16 | 2 | 5 | Partial failure |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Llama | — | — | — | Not run |

Unsupported checks are explicitly reported and are never counted
as passed.

## Numerical Equivalence

The following measurements compare Oglodon's implementation against
the corresponding Hugging Face model.

| Model | Pretrained logit difference | Large random-weight logit difference | Loss difference | Greedy output |
|---|---:|---:|---:|---|
| SmolLM2-135M | 5.0e-5 | 8.7e-5 | 5.5e-6 | Identical |
| SmolLM2-360M | 3.6e-5 | 1.0e-4 | 3.7e-6 | Identical |
| Qwen2.5-0.5B | 6.1e-4 | 7.5e-3 | 7.4e-5 | Identical |

Logit differences represent the maximum observed absolute difference
in the corresponding equivalence test.

Greedy output agreement refers to identical 10-token cached greedy
continuations under the tested configuration. It does not establish
equivalence for arbitrary prompts, sampling strategies or generation
lengths.

## Verification Workflow

```mermaid
flowchart TD
    A["Hugging Face checkpoint"] --> B["Original HF model"]
    A --> C["Oglodon import"]

    B --> D["Shared test inputs"]
    C --> D

    D --> E["Behavioural verification"]
    D --> F["Cross-framework equivalence"]

    E --> E1["Causality"]
    E --> E2["Padding and batching"]
    E --> E3["KV-cache consistency"]
    E --> E4["Numerics and gradients"]

    F --> F1["Pretrained logits"]
    F --> F2["Random-weight stress tests"]
    F --> F3["Loss comparison"]
    F --> F4["Greedy generation"]

    E1 --> R["Verification report"]
    E2 --> R
    E3 --> R
    E4 --> R
    F1 --> R
    F2 --> R
    F3 --> R
    F4 --> R

    R --> P["Passed"]
    R --> X["Failed"]
    R --> S["Unsupported"]

    classDef model fill:#214c78,stroke:#78a9d6,color:#fff
    classDef engine fill:#17685e,stroke:#69b9aa,color:#fff
    classDef pass fill:#17685e,stroke:#69b9aa,color:#fff
    classDef fail fill:#8c3540,stroke:#db8993,color:#fff
    classDef skip fill:#555b66,stroke:#a4a9b3,color:#fff

    class B,C model
    class E,F,R engine
    class P pass
    class X fail
    class S skip
```

## Detailed Model Results

### SmolLM2-135M

**Checkpoint:** `HuggingFaceTB/SmolLM2-135M`

**Architecture:** Llama

**Result:** All 23 checks passed.

| Metric | Result |
|---|---:|
| Behavioural checks passed | 18/18 |
| Equivalence checks passed | 5/5 |
| Failed checks | 0 |
| Unsupported checks | 0 |
| Maximum pretrained logit difference | 5.0e-5 |
| Maximum random-weight logit difference | 8.7e-5 |
| Next-token loss difference | 5.5e-6 |
| Cached greedy continuation | Identical |

The Oglodon implementation reproduced the Hugging Face model's
logits, next-token loss and greedy continuation within the configured
verification tolerances.

This is the most complete pretrained-model verification result
currently recorded in the project.

### SmolLM2-360M

**Checkpoint:** `HuggingFaceTB/SmolLM2-360M`

**Architecture:** Llama

**Result:** All supported checks passed.

| Metric | Result |
|---|---:|
| Total checks | 23 |
| Passed checks | 18 |
| Failed checks | 0 |
| Unsupported checks | 5 |
| Maximum pretrained logit difference | 3.6e-5 |
| Maximum random-weight logit difference | 1.0e-4 |
| Next-token loss difference | 3.7e-6 |
| Cached greedy continuation | Identical |

The five unsupported checks require float64-based verification.
They were not executed because the model exceeds the default
250-million-parameter limit for these checks.

This result establishes agreement for the supported verification
checks, rather than complete verification across all 23 checks.

### Qwen2.5-0.5B

**Checkpoint:** `Qwen/Qwen2.5-0.5B`

**Architecture:** Qwen2

**Result:** Partial verification failure.

| Metric | Result |
|---|---:|
| Total checks | 23 |
| Passed checks | 16 |
| Failed checks | 2 |
| Unsupported checks | 5 |
| Equivalence checks passed | 5/5 |
| Maximum pretrained logit difference | 6.1e-4 |
| Maximum random-weight logit difference | 7.5e-3 |
| Next-token loss difference | 7.4e-5 |
| Cached greedy continuation | Identical |

All five cross-framework equivalence checks passed.

However, two behavioural checks exceeded their configured
float32 tolerances on the large-random-weights copy.

#### Failed checks

| Check | Observed difference | Tolerance |
|---|---:|---:|
| `causality.prefix_consistency` | 4.7e-3 | 2.2e-3 |
| `causality.padding_invariance` | 4.8e-3 | 2.4e-3 |

These failures remain part of the official float32 verification
result.

## Investigation of Qwen2.5-0.5B Failures

The available evidence suggests that the two failures arise from
float32 numerical sensitivity rather than a structural causality
violation.

The direct future-token leakage check,
`causality.future_independence`, passed with an observed
difference of exactly zero.

To investigate further, the four causality checks were repeated
using float64 precision:

```bash
oglodon verify --hf Qwen/Qwen2.5-0.5B \
    --dtype float64 --categories causality
```

All four selected causality checks passed in float64.

| Observation | Float32 | Float64 |
|---|---:|---:|
| Prefix consistency difference | 4.7e-3 | 6.5e-13 |
| Selected causality checks | 2/4 passed | 4/4 passed |

The substantial reduction in numerical difference supports the
hypothesis that the original failures are precision-sensitive.

Under the large-random-weights configuration, logits vary by
approximately 300, making the existing float32 tolerance
potentially too restrictive for this stress test.

However, the exact root cause has not been conclusively
established through controlled numerical experiments.

The float32 result therefore remains recorded as:

- 16 passed
- 2 failed
- 5 unsupported

The verification tolerance policy will be revisited through
additional experiments. Failed checks will not be reclassified
without supporting evidence.

## Reproducing the Results

Install Oglodon with Hugging Face interoperability support:

```bash
pip install "oglodon-transformer[hf]"
```

### Verify individual checkpoints

```bash
oglodon verify --hf HuggingFaceTB/SmolLM2-135M --cross-check --device cpu --dtype float32

oglodon verify --hf HuggingFaceTB/SmolLM2-360M --cross-check --device cpu --dtype float32

oglodon verify --hf Qwen/Qwen2.5-0.5B --cross-check --device cpu --dtype float32
```

### Run the automated verification suite

From a clone of the Oglodon repository:

```bash
python scripts/verified_models.py --out verified_models
```

To evaluate an individual model:

```bash
python scripts/verified_models.py --models Qwen/Qwen2.5-0.5B --device cpu --dtype float32
```

To evaluate on a CUDA device:

```bash
python scripts/verified_models.py --models Qwen/Qwen2.5-0.5B --device cuda --dtype float32
```

The script runs verification and generates machine-readable JSON
results alongside a Markdown summary.

Models that cannot be downloaded, converted or evaluated are
reported as not run, together with the corresponding reason.

The script is available in the source repository at
[`scripts/verified_models.py`](https://github.com/Dhruvg0/oglodon/blob/main/scripts/verified_models.py).
It is not included as a standalone script in the PyPI package.

## Raw Experimental Artifacts

The following artifacts provide additional evidence for the
reported verification results.

| Artifact | Description |
|---|---|
| [Verified models JSON](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/verified_models.json) | Machine-readable pretrained-model results |
| [Qwen float32 report](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/qwen.html) | Original verification report containing two failed checks |
| [Qwen float64 report](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/qwen64.html) | Follow-up causality verification |
| [Benchmark results](benchmark_results.md) | Training, inference, attention and quantization experiments |

## Understanding Verification Status

| Status | Meaning |
|---|---|
| Passed | Every configured verification check passed |
| Passed supported checks | All executable checks passed; some checks were unsupported |
| Partial failure | At least one executable check failed |
| Unsupported | A check could not be executed under the current configuration |
| Not run | No verification experiment has been completed |

A successful verification result means the tested behavioural
invariants hold and the Oglodon implementation reproduces the
reference model within the configured numerical tolerances.

It does not establish:

- General language generation quality.
- Model safety, factual accuracy or reliability.
- Correctness across all possible inputs.
- Compatibility with every checkpoint of the same architecture.
- Equivalence across untested hardware or precision settings.
- Performance superiority over Hugging Face or other frameworks.
- Production readiness.

## Experimental Limitations

The current results cover three pretrained models from two
architecture families: Llama and Qwen2.

The experiments are a small demonstration of Oglodon's
verification capabilities, not a comprehensive compatibility
survey.

Current limitations include:

- Pretrained-model equivalence is primarily evaluated in
  float32 on CPU.
- Float64-based checks are restricted by the default
  parameter-count limit.
- Larger pretrained checkpoints remain untested.
- Quantized pretrained-model equivalence is not established.
- GPU-based pretrained-model equivalence requires further testing.
- Numerical tolerance sensitivity requires additional investigation.
- Identical greedy continuations do not guarantee equivalence
  under stochastic sampling.

Lower-precision formats such as bfloat16 may produce legitimate
numerical differences between otherwise correct implementations,
particularly when candidate token logits are nearly tied.

See [Interoperability](interoperability.md) for additional
precision-related considerations.

## Planned Verification Coverage

| Model or experiment | Status |
|---|---|
| SmolLM2-135M | Completed |
| SmolLM2-360M | Completed with unsupported checks |
| Qwen2.5-0.5B | Completed with documented failures |
| Qwen2.5-0.5B float64 causality | Completed |
| TinyLlama-1.1B | Planned |
| CUDA pretrained-model equivalence | Planned |
| Float16 and bfloat16 comparisons | Planned |
| Quantized pretrained-model verification | Planned |
| Controlled bug-injection evaluation | Planned |
| Verification tolerance calibration | Planned |

## Adding New Results

Contributors can extend this page by running the verification
script on additional supported checkpoints.

Each new result should include:

1. Exact model identifier and revision, if available.
2. Experiment date and hardware configuration.
3. Python, PyTorch and Transformers versions.
4. Numerical precision and device.
5. Passed, failed and unsupported check counts.
6. Logit and loss differences.
7. Greedy continuation agreement.
8. Raw verification reports.
9. Any failures, limitations or unusual observations.

Failed experiments are equally valuable and should be preserved.

## Related Documentation

- [Verification framework](verify.md)
- [Numerical validation](validation.md)
- [Hugging Face interoperability](interoperability.md)
- [Benchmark results](benchmark_results.md)
- [Performance and scaling](performance-and-scaling.md)
- [Architecture](architecture.md)
- [Known limitations](limitations.md)

---

Oglodon is an independent, open-source project for Transformer
development, experimentation and behavioural verification.

All results on this page are specific to the documented experimental
configurations and should be interpreted within their stated limits.
