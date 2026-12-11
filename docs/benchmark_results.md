# Oglodon — Benchmark Results

This document records measured training, inference, attention, quantization and model-verification results for Oglodon. The experiments evaluate implementation correctness and engineering trade-offs; they do not establish superiority over other Transformer libraries.

**Report updated:** 11 December 2026  
**Training checkpoint:** `run1`  
**Oglodon version recorded in training report:** `0.4.1`

## 1. Results at a glance

| Experiment | Result | Scope |
| --- | ---: | --- |
| Training throughput | 8,347 tokens/s | 824,448-parameter model, CPU |
| Training tokens processed | 1,024,000 | 500 optimizer steps |
| Final validation perplexity | 78.907 | Sherlock Holmes validation split |
| Inference throughput | 456.12 tokens/s | Same small checkpoint, CPU, batch 1 |
| KV-cache inference speedup | Up to 1.81× | Cached vs. uncached, 96-token prompt |
| GQA cache reduction | 75% | Relative to 8-head MHA |
| MQA cache reduction | 87.5% | Relative to 8-head MHA |
| Attention generation latency reduction | Up to 39.6% | MQA vs. MHA, 512-token prompt; see methodology caveat |
| INT8 weight file reduction | Approximately 62.1% | Per-channel, `run1` |
| INT8 top-1 agreement | 99.6% | Per-channel, evaluation text |
| SmolLM2-135M verification | 23/23 checks passed | FP32 pretrained-model verification |
| SmolLM2-135M pretrained logit difference | 4.96 × 10⁻⁵ | Reported equivalence check |

These results come from distinct experiments and model configurations. In particular, the throughput measurements on `run1` should not be interpreted as throughput for SmolLM2 or Qwen.

## 2. Environment and methodology

| Property | Recorded value |
| --- | --- |
| Operating system (training and verification) | Windows 11, build 26300 |
| Python (training and verification) | 3.13.9 |
| PyTorch (training and inference) | 2.15.0+cpu |
| NumPy (training) | 2.3.5 |
| Safetensors (training) | 0.8.0 |
| Device | CPU for training, attention, inference and pretrained verification |
| CPU threads (inference) | 8 |
| CPU model / installed RAM | Not recorded in the supplied results |
| Training precision | FP32 |
| Pretrained verification precision | FP32 unless otherwise stated |

The training and pretrained verification sections are sourced from the repository reports. The attention, quantization and cached inference tables are transcribed from the subsequent local benchmark terminal outputs. Timing results are machine-dependent and have not been independently replicated.

## 3. Training a language model from scratch

### Configuration

The `run1` checkpoint was trained on `my_texts/sherlock.txt` using Oglodon's byte-level BPE tokenizer and decoder-only Transformer.

| Parameter | Value |
| --- | ---: |
| Model parameters | 824,448 |
| Corpus tokens | 233,719 |
| Vocabulary size | 1,024 |
| Hidden size | 128 |
| Intermediate size | 344 |
| Transformer layers | 4 |
| Query heads | 8 |
| Key/value heads | 2 |
| Context length | 128 |
| Batch size | 16 |
| Gradient accumulation | 1 |
| Optimizer steps | 500 |
| Peak learning rate | 0.001 |
| Learning-rate schedule | Cosine |
| Validation fraction | 5% |
| Seed | 0 |
| Attention implementation | Eager |
| Precision | FP32 |

### Results

| Metric | Value |
| --- | ---: |
| Training tokens processed | 1,024,000 |
| Reported training duration | 122.686 s |
| Reported training throughput | 8,346.51 tokens/s |
| Final training loss | 3.51325 |
| Final validation loss | 4.36827 |
| Final validation perplexity | 78.9073 |
| Uniform-distribution perplexity baseline | 1,024 |
| Local verification report | 18/18 passed |

Training tokens processed counts repeated token positions, not unique corpus tokens. Validation perplexity is specific to this corpus and tokenizer; it is not directly comparable with perplexity from another tokenizer or dataset.

### Validation trajectory

| Step | Validation perplexity |
| ---: | ---: |
| 50 | 294.253 |
| 100 | 161.954 |
| 150 | 126.934 |
| 200 | 109.906 |
| 250 | 96.807 |
| 300 | 91.484 |
| 350 | 85.992 |
| 400 | 82.381 |
| 450 | 80.953 |
| 500 | 78.907 |

Validation perplexity decreased by approximately 73.2% between steps 50 and 500. This demonstrates learning on the selected corpus, not general-purpose language-model quality.

## 4. Pretrained model verification

The pretrained verification run was recorded on 6 December 2026. Oglodon was compared with Hugging Face model implementations in FP32 on CPU.

| Model | Passed | Failed | Unsupported | Pretrained logit difference | Stress-weight logit difference | Loss difference | Greedy check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SmolLM2-135M | 23 | 0 | 0 | 4.96e-5 | 8.69e-5 | 5.49e-6 | Pass |
| SmolLM2-360M | 18 | 0 | 5 | 3.60e-5 | 1.01e-4 | 3.68e-6 | Pass |
| Qwen2.5-0.5B | 16 | 2 | 5 | 6.14e-4 | 7.50e-3 | 7.41e-5 | Pass |

The greedy-output checks passed for all three models on the tested inputs. Unsupported checks are not counted as successful checks.

Qwen2.5-0.5B failed `causality.prefix_consistency` and `causality.padding_invariance` in FP32. A separate FP64 run (`qwen64.html`) passed four selected causality checks. This suggests precision sensitivity may contribute to the FP32 failures, but does not establish their root cause or convert the original run into a full pass.

Sources: `verified_models.md`, `verified_models.json`, `qwen.html`, `qwen64.html`.

## 5. Attention architecture comparison

### Setup

Three randomly initialized architectures were compared with the same hidden dimension (256), six layers, eight query heads, vocabulary size 1,000, batch size 4, and requested generation length 32. The KV-head counts were 8 (MHA), 2 (GQA) and 1 (MQA). The context limit was set to prompt length plus 32. The script uses seed 0 and synthetic token IDs.

The implementation performs one forward warm-up, takes the median of 10 forward timings and the median of 5 generation timings when `--repeats 10` is supplied. Generation time includes prefill and is divided by the requested number of new tokens. Actual emitted-token counts were not recorded, and the script does not explicitly disable EOS stopping. Consequently, the reported `gen ms/tok` is a nominal generation timing metric, not independently validated decode-only latency or aggregate batch throughput.

### Parameter counts

| Architecture | KV heads | Parameters | Reduction vs. MHA |
| --- | ---: | ---: | ---: |
| MHA | 8 | 5,002,496 | — |
| GQA | 2 | 4,412,672 | 11.79% |
| MQA | 1 | 4,314,368 | 13.76% |

### Forward and generation timings

| Prompt tokens | Architecture | Forward median (ms) | Reported generation (ms/requested token) | Reduction vs. MHA generation metric |
| ---: | --- | ---: | ---: | ---: |
| 128 | MHA | 34.15 | 8.862 | — |
| 128 | GQA | 35.20 | 7.723 | 12.85% |
| 128 | MQA | 31.78 | 8.324 | 6.07% |
| 512 | MHA | 256.71 | 21.326 | — |
| 512 | GQA | 250.17 | 14.632 | 31.39% |
| 512 | MQA | 224.93 | 12.878 | 39.61% |
| 1024 | MHA | 980.97 | 56.600 | — |
| 1024 | GQA | 912.06 | 42.975 | 24.07% |
| 1024 | MQA | 949.44 | 44.743 | 20.95% |

The largest observed reduction in the reported generation metric was 39.6% (MQA at 512 prompt tokens). Rankings vary by context length; these measurements do not establish a universally faster attention architecture.

### KV-cache storage

| Prompt tokens | MHA (bytes) | GQA (bytes) | MQA (bytes) |
| ---: | ---: | ---: | ---: |
| 128 | 6,291,456 | 1,572,864 | 786,432 |
| 512 | 25,165,824 | 6,291,456 | 3,145,728 |
| 1024 | 50,331,648 | 12,582,912 | 6,291,456 |

All nine measured cache sizes matched the analytic estimates exactly. For a dense, uncompressed cache, the estimator is:

```text
cache_bytes = 2 × layers × batch × kv_heads × sequence_length × head_dim × bytes_per_element
```

Here, `head_dim = 256 / 8 = 32` and the estimator uses four bytes per element (FP32). At 1,024 prompt tokens, cache storage is 48 MiB for MHA, 12 MiB for GQA, and 6 MiB for MQA. GQA reduces cache storage by 75%; MQA reduces it by 87.5%. These are cache tensor sizes, not total process memory. Peak CPU RAM was not measured, and peak GPU memory was reported as `n/a`.

Randomly initialized models are appropriate for architecture timing and storage comparisons, but this experiment does not evaluate relative language-model quality.

## 6. Cached vs. uncached inference

### Setup

This experiment used the trained 824,448-parameter `run1` model, batch size 1, synthetic input tokens, seed 42, greedy decoding, 32 generated tokens, three warm-up runs and ten measured repetitions for each condition. EOS stopping was disabled. Input lengths were restricted to 96 or fewer tokens to remain within the model's 128-token context limit.

Timing used streaming generation and `time.perf_counter()`. Throughput was calculated as generated tokens divided by median end-to-end generation time, including prefill. TTFT was measured from generation start to the first yielded token. The reported output-equivalence flag compares the first measured continuation from each condition for each prompt.

### Results

| Prompt tokens | Cached tokens/s | Uncached tokens/s | Speedup | Cached TTFT (ms) | Uncached TTFT (ms) | Identical output |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 403.41 | 350.57 | 1.15× | 3.12 | 2.90 | Yes |
| 32 | 456.12 | 320.51 | 1.42× | 3.30 | 3.18 | Yes |
| 64 | 442.47 | 273.28 | 1.62× | 3.63 | 3.64 | Yes |
| 96 | 446.91 | 246.74 | 1.81× | 4.15 | 4.07 | Yes |

Cached generation reached 456.12 tokens/s at a 32-token prompt. At 96 tokens, the observed 1.81× speedup corresponds to approximately 44.8% lower end-to-end latency. All four tested cached/uncached continuation pairs were identical. TTFT remained similar because both paths must process the initial prompt.

The experiment covers one synthetic prompt per length, not a broad correctness or latency distribution across real-world requests. Timings include Python streaming overhead and do not include text tokenization or network overhead. No GPU memory measurement was available.

## 7. INT8 weight-only quantization

The trained `run1` checkpoint was quantized using per-channel and group-wise INT8 weight-only quantization. Each configuration quantized 28 linear layers and was evaluated against the same FP32 reference using `validation.txt`, a separate text excerpt prepared from Project Gutenberg's Frankenstein. The exact evaluation file and its hash should be retained for reproducibility; they were not included in the original repository snapshot.

| Metric | FP32 | INT8 per-channel | INT8 group 8 | INT8 group 4 |
| --- | ---: | ---: | ---: | ---: |
| Weight file size (decimal MB) | 3.30 | 1.25 | 1.57 | 1.92 |
| Approx. weight file reduction | — | 62.1% | 52.4% | 41.8% |
| Perplexity | 129.319 | 129.128 | 129.506 | 129.423 |
| Relative perplexity change | — | -0.15% | +0.14% | +0.08% |
| Top-1 agreement with FP32 | — | 99.6% | 99.7% | 99.7% |
| Mean KL divergence (nats) | — | 0.00003 | 0.00001 | 0.00001 |

Size reductions are approximate because they are calculated from rounded terminal file sizes; the JSON reports retain exact byte counts. The per-channel configuration provides the smallest weight file (approximately 2.64× compression relative to FP32), while smaller groups provide slightly higher top-1 agreement and lower reported KL divergence at the expense of extra scale storage.

The small decrease in perplexity for per-channel INT8 does not establish improved model quality. All configurations show small measured deviations on this particular evaluation text. These results concern serialized weight size and prediction agreement, not runtime RAM, VRAM or INT8 kernel speed. Oglodon's weight-only implementation dequantizes weights during forward execution, so an inference speedup cannot be inferred from storage savings.

Group sizes must divide every quantized layer's input width. For this checkpoint the widths are 128 and 344; their greatest common divisor is 8. Group sizes 8 and 4 are therefore supported, whereas 16 and 32 are not.

## 8. Reproduction

Run the following from the repository root in the Oglodon Python environment. Use the same repository revision, checkpoint, evaluation input and software versions for comparable results.

### Install and train

```bash
pip install -e ".[dev]"
oglodon train my_texts/sherlock.txt --out run1-reproduced --tokenizer bpe --vocab-size 1024 --val-fraction 0.05 --block-size 128 --hidden-size 128 --layers 4 --heads 8 --kv-heads 2 --steps 500 --batch-size 16 --grad-accum 1 --lr 0.001 --weight-decay 0.1 --seed 0 --precision fp32 --device cpu
```

This command reconstructs the recorded training settings; it has not been independently rerun for this document. Use a new output directory to avoid overwriting the original checkpoint.

### Pretrained verification

```bash
python scripts/verified_models.py --models HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B --dtype float32 --device cpu --out verified_models_reproduced
```

The verifier requires its Hugging Face dependencies and model weights. The original Qwen failure can produce a nonzero exit status even when reports are saved.

### Attention comparison

```bash
python benchmarks/run_comparison.py --hidden 256 --layers 6 --heads 8 --seq 128 --batch 4 --repeats 10
python benchmarks/run_comparison.py --hidden 256 --layers 6 --heads 8 --seq 512 --batch 4 --repeats 10
python benchmarks/run_comparison.py --hidden 256 --layers 6 --heads 8 --seq 1024 --batch 4 --repeats 10
```

### Inference comparison

```bash
python benchmarks/run_inference.py
```

The subsequently added inference script writes `benchmarks/results/inference.json` with environment information, per-condition summaries and raw timing samples.

### Quantization

Use the original `validation.txt` when available. The following PowerShell commands reconstruct the evaluation excerpt from the same public-domain source, subject to upstream file changes:

```powershell
Invoke-WebRequest -Uri "https://www.gutenberg.org/files/84/84-0.txt" -OutFile validation_full.txt
python -c "from pathlib import Path; p=Path('validation_full.txt'); Path('validation.txt').write_text(p.read_text(encoding='utf-8-sig')[10000:30000], encoding='utf-8')"
```

```bash
oglodon quantize run1 --out run1-int8 --text validation.txt
oglodon quantize run1 --out run1-int8-g8 --group-size 8 --text validation.txt
oglodon quantize run1 --out run1-int8-g4 --group-size 4 --text validation.txt
```

Each output checkpoint directory contains `quantization_report.json` with exact file byte counts and evaluation metrics.

## 9. Evidence and artifacts

Existing artifacts in the reviewed repository snapshot:

- [Training report](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/training_report.json)
- [Training settings](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/train_settings.json)
- [Model configuration](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/config.json)
- [Local verification report](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/run1_verification.html)
- [Pretrained verification summary](verified-models.md)
- [Pretrained verification JSON](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/verified_models.json)
- [Qwen FP32 report](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/qwen.html) and [FP64 follow-up](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/results/qwen64.html)
- [Attention benchmark runner](https://github.com/Dhruvg0/oglodon/blob/main/benchmarks/run_comparison.py)
- [Attention benchmark implementation](https://github.com/Dhruvg0/oglodon/blob/main/src/oglodon/benchmarks/compare.py)

Artifacts generated in the subsequent local runs (retain and commit or attach them before publishing; their presence in the current Git repository has not been verified):

| Artifact | Path |
| --- | --- |
| Inference benchmark script | `benchmarks/run_inference.py` |
| Inference report | `benchmarks/results/inference.json` |
| Per-channel quantization report | `run1-int8/quantization_report.json` |
| Group-8 quantization report | `run1-int8-g8/quantization_report.json` |
| Group-4 quantization report | `run1-int8-g4/quantization_report.json` |
| Evaluation text | `validation.txt` |
| Attention benchmark terminal logs | Save the original outputs under `benchmarks/results/` |

Preserve reports, environment metadata, input hashes and the tested Git commit. Large checkpoints need not be committed if they can be reconstructed or distributed separately.

## 10. Limitations and future work

- The performance results are CPU-only and do not establish GPU throughput or peak VRAM behavior.
- Training and cached inference use a small model and short context; extrapolating these results to production-scale models is inappropriate.
- Attention timing lacks generation warm-up, emitted-token counts and raw samples; rerun with fixed output length and separate prefill/decode measurements.
- Attention cache reductions are architectural storage comparisons, not measured end-to-end memory reductions.
- Quantization measures file size and prediction agreement on one text excerpt, not broad task accuracy, runtime memory or speed.
- Pretrained verification includes unsupported checks and two unresolved FP32 Qwen failures.
- No controlled throughput comparison against Hugging Face, GPU memory benchmark or systematic verifier bug-injection experiment has been completed in the reported results.
- Future runs should record exact CPU/GPU model, RAM, software versions, thread settings, commit hash, input hashes, raw timing samples and variability across independent runs.

## Conclusion

The reported experiments demonstrate an operational end-to-end training pipeline, numerical agreement with selected pretrained Hugging Face models, measurable KV-cache generation benefits, exact agreement between measured and theoretical attention-cache sizes, and substantial INT8 weight-file compression with limited prediction changes on the tested text. Further controlled benchmarking is required to characterize larger models, GPU execution and comparative framework performance.
