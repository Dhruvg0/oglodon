# Verified models

A model is listed here only when `oglodon verify --hf <model> --cross-check` was actually run on it, and the row says
when, where and at which precision. Nothing is extrapolated: a model that is not in the table has **not been run**.

| Model | Architecture | Status | Result |
|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M` | Llama | cross-checked, float32, CPU, 14 Nov 2026, transformers 5.22 | all 23 checks pass (18 behaviour + 5 equivalence); logits differ by at most 7.6e-5 (weights as downloaded) and 1.0e-4 (large random weights); next-token loss differs by 2.8e-8; the 10-token cached greedy continuations are identical |
| `HuggingFaceTB/SmolLM2-360M` | Llama | not run yet | |
| `Qwen/Qwen2.5-0.5B` | Qwen2 | not run yet | |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Llama | not run yet | |

One model is a demonstration, not a survey. Only float32 on CPU is covered by the row above; other precisions and GPUs are
untested for it. An earlier bfloat16 run of the same model passed only within a loose tolerance (see
[Interoperability](interoperability.md)).

## Adding a row

The script runs the same cross-check as the command line for each model and writes a table from the JSON reports. A model
that cannot be downloaded, converted or run gets a "not run" row with the reason.

```bash
pip install "oglodon-transformer[hf]"
python scripts/verified_models.py --out verified_models
python scripts/verified_models.py --models Qwen/Qwen2.5-0.5B --device cuda --dtype float32
```

The script is in the repository (`scripts/verified_models.py`), not in the pip package. A free Colab GPU is enough for
models up to about 1B parameters. Copy the rows you get into the table above together with the date and the machine, and
keep float32 for the comparison: in bfloat16 two correct implementations can legitimately disagree near ties, and the
greedy check then reports `skipped`.

## What a row means

* **All checks pass** means the 18 behaviour checks hold and the Oglodon re-implementation reproduces the Hugging Face
  logits, loss and greedy output for that checkpoint at that precision.
* It does **not** mean the model is good, safe or unchanged by training, and it says nothing about other checkpoints of the
  same architecture, other sizes, other precisions or other hardware.
