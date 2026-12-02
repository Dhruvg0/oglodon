# `oglodon verify`: behavioural verification of any causal language model

`oglodon.validation` compares Oglodon against an independent float64 reference, so it needs to know Oglodon's internals.
`oglodon.verify` is the model-agnostic counterpart: it needs only a function from token ids to logits, and checks
**properties a correct causal LM must have**. This is metamorphic testing: you cannot know the right logits, but
you can know how they must *relate* when you change the input in a controlled way.

## The contract

A model is "a causal LM" if `model(input_ids)` with `input_ids` of shape `(B, T)` returns logits `(B, T, V)`, as a
tensor, an object with `.logits`, a dict with `"logits"`, or a tuple whose first item is the logits. The adapter
(`CausalLMAdapter`) reads the `forward` signature to learn whether the model also takes `attention_mask`,
`position_ids`, `labels`, and `use_cache` / `past_key_values`. Checks that need a capability the model lacks are
reported **skipped**, never passed.

## Checks

| name | invariant |
|---|---|
| structure.shape_and_vocab | `(B, T, V)`, `V` equals the declared vocabulary, finite for ids `0` and `V-1` and length-1 input |
| structure.determinism | two eval passes are identical |
| structure.state_dict_roundtrip | loading the state dict into a re-initialised copy reproduces the logits |
| structure.max_length | finite logits at the model's maximum length |
| causality.future_independence | logits before position *t* do not change when token *t* changes; logits from *t* on **do** change (otherwise the test would pass vacuously and the check fails) |
| causality.prefix_consistency | logits of a prefix are the head of the logits of the full sequence |
| causality.padding_invariance | left padding with a mask and mask-derived positions leaves real-token logits unchanged |
| causality.mask_is_used | the contents of masked-out slots have no effect |
| batching.sample_independence | row *i* of a batch equals row *i* run alone |
| batching.order_independence | permuting the batch permutes the logits |
| cache.single_token_steps | prefill + one-token cached steps equal the full forward |
| cache.chunked_steps | prefill + multi-token cached chunks equal the full forward (tests the cache offset in the mask) |
| numerics.float64_consistency | a float64 copy agrees with native precision |
| numerics.bfloat16_sanity | bfloat16 copy is finite and within 25% of the logit scale (WARNING beyond that) |
| numerics.large_activation_stability | 3x-scaled weights still give finite logits |
| gradients.finite_and_flowing | finite gradients; tensors with none/zero gradient are listed as a WARNING |
| gradients.finite_difference | autograd equals central finite differences in float64 on up to 8 parameter tensors |
| gradients.loss_convention | the model's own loss equals shifted next-token cross-entropy; unshifted loss is reported as a failure |

## Why two weight sets

Each check runs on the weights as given and on a stress copy whose matrices are redrawn from `N(0, 0.2)`
(1-D parameters such as norm gains are kept). With the usual 0.02 initialisation attention is almost uniform and
a leaking mask moves logits by less than a tolerance. The stress copy makes the bug loud. It says nothing about
trained behaviour and the report labels which weights each message refers to.

## Reading the results

* `fail`: an invariant is broken, or the check crashed.
* `warning`: suspicious, not provably wrong (dead parameters, fragile bfloat16).
* `skipped` / `unsupported`: not run (missing capability / environment cannot run it). Never counted as passed.
* `report.passed` means no failure and at least one pass; `report.complete` means nothing was skipped.

## Share the result: HTML report and badge

```bash
oglodon verify --hf HuggingFaceTB/SmolLM2-135M --html report.html --badge verify.svg
```

`--html` writes one self-contained page (no scripts, no network requests, all text escaped) with every check, the
likely causes and the run details. `--badge` writes a small SVG, `oglodon verify | 18/18 pass`. It is green only when
nothing failed, something passed and nothing was skipped; otherwise it is orange (`warning` or skipped checks) or red
(`N fail`). The badge states the counts of one run; it is not a certificate that the model is correct.

## Use it in your tests and CI

For your own model, one line inside a test is enough:

```python
from oglodon.verify import assert_causal_lm_ok


def test_my_model_is_a_correct_causal_lm():
    assert_causal_lm_ok(MyModel())  # raises AssertionError listing every failed check
```

By default only failed checks raise. `assert_causal_lm_ok(model, strict=True)` also raises on warnings and on skipped
or unsupported checks, so nothing can go untested without you noticing. It returns the report, and extra keyword
arguments go to `verify_causal_lm`. In GitHub Actions it is just a pytest run:

```yaml
- run: pip install oglodon-transformer pytest
- run: pytest tests/test_model_correctness.py
```

## Likely causes: what the failures probably mean

A failed check says which property broke. `oglodon verify` (and `assert_causal_lm_ok`) then adds a short block of **likely
causes**, for example a failed future-independence check becomes "the causal mask is missing, or off by one
(`j <= i + 1`)". The same function is available from Python:

```python
from oglodon.verify import diagnose, format_diagnoses, verify_causal_lm

report = verify_causal_lm(MyModel())
print(format_diagnoses(diagnose(report)))
```

How to read it:

* It is a **hint, not a proof**. Each entry lists the checks it is based on, and a different bug can produce the same
  pattern. It never changes a check's status.
* It reports a root cause once. A model that sees the future also disagrees with its own cache, so only the leak is
  named. A model that is non-deterministic (for example dropout left on in eval mode) fails almost everything, so only that
  is named, with a note to fix it and run again.
* A check that crashed is not used as evidence, and passed, skipped and unsupported checks are never explained.
* With `--cross-check`, a logit mismatch between two implementations with identical weights gets a checklist of the
  conventions that usually differ: RoPE pairing, grouped-query grouping, attention scale, RoPE base, norm epsilon,
  activation and biases. If only the large random weights expose the difference, that is called out, because it is typical
  of attention-scale and RoPE mistakes.

Every one of the 11 behavioural bugs in the bug zoo below is named with the right cause and no other. The 4 convention bugs
produce no hint from `verify` alone, because it cannot see them.

## The bug zoo: what `verify` catches and what it cannot

`oglodon.verify.zoo` contains `ZooLM`, a small RoPE + GQA + KV-cache language model that is not an Oglodon model, with 15
well-known implementation bugs you can switch on one at a time (`ZooLM("off_by_one_leak")`). Run the whole set:

```bash
python -m oglodon.verify.zoo --out zoo.json
```

For each bug it reports whether `verify` **caught** it (a failed check), only **flagged** it (a warning) or **missed** it,
and whether a **reference comparison** (the same weights through a clean implementation) would have caught it. Result with
seed 0 (identical for seeds 0 to 7):

| kind | bugs | `verify` alone | reference comparison |
|---|---|---|---|
| behavioural (11) | future leak, off-by-one leak, padding mask ignored, batch mixing, unshifted loss, cache in wrong order, no position offset with cache, dropout in eval, wrong backward, `-inf` mask giving NaN, detached embeddings | 10 caught, 1 flagged (detached embeddings: a warning, not a failure) | 4 of 11 |
| convention (4) | RoPE half-split pairing, wrong GQA grouping, missing attention scale, wrong RoPE base | **0 caught** | 4 of 4 |

The correct model (control) passes every check. Read the table as the honest limit of behavioural testing: `verify` finds
bugs that break a property every causal LM must have, and cannot see a mistake that still gives a self-consistent model.
Those need a reference implementation, which is what `oglodon verify --cross-check` and `oglodon validate` provide. The zoo
is a small, hand-picked set of bugs, not a survey of all bugs: do not read "10 of 11" as a general detection rate.

## Limits (be aware)

* Invariants are necessary, not sufficient: a model can satisfy all of them and still be wrong (for example a
  consistent but incorrect attention scale). Two things close that gap: `oglodon.validation` (independent float64
  reference, Oglodon models) and `verify_conversion` / `oglodon verify --cross-check` (a second implementation with identical
  weights; Hugging Face Llama, Mistral and Qwen2 are supported through `oglodon.convert.from_hf_llama`). A wrong RoPE
  re-ordering or a wrong softmax scale is caught by the cross-check (see `tests/test_convert_equivalence.py`).
* Trained, not downloaded: the tests also verify models trained for a few hundred steps in the test run (loss must
  fall by more than 1 nat), because trained weights behave differently from random ones. One pretrained
  checkpoint was run: `HuggingFaceTB/SmolLM2-135M` (see [Interoperability](interoperability.md)); no other.
* Padding invariance needs both `attention_mask` and `position_ids`; models that derive positions inside
  `generate()` only are reported skipped for that check.
* The finite-difference check tries three step sizes because many libraries compute part of their maths (for
  example the softmax) in float32 even for float64 models; the report says when the result is limited by that.
* Tested on CPU only, on Oglodon, a from-scratch PyTorch model, and Hugging Face GPT-2, Llama, Mistral, Qwen2, Gemma, Phi,
  GPT-NeoX, OPT, Falcon, Bloom and Mixtral with random weights. One pretrained checkpoint (SmolLM2-135M, CPU, float32) was run, and
  `verify` on an Oglodon model was run on CUDA. Other pretrained checkpoints, Mamba/state-space and encoder-decoder models,
  and `verify` on a non-Oglodon model on CUDA were not run. Bloom (ALiBi, no `position_ids`) skips the padding check; Mixtral's
  float64 checks are `unsupported` where its expert kernels reject float64.
