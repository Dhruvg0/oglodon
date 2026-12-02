"""Turn a verification report into *likely causes* and things to look at.

A failed check says what property broke ("logits at position 3 changed when token 7 changed"). This module adds the
next sentence a person would say: "a token can see the future: check the causal mask". The mapping is a small, explicit
rule set. It is a **hint, not a proof**: every message says "likely", names the checks it is based on, and a
different bug can produce the same pattern. It never changes a check's status.

Use :func:`diagnose` on any ``ValidationReport`` from ``verify_causal_lm`` or ``verify_conversion``.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..validation.report import CheckResult, Status, ValidationReport


@dataclass(frozen=True)
class Diagnosis:
    """One likely problem, with the evidence it is based on."""

    key: str  # stable identifier, for tests and tooling
    problem: str  # what is wrong, in one line
    likely_causes: tuple[str, ...]  # most likely first
    evidence: tuple[str, ...]  # names of the checks this is based on

    def __str__(self) -> str:
        causes = "\n".join(f"      - {c}" for c in self.likely_causes)
        return f"  * {self.problem}\n    evidence: {', '.join(self.evidence)}\n    likely causes:\n{causes}"


def _failed(
    report: ValidationReport, *prefixes: str, statuses: tuple[Status, ...] = (Status.FAIL,)
) -> list[CheckResult]:
    """Checks with one of ``statuses`` whose name starts with a prefix. A check that *crashed* is not evidence of a
    particular cause (the model may simply lack an API the check needs), so it is left out."""
    return [
        c
        for c in report.checks
        if c.status in statuses
        and not c.detail.startswith("crashed")
        and any(c.name.startswith(p) for p in prefixes)
    ]


def _names(checks: list[CheckResult]) -> tuple[str, ...]:
    return tuple(c.name for c in checks)


def diagnose(report: ValidationReport) -> list[Diagnosis]:
    """Likely causes for the failures (and gradient warnings) in ``report``; empty when there is nothing to explain."""
    out: list[Diagnosis] = []

    def add(key: str, problem: str, causes: list[str], evidence: list[CheckResult]) -> None:
        out.append(Diagnosis(key, problem, tuple(causes), _names(evidence)))

    # ---------------------------------------------------------------- determinism comes first: it makes everything noisy
    nondet = _failed(report, "structure.determinism", "structure.state_dict_roundtrip")
    if nondet:
        add(
            "nondeterminism",
            "The same input gives different outputs (or reloading the weights changes the output)",
            [
                "dropout (or another random op) is active in eval mode: check `model.eval()` and any `F.dropout(..., training=True)`",
                "an unseeded random operation inside forward()",
                "a buffer or cache that is mutated by forward() and carried to the next call",
            ],
            nondet,
        )
        # Every other check is unreliable while the model is non-deterministic: report only this, fix it, run again.
        return [
            Diagnosis(
                out[0].key,
                out[0].problem,
                (
                    *out[0].likely_causes,
                    "other failures in this report are probably consequences: fix this first, then run again",
                ),
                out[0].evidence,
            )
        ]

    shape = _failed(report, "structure.shape_and_vocab", "structure.max_length")
    if shape:
        add(
            "shape",
            "The logits do not have the expected shape, or the model breaks at its stated maximum length",
            [
                "the last dimension is not config.vocab_size (check the LM head and whether logits are transposed)",
                "a position table or mask sized smaller than max_position_embeddings",
            ],
            shape,
        )

    # ---------------------------------------------------------------- the future
    leak = _failed(report, "causality.future_independence", "causality.prefix_consistency")
    if leak:
        add(
            "future_leak",
            "A token can see later tokens (the model is not causal)",
            [
                "the causal mask is missing, not applied, or built for the wrong size",
                "the mask is off by one: it should allow j <= i, not j <= i + 1 (or torch.triu with diagonal=0 instead of 1)",
                "scaled_dot_product_attention called without is_causal=True and without an explicit mask",
                "something other than attention mixes positions (a convolution, a sequence-wide mean or normalisation)",
            ],
            leak,
        )

    pad = _failed(report, "causality.padding_invariance", "causality.mask_is_used")
    if pad:
        nan = any("nan" in c.detail.lower() or "non-finite" in c.detail.lower() for c in pad)
        causes = [
            "attention_mask is accepted but never applied inside attention",
            "padded positions still take part in a normalisation or pooling step",
            "position_ids ignore left padding, so real tokens get different positions when padded",
        ]
        if nan:
            causes.insert(
                0,
                "masking with -inf: a fully masked row gives NaN. Use the dtype's most negative finite value (torch.finfo(dtype).min)",
            )
        add(
            "padding_mask",
            "Padding changes the result for real tokens (or the padding mask has no effect)",
            causes,
            pad,
        )

    batch = _failed(report, "batching.")
    if batch:
        add(
            "batch_mixing",
            "Samples in a batch influence each other",
            [
                "a statistic computed across the batch dimension (batch mean or variance, BatchNorm in train-style mode)",
                "attention or a reduction over dim 0 instead of the sequence dimension",
                "shared mutable state written during forward()",
            ],
            batch,
        )

    # ---------------------------------------------------------------- the cache (a leak explains cache failures by itself)
    cache = _failed(report, "cache.")
    if cache and not leak:
        both = {c.name for c in cache} >= {"cache.single_token_steps", "cache.chunked_steps"}
        if both:
            causes = [
                "positions restart at 0 when a cache is used: position_ids / RoPE must start at the cached length",
                "the cache is not appended to, or the returned cache is not the one passed to the next step",
                "keys are cached before RoPE is applied, then rotated again",
            ]
        else:
            causes = [
                "new keys/values are concatenated before the cached ones (order must be: cached, then new)",
                "the causal mask for several new tokens is built for one token (it must be offset by the cached length)",
            ]
        add(
            "cache",
            "Decoding with the KV cache gives different logits from a full forward pass",
            causes,
            cache,
        )

    # ---------------------------------------------------------------- training signal
    loss = _failed(report, "gradients.loss_convention")
    if loss:
        add(
            "loss_shift",
            "The model's own loss is not the shifted next-token cross-entropy",
            [
                "the loss compares logits[i] with labels[i]: it must compare logits[i] with labels[i+1] (shift once)",
                "the shift is applied twice, or in both the model and the training loop",
                "ignore_index (-100) is not honoured",
            ],
            loss,
        )

    backward = _failed(report, "gradients.finite_difference")
    if backward:
        add(
            "backward",
            "Autograd's gradient disagrees with a numerical gradient",
            [
                "a custom autograd.Function whose backward() is wrong",
                "an in-place operation or .data access that hides part of the graph",
                "a non-differentiable step (argmax, rounding, a hard threshold) inside the forward pass",
                "if the report says the check was limited by float32 maths, this may be precision, not a bug",
            ],
            backward,
        )

    dead = _failed(report, "gradients.finite_and_flowing", statuses=(Status.FAIL, Status.WARNING))
    if dead:
        add(
            "dead_parameters",
            "Some parameters receive no gradient, or gradients are not finite",
            [
                "a stray .detach() or torch.no_grad() in the middle of forward()",
                "a module that is defined but never used",
                "parameters that are not registered (kept in a plain list instead of nn.ModuleList / nn.ParameterList)",
                "NaN or inf from an unstable operation (division, log, softmax of -inf)",
            ],
            dead,
        )

    # ---------------------------------------------------------------- numerics
    num = _failed(report, "numerics.float64_consistency")
    if num:
        add(
            "precision_mixing",
            "The float64 copy of the model does not agree with the float32 model",
            [
                "a hard-coded float32 (torch.float32, .float()) inside forward()",
                "a constant or buffer created in float32 that is never cast with the model",
                "an epsilon or fill value that depends on the dtype in an inconsistent way",
            ],
            num,
        )
    big = _failed(
        report,
        "numerics.large_activation_stability",
        "numerics.bfloat16_sanity",
        statuses=(Status.FAIL, Status.WARNING),
    )
    if big:
        add(
            "overflow",
            "The model is numerically fragile with large activations or in bfloat16",
            [
                "softmax or a normalisation computed in low precision (compute them in float32)",
                "a mask value that overflows in the model dtype (use torch.finfo(scores.dtype).min)",
                "a missing attention scale (1 / sqrt(head_dim)) letting scores grow with the width",
            ],
            big,
        )

    # ---------------------------------------------------------------- two implementations disagree (cross-check)
    given = _failed(report, "equivalence.logits_given_weights")
    stress = _failed(report, "equivalence.logits_stress_weights")
    if given or stress:
        only_stress = bool(stress) and not given
        causes = [
            "RoPE pairing: neighbouring channels (0,1), (2,3) vs first half / second half; the Q and K rows must be re-ordered between the two",
            "grouped-query attention grouping: repeat_interleave (head h reads K/V head h // group) vs repeat (head h reads h % kv_heads)",
            "attention scale: 1 / sqrt(head_dim) (some models use another value)",
            "RoPE base (theta) or a RoPE scaling rule that was not carried over",
            "normalisation epsilon or placement, the MLP activation (SiLU vs GELU), q/k/v biases, or tied embeddings",
        ]
        if only_stress:
            causes.insert(
                0,
                "the weights as given hide it but larger weights expose it: typical of attention scale and RoPE mistakes",
            )
        add(
            "convention_mismatch",
            "Two implementations with identical weights give different logits",
            causes,
            given + stress,
        )
    elif _failed(report, "equivalence.padded_logits"):
        add(
            "equivalence_padding",
            "The two implementations agree without padding but not with it",
            [
                "position_ids for padded rows are derived differently (cumulative sum of the mask vs plain arange)",
                "the padding mask is applied to keys in one implementation and ignored in the other",
            ],
            _failed(report, "equivalence.padded_logits"),
        )
    elif _failed(report, "equivalence.loss"):
        add(
            "equivalence_loss",
            "The two implementations agree on logits but not on the loss",
            [
                "different label shift or ignore_index handling",
                "a different reduction (mean over tokens vs mean over sequences)",
            ],
            _failed(report, "equivalence.loss"),
        )
    greedy = _failed(report, "equivalence.greedy_generation")
    if greedy and not (given or stress):
        add(
            "equivalence_greedy",
            "The logits agree but greedy generation does not",
            [
                "different cache handling or position offsets during generation",
                "a different tie-breaking rule or a generation-time default (repetition penalty, temperature)",
            ],
            greedy,
        )
    return out


def format_diagnoses(diagnoses: list[Diagnosis]) -> str:
    """A readable block for the command line and for assertion messages."""
    if not diagnoses:
        return ""
    head = "Likely causes (hints based on which checks failed; not a proof):"
    return head + "\n" + "\n".join(str(d) for d in diagnoses)
