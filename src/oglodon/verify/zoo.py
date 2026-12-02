"""A "bug zoo": realistic Transformer bugs, planted on purpose, to measure what ``oglodon verify`` can catch.

``ZooLM`` is a small decoder-only language model (RoPE, grouped-query attention, RMSNorm, SwiGLU, KV cache)
that is **not** an Oglodon model. Its ``bug`` argument switches on one well-known implementation mistake.
:func:`run_zoo` verifies every variant and reports, for each bug, whether

* ``verify_causal_lm`` caught it (a failed check), only flagged it (a warning) or missed it, and
* a *reference comparison* (same weights, clean implementation) would have caught it.

The two columns are separate on purpose. Behavioural checks find bugs that break a property every correct
causal LM must have (a token seeing the future, padding changing the answer, a cache that disagrees with a full
pass). They cannot see a *convention* mistake that still gives a self-consistent model, such as the wrong RoPE
pairing: only a reference implementation exposes those. The report shows both so the limits are visible.

Run it with ``python -m oglodon.verify.zoo``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..validation.report import Status
from .explain import diagnose
from .runner import verify_causal_lm


class _BadBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return g * 3.0  # the true derivative is 2.0


@dataclass(frozen=True)
class Bug:
    """One planted bug."""

    name: str
    kind: (
        str  # "behavioural": breaks a universal property; "convention": self-consistent but not the reference
    )
    story: str  # how it happens in real code


BUGS: tuple[Bug, ...] = (
    Bug("future_leak", "behavioural", "the causal mask is missing, so every token sees the whole sequence"),
    Bug(
        "off_by_one_leak", "behavioural", "the mask uses j <= i + 1 instead of j <= i: one future token leaks"
    ),
    Bug("ignore_padding_mask", "behavioural", "attention_mask is accepted but never used"),
    Bug(
        "batch_mixing",
        "behavioural",
        "a statistic is computed across the batch, so samples influence each other",
    ),
    Bug("unshifted_loss", "behavioural", "the loss compares logits[i] with labels[i] instead of labels[i+1]"),
    Bug("cache_wrong_order", "behavioural", "new keys and values are concatenated before the cached ones"),
    Bug("cache_no_position_offset", "behavioural", "decoding with a cache restarts RoPE positions at zero"),
    Bug("dropout_in_eval", "behavioural", "dropout is applied even in eval mode"),
    Bug("bad_backward", "behavioural", "a custom autograd function returns the wrong gradient"),
    Bug("detached_embeddings", "behavioural", "a stray .detach() cuts the gradient to the embeddings"),
    Bug("nan_on_padding", "behavioural", "masking with -inf makes a fully padded row NaN"),
    Bug(
        "rope_halfsplit",
        "convention",
        "RoPE rotates (first half, second half) where the reference pairs neighbours",
    ),
    Bug("gqa_wrong_grouping", "convention", "K/V heads are tiled (repeat) instead of repeat_interleave"),
    Bug("missing_attention_scale", "convention", "scores are not divided by sqrt(head_dim)"),
    Bug("wrong_rope_base", "convention", "RoPE base 500000 where the reference uses 10000"),
)
BUG_NAMES = tuple(b.name for b in BUGS)


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _rope(x: torch.Tensor, pos: torch.Tensor, base: float, halfsplit: bool) -> torch.Tensor:
    hd = x.shape[-1]
    inv = base ** (-torch.arange(0, hd, 2, dtype=torch.float64, device=x.device) / hd)
    ang = pos[:, None, :, None].to(torch.float64) * inv  # (B, 1, T, hd/2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    if halfsplit:
        a, b = x[..., : hd // 2], x[..., hd // 2 :]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class ZooLM(nn.Module):
    """A small causal LM with an optional planted ``bug`` (see :data:`BUGS`); ``bug=None`` is correct."""

    def __init__(
        self,
        bug: str | None = None,
        vocab: int = 48,
        d: int = 32,
        heads: int = 4,
        kv_heads: int = 2,
        layers: int = 2,
        max_len: int = 64,
        init_std: float = 0.15,
    ) -> None:
        super().__init__()
        if bug is not None and bug not in BUG_NAMES:
            raise ValueError(f"unknown bug {bug!r}; choose from {list(BUG_NAMES)}")
        self.bug, self.heads, self.kv_heads, self.hd = bug, heads, kv_heads, d // heads
        self.config = SimpleNamespace(vocab_size=vocab, max_position_embeddings=max_len)
        self.tok = nn.Embedding(vocab, d)
        self.q = nn.ModuleList(nn.Linear(d, heads * self.hd, bias=False) for _ in range(layers))
        self.k = nn.ModuleList(nn.Linear(d, kv_heads * self.hd, bias=False) for _ in range(layers))
        self.v = nn.ModuleList(nn.Linear(d, kv_heads * self.hd, bias=False) for _ in range(layers))
        self.o = nn.ModuleList(nn.Linear(heads * self.hd, d, bias=False) for _ in range(layers))
        self.gate = nn.ModuleList(nn.Linear(d, 2 * d, bias=False) for _ in range(layers))
        self.up = nn.ModuleList(nn.Linear(d, 2 * d, bias=False) for _ in range(layers))
        self.down = nn.ModuleList(nn.Linear(2 * d, d, bias=False) for _ in range(layers))
        self.n1 = nn.ModuleList(_RMSNorm(d) for _ in range(layers))
        self.n2 = nn.ModuleList(_RMSNorm(d) for _ in range(layers))
        self.norm = _RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=init_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        bug = self.bug
        B, T = input_ids.shape
        dev = input_ids.device
        past_len = 0 if not past_key_values else past_key_values[0][0].shape[2]
        if position_ids is None:
            start = 0 if bug == "cache_no_position_offset" else past_len
            position_ids = torch.arange(start, start + T, device=dev).expand(B, T)
        S = past_len + T
        i = torch.arange(T, device=dev)[:, None] + past_len
        j = torch.arange(S, device=dev)[None, :]
        if bug == "future_leak":
            allowed = torch.ones(T, S, dtype=torch.bool, device=dev)
        elif bug == "off_by_one_leak":
            allowed = j <= i + 1
        else:
            allowed = j <= i
        allowed = allowed[None, None].expand(B, 1, T, S)
        if attention_mask is not None and bug != "ignore_padding_mask":
            km = attention_mask.bool()
            if km.shape[1] < S:
                km = torch.cat([torch.ones(B, S - km.shape[1], dtype=torch.bool, device=dev), km], 1)
            allowed = allowed & km[:, None, None, :]
        base = 500000.0 if bug == "wrong_rope_base" else 10000.0
        halfsplit = bug == "rope_halfsplit"
        group = self.heads // self.kv_heads

        x = self.tok(input_ids)
        if bug == "dropout_in_eval":
            x = F.dropout(x, 0.2, training=True)
        new_past: list[tuple[torch.Tensor, torch.Tensor]] = []
        for n in range(len(self.q)):
            h = self.n1[n](x)
            q = self.q[n](h).view(B, T, self.heads, self.hd).transpose(1, 2)
            k = self.k[n](h).view(B, T, self.kv_heads, self.hd).transpose(1, 2)
            v = self.v[n](h).view(B, T, self.kv_heads, self.hd).transpose(1, 2)
            q, k = _rope(q, position_ids, base, halfsplit), _rope(k, position_ids, base, halfsplit)
            if past_key_values:
                pk, pv = past_key_values[n]
                if bug == "cache_wrong_order":
                    k, v = torch.cat([k, pk], 2), torch.cat([v, pv], 2)
                else:
                    k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
            new_past.append((k, v))
            if bug == "gqa_wrong_grouping":
                ke, ve = k.repeat(1, group, 1, 1), v.repeat(1, group, 1, 1)
            else:
                ke, ve = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
            scores = q @ ke.transpose(-1, -2)
            if bug != "missing_attention_scale":
                scores = scores / math.sqrt(self.hd)
            fill = float("-inf") if bug == "nan_on_padding" else torch.finfo(scores.dtype).min
            scores = scores.masked_fill(~allowed, fill)
            a = scores.softmax(-1) @ ve
            x = x + self.o[n](a.transpose(1, 2).reshape(B, T, -1))
            x = x + self.down[n](F.silu(self.gate[n](self.n2[n](x))) * self.up[n](self.n2[n](x)))
            if n == 0 and bug == "detached_embeddings":
                x = x.detach()
        if bug == "batch_mixing":
            x = x + 0.5 * x.mean(0, keepdim=True)
        if bug == "bad_backward":
            x = _BadBackward.apply(x) / 2.0
        logits = self.head(self.norm(x))
        loss = None
        if labels is not None:
            if bug == "unshifted_loss":
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100
                )
            else:
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100
                )
        return SimpleNamespace(logits=logits, loss=loss, past_key_values=new_past if use_cache else None)


# ------------------------------------------------------------------------------------------ running the zoo
@dataclass
class ZooRow:
    bug: str
    kind: str
    story: str
    verify: str  # "caught", "flagged" (warning only) or "missed"
    caught_by: list[str] = field(default_factory=list)
    flagged_by: list[str] = field(default_factory=list)
    reference: str = ""  # "caught" or "missed": comparison with the clean model on the same weights
    reference_max_diff: float = 0.0
    diagnosis: list[str] = field(default_factory=list)  # keys of the likely causes ``diagnose`` names


@dataclass
class ZooReport:
    control_passed: bool
    control_detail: str
    rows: list[ZooRow]
    seed: int

    def _of(self, kind: str) -> list[ZooRow]:
        return [r for r in self.rows if r.kind == kind]

    def summary(self) -> dict[str, Any]:
        beh, conv = self._of("behavioural"), self._of("convention")
        caught = lambda rows: sum(r.verify == "caught" for r in rows)  # noqa: E731
        flagged = lambda rows: sum(r.verify == "flagged" for r in rows)  # noqa: E731
        either = sum(r.verify == "caught" or r.reference == "caught" for r in self.rows)
        return {
            "control_passed": self.control_passed,
            "total": len(self.rows),
            "behavioural": {"total": len(beh), "caught": caught(beh), "flagged": flagged(beh)},
            "convention": {"total": len(conv), "verify_caught": caught(conv)},
            "reference_caught": sum(r.reference == "caught" for r in self.rows),
            "caught_by_verify_or_reference": either,
            "flagged_only": sum(r.verify == "flagged" and r.reference != "caught" for r in self.rows),
            "missed_by_both": sum(r.verify == "missed" and r.reference != "caught" for r in self.rows),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"summary": self.summary(), "seed": self.seed, "rows": [r.__dict__ for r in self.rows]}

    def __str__(self) -> str:
        s = self.summary()
        w = max(len(r.bug) for r in self.rows)
        lines = [
            f"control (no bug): {'PASS, every check passes' if self.control_passed else 'FAIL: ' + self.control_detail}",
            "",
            f"{'bug':<{w}}  {'kind':<11}  {'verify':<8}  {'vs reference':<12}  caught by",
            "-" * (w + 60),
        ]
        for r in self.rows:
            names = r.caught_by or r.flagged_by
            by = (
                ", ".join(names[:2]) + (f" (+{len(names) - 2} more)" if len(names) > 2 else "")
                if names
                else "-"
            )
            lines.append(f"{r.bug:<{w}}  {r.kind:<11}  {r.verify:<8}  {r.reference:<12}  {by}")
        b, c = s["behavioural"], s["convention"]
        lines += [
            "",
            f"behavioural bugs: verify caught {b['caught']} of {b['total']}"
            + (f" (+{b['flagged']} flagged as warnings)" if b["flagged"] else ""),
            f"convention bugs:  verify caught {c['verify_caught']} of {c['total']}"
            "; a reference comparison caught "
            f"{sum(r.reference == 'caught' for r in self._of('convention'))} of {c['total']}",
            f"all {s['total']} bugs:      {s['caught_by_verify_or_reference']} caught by verify and/or a reference comparison"
            + (f", {s['flagged_only']} only flagged" if s["flagged_only"] else "")
            + (f", {s['missed_by_both']} missed by both" if s["missed_by_both"] else ""),
        ]
        return "\n".join(lines)


def _reference_diff(bug_model: ZooLM, seed: int) -> float:
    clean = ZooLM(None)
    clean.load_state_dict(bug_model.state_dict(), strict=False)
    clean.eval(), bug_model.eval()
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, bug_model.config.vocab_size, (2, 12), generator=g)
    with torch.no_grad():
        a, b = bug_model(ids).logits, clean(ids).logits
    return float((a - b).abs().max())


def run_zoo(seed: int = 0, reference_tolerance: float = 1e-4) -> ZooReport:
    """Verify the correct model and every planted bug; see the module docstring for what the columns mean."""
    torch.manual_seed(seed)
    control = verify_causal_lm(ZooLM(None), seed=seed)
    ok = control.passed and not control.failures and not control.warnings and control.complete
    detail = "; ".join(f"{c.name}: {c.status.value}" for c in control.checks if c.status is not Status.PASS)
    rows: list[ZooRow] = []
    for bug in BUGS:
        torch.manual_seed(seed)
        model = ZooLM(bug.name)
        report = verify_causal_lm(model, seed=seed)
        failed = [c.name for c in report.checks if c.status is Status.FAIL]
        warned = [c.name for c in report.checks if c.status is Status.WARNING]
        diff = _reference_diff(model, seed)
        rows.append(
            ZooRow(
                bug=bug.name,
                kind=bug.kind,
                story=bug.story,
                verify="caught" if failed else ("flagged" if warned else "missed"),
                caught_by=failed,
                flagged_by=warned,
                reference="caught" if diff > reference_tolerance else "missed",
                reference_max_diff=diff,
                diagnosis=[d.key for d in diagnose(report)],
            )
        )
    return ZooReport(control_passed=ok, control_detail=detail, rows=rows, seed=seed)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m oglodon.verify.zoo", description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the JSON report here")
    args = p.parse_args(argv)
    report = run_zoo(seed=args.seed)
    print(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0 if report.control_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
