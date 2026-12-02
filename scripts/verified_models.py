"""Cross-check real pretrained models and write a results table. Nothing here is invented: each row comes from the
JSON report ``oglodon verify --hf <model> --cross-check`` wrote for that model on THIS machine.

    pip install "oglodon-transformer[hf]"
    python scripts/verified_models.py                       # default list, float32, CPU or the default device
    python scripts/verified_models.py --models Qwen/Qwen2.5-0.5B --device cuda
    python scripts/verified_models.py --out verified_models   # writes verified_models.md and .json

A model that cannot be downloaded, converted or run gets a "not run" row with the reason. It is never counted.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import platform
import sys
import tempfile
from pathlib import Path

# small decoder-only models of the architectures the converter supports (Llama, Mistral, Qwen2 family)
DEFAULT_MODELS = [
    "HuggingFaceTB/SmolLM2-135M",
    "HuggingFaceTB/SmolLM2-360M",
    "Qwen/Qwen2.5-0.5B",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]


def run_one(model: str, dtype: str, device: str | None, workdir: Path) -> dict:
    from oglodon.cli import main

    out = workdir / (model.replace("/", "__") + ".json")
    argv = ["verify", "--hf", model, "--cross-check", "--dtype", dtype, "--out", str(out)]
    if device:
        argv += ["--device", device]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            code = main(argv)
    except SystemExit as e:  # argparse / explicit exits
        return {"model": model, "status": "not run", "reason": str(e.code)}
    except Exception as e:  # noqa: BLE001 - network, gated model, unsupported architecture, out of memory ...
        return {"model": model, "status": "not run", "reason": f"{type(e).__name__}: {e}"[:300]}
    if not out.exists():
        return {"model": model, "status": "not run", "reason": buf.getvalue().strip().splitlines()[-1][:300]}
    rep = json.loads(out.read_text(encoding="utf-8"))
    checks = rep["checks"]
    count = {
        k: sum(c["status"] == k for c in checks)
        for k in ("pass", "warning", "fail", "skipped", "unsupported")
    }
    by = {c["name"]: c for c in checks}

    def num(name: str) -> float | None:
        c = by.get(name)
        return None if c is None else c.get("max_abs_diff")

    meta = rep.get("metadata", {})
    return {
        "model": model,
        "status": "failed" if count["fail"] else "ok",
        "exit_code": code,
        "checks_total": len(checks),
        "counts": count,
        "logit_diff_given_weights": num("equivalence.logits_given_weights"),
        "logit_diff_stress_weights": num("equivalence.logits_stress_weights"),
        "loss_diff": num("equivalence.loss"),
        "greedy": by.get("equivalence.greedy_generation", {}).get("status"),
        "failed_checks": [c["name"] for c in checks if c["status"] == "fail"],
        "dtype": dtype,
        "device": meta.get("device"),
        "torch": meta.get("torch"),
        "transformers": meta.get("transformers"),
    }


def fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1e}"


def table(rows: list[dict], when: str, machine: str) -> str:
    lines = [
        f"Run on {when} on {machine}.",
        "",
        "| Model | Result | Checks passed | Logit diff (weights as downloaded) | Logit diff (large random weights) | Loss diff | Greedy output |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["status"] == "not run":
            lines.append(f"| `{r['model']}` | not run: {r['reason']} | | | | | |")
            continue
        c = r["counts"]
        word = (
            "all checks pass"
            if r["status"] == "ok" and not (c["warning"] or c["skipped"] or c["unsupported"])
            else r["status"]
        )
        extra = ", ".join(f"{c[k]} {k}" for k in ("warning", "fail", "skipped", "unsupported") if c[k])
        lines.append(
            f"| `{r['model']}` | {word}{' (' + extra + ')' if extra else ''} | {c['pass']} of {r['checks_total']} | "
            f"{fmt(r['logit_diff_given_weights'])} | {fmt(r['logit_diff_stress_weights'])} | {fmt(r['loss_diff'])} | {r['greedy']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device")
    ap.add_argument("--out", default="verified_models", help="prefix for the .md and .json files")
    args = ap.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for m in args.models:
            print(f"== {m}", flush=True)
            r = run_one(m, args.dtype, args.device, Path(tmp))
            print(f"   {r['status']}" + (f": {r['reason']}" if r["status"] == "not run" else ""), flush=True)
            rows.append(r)
    when = datetime.date.today().isoformat()
    machine = f"{platform.platform()}, Python {platform.python_version()}, device {args.device or 'default'}, {args.dtype}"
    md = table(rows, when, machine)
    Path(args.out + ".md").write_text(md, encoding="utf-8")
    Path(args.out + ".json").write_text(
        json.dumps({"date": when, "machine": machine, "rows": rows}, indent=2) + "\n", encoding="utf-8"
    )
    print("\n" + md)
    print(f"written: {args.out}.md and {args.out}.json")
    return 1 if any(r["status"] == "failed" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
