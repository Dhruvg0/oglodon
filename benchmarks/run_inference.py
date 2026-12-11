import json
import platform
import statistics
import time
from pathlib import Path

import torch

from oglodon.models.gpt import Oglodon

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
REPEATS = 10
WARMUP = 3
NEW_TOKENS = 32

torch.manual_seed(42)

model = Oglodon.from_pretrained(
    "run1", device=DEVICE
).eval()


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def benchmark(model, x, use_cache):
    kwargs = {
        "max_new_tokens": NEW_TOKENS,
        "temperature": 0.0,
        "use_cache": use_cache,
        "eos_token_id": None,
    }

    for _ in range(WARMUP):
        model.generate(x, **kwargs)

    latencies = []
    ttfts = []
    outputs = []

    if DEVICE == "cuda":
        sync()
        torch.cuda.reset_peak_memory_stats()

    for _ in range(REPEATS):
        sync()
        start = time.perf_counter()

        stream = model.generate_stream(x, **kwargs)

        first = next(stream)
        sync()

        ttft = time.perf_counter() - start

        tokens = [first]
        tokens.extend(stream)

        sync()
        elapsed = time.perf_counter() - start

        assert len(tokens) == NEW_TOKENS

        outputs.append(torch.stack(tokens).cpu())
        latencies.append(elapsed)
        ttfts.append(ttft)

    latency = statistics.median(latencies)

    return {
        "cache": use_cache,
        "total_latency_ms": latency * 1000,
        "ttft_ms": statistics.median(ttfts) * 1000,
        "tokens_per_sec": NEW_TOKENS * x.shape[0] / latency,
        "peak_vram_mib": (
            torch.cuda.max_memory_allocated() / 1024**2
            if DEVICE == "cuda"
            else None
        ),
        "raw_latency_seconds": latencies,
        "raw_ttft_seconds": ttfts,
    }, outputs[0]


results = []

print("Device:", DEVICE)
print("PyTorch:", torch.__version__)
print("CPU threads:", torch.get_num_threads())

for context in [16, 32, 64, 96]:

    x = torch.randint(
        0,
        model.config.vocab_size,
        (1, context),
        device=DEVICE,
    )

    cached, cached_ids = benchmark(model, x, True)
    uncached, uncached_ids = benchmark(model, x, False)

    speedup = (
        uncached["total_latency_ms"]
        / cached["total_latency_ms"]
    )

    agreement = torch.equal(cached_ids, uncached_ids)

    result = {
        "context": context,
        "cached": cached,
        "uncached": uncached,
        "speedup": speedup,
        "identical_outputs": agreement,
    }

    results.append(result)

    print(f"\nContext length: {context}")
    print(f"Cached:   {cached['tokens_per_sec']:.2f} tok/s")
    print(f"Uncached: {uncached['tokens_per_sec']:.2f} tok/s")
    print(f"Speedup:  {speedup:.2f}x")
    print(f"Cached TTFT: {cached['ttft_ms']:.2f} ms")
    print(f"Uncached TTFT: {uncached['ttft_ms']:.2f} ms")
    print(f"Identical outputs: {agreement}")


report = {
    "environment": {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": DEVICE,
        "gpu": (
            torch.cuda.get_device_name(0)
            if DEVICE == "cuda"
            else None
        ),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "repeats": REPEATS,
        "warmup": WARMUP,
        "new_tokens": NEW_TOKENS,
        "seed": 42,
    },
    "results": results,
}

path = Path("benchmarks/results")
path.mkdir(parents=True, exist_ok=True)

(path / "inference.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\nSaved: benchmarks/results/inference.json")
