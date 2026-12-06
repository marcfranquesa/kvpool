"""Throughput of equal-split LRU against the shared pool, same prompts and memory budget.

    uv run --extra gpu python -m kvpool.serve.bench --prompt book.txt

`--prompt` is any long plain-text file; every request gets a window of it as its prompt. The
other defaults are the benchmark configuration: Qwen3-30B-A3B at a fixed
revision, 32 requests of 32,768 tokens, 4,096 tokens of KV cache per layer, Quest selecting
2,048, 64 warm-up and 96 timed decode steps, 10 repetitions in alternating order. It needs an
H200 (140 GB) and 240 GB of host memory, about 100 GB of it pinned.
"""

import argparse

import numpy as np

from kvpool.serve.engine import ServingEngine, equal_split, fp8_missing

MODEL = "Qwen/Qwen3-30B-A3B-Thinking-2507"
MODEL_REVISION = "144afc2f379b542fdd4e85a1fcd5e1f79112d95d"


def windows(ids: list[int], n_prompts: int, context_len: int) -> list[list[int]]:
    """`n_prompts` runs of `context_len` consecutive tokens of `ids`, their starts spread evenly
    from the first token to the last possible start; they overlap when `ids` is too short for
    disjoint ones."""
    spare = len(ids) - context_len
    if spare < 0:
        raise ValueError(f"the prompt has {len(ids)} tokens, fewer than {context_len}")
    starts = [r * spare // max(n_prompts - 1, 1) for r in range(n_prompts)]
    return [ids[s : s + context_len] for s in starts]


def run(engine: ServingEngine, budget: int, floor: int, warmup: int, timed: int, reps: int):
    """Decode `reps` times per arm, order rotated and reversed between repetitions. Returns
    `{arm: [DecodeResult per repetition]}`."""
    capacity, equal_floors, pool_floors = equal_split(engine.L, budget, floor, engine.page_size)
    arms = [("equal-split LRU", False, equal_floors), ("shared pool", True, pool_floors)]
    results = {name: [] for name, _, _ in arms}
    for rep in range(reps):
        shift = (rep // 2) % len(arms)
        order = arms[shift:] + arms[:shift]
        for name, pooled, floors in reversed(order) if rep % 2 else order:
            results[name].append(
                engine.decode(
                    pooled=pooled,
                    capacity=capacity,
                    floors=floors,
                    steps=warmup + timed,
                    warmup_steps=warmup,
                )
            )
    return results


def report(results: dict, n_requests: int, page_bytes: int) -> str:
    """One line per arm: tokens per second over all timed steps, what was fetched, and the
    share of cache slots in use when timing started."""
    lines = [
        f"{'arm':<16} {'tok/s':>8} {'ms/step':>8} {'miss rate':>9} {'MiB/step':>9} {'fill':>5}"
    ]
    tok_s = {}
    for name, runs in results.items():
        ms = float(np.mean(np.concatenate([r.step_ms for r in runs])))
        tok_s[name] = n_requests * 1000.0 / ms
        misses = sum(r.misses for r in runs)
        steps = sum(len(r.step_ms) for r in runs)
        lines.append(
            f"{name:<16} {tok_s[name]:8.1f} {ms:8.3f} "
            f"{misses / sum(r.requests for r in runs):9.2%} "
            f"{misses / steps * page_bytes / 2**20:9.1f} "
            f"{np.mean([r.fill for r in runs]):5.0%}"
        )
    base, pool = tok_s.values()
    lines.append(f"shared pool vs equal-split LRU: {pool / base - 1:+.2%} tokens per second")
    same = len({r.tokens.numpy().tobytes() for runs in results.values() for r in runs}) == 1
    lines.append(f"generated tokens identical in every run: {'yes' if same else 'NO'}")
    return "\n".join(lines)


def main() -> None:
    import os
    from pathlib import Path

    # The model's own modules; newer `transformers` would otherwise
    # replace some with kernels fetched from the Hub at load time.
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    import transformers

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prompt", type=Path, required=True, help="plain-text file, UTF-8")
    p.add_argument("--model", default=MODEL, help="another Qwen3 MoE checkpoint, id or path")
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--context", type=int, default=32768, help="prompt tokens per request")
    p.add_argument("--budget", type=int, default=4096, help="KV cache tokens per layer")
    p.add_argument("--floor", type=int, default=2048, help="tokens Quest selects per layer")
    p.add_argument("--warmup", type=int, default=64)
    p.add_argument("--steps", type=int, default=96, help="timed decode steps per repetition")
    p.add_argument("--reps", type=int, default=10)
    args = p.parse_args()

    if reason := fp8_missing(0):  # the device the model is loaded on
        raise SystemExit(reason)
    torch.set_num_threads(8)
    for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
        backend.allow_tf32 = False
    revision = MODEL_REVISION if args.model == MODEL else None
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, revision=revision)
    ids = tokenizer(args.prompt.read_text(encoding="utf-8"), add_special_tokens=False).input_ids
    prompts = windows(ids, args.requests, args.context)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    engine = ServingEngine(
        model,
        tokenizer,
        batch_size=args.requests,
        context_len=args.context,
        max_decode_steps=args.warmup + args.steps + 16,
        quest_tokens=args.floor,
        device="cuda:0",
    )
    engine.prefill(prompts)
    results = run(engine, args.budget, args.floor, args.warmup, args.steps, args.reps)
    print(f"{torch.cuda.get_device_name(0)}, {args.requests} requests x {args.context} tokens")
    print(report(results, args.requests, engine.page_bytes))


if __name__ == "__main__":
    main()
