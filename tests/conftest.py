import numpy as np


def make_streams(seed, steps=48, layers=4, prompt_pages=40, select=6, page_size=16, drift=0.15):
    """Synthetic decode: each layer re-selects most of its previous pages, drifting over time.

    Returns a `(layers, newest)` tuple as `simulate_pool` takes it. Every step lists the newest
    page last, after `select` distinct older pages in rank order.
    """
    rng = np.random.default_rng(seed)
    prompt_tokens = prompt_pages * page_size
    newest = ((prompt_tokens + np.arange(steps) - 1) // page_size).astype(np.int32)
    out = []
    for _ in range(layers):
        current = rng.choice(newest[0], size=select, replace=False)
        ids, offsets = [], [0]
        for t in range(steps):
            keep = current[rng.random(select) >= drift]
            pool = np.setdiff1d(np.arange(newest[t]), keep)
            current = np.concatenate(
                [keep, rng.choice(pool, size=select - len(keep), replace=False)]
            )
            rng.shuffle(current)
            ids.extend([*current, newest[t]])
            offsets.append(len(ids))
        out.append((np.asarray(ids, np.int32), np.asarray(offsets, np.int64)))
    return out, newest
