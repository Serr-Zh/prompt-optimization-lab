"""Paired percentile intervals at two explicitly different sampling units."""
from collections import defaultdict
import numpy as np


def bootstrap(delta: list[int], blocks: list[str], samples: int, seed: int) -> dict:
    """Input is a within-task success difference in {-1, 0, 1}."""
    if len(delta) != len(blocks) or not delta:
        raise ValueError("Pairs and blocks must be aligned and nonempty")
    by_block = defaultdict(list)
    for value, block in zip(delta, blocks):
        by_block[block].append(value)
    if len({len(v) for v in by_block.values()}) != 1:
        raise ValueError("This estimator requires balanced wording blocks")
    rng = np.random.default_rng(seed)

    def interval(x):
        values = np.asarray(x, dtype=float)
        indices = rng.integers(len(values), size=(samples, len(values)))
        lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
        return (float(lo), float(hi))

    lo, hi = interval(delta)
    clo, chi = interval([np.mean(v) for v in by_block.values()])
    return dict(delta=float(np.mean(delta)), task_lo=lo, task_hi=hi,
                block_lo=clo, block_hi=chi, blocks=len(by_block),
                improved=delta.count(1), regressed=delta.count(-1))


def contrast(pairs: list[dict], ref: list[dict], samples: int, seed: int) -> dict:
    right = {row["id"]: row for row in ref}
    left = {row["id"]: row for row in pairs}
    if set(left) != set(right) or len(left) != len(pairs) or len(ref) != len(right):
        raise ValueError("Paired comparisons require one observation for each matching ID")
    ids = sorted(left)
    delta = [int(left[k]["success"]) - int(right[k]["success"]) for k in ids]
    blocks = [left[k]["group"].rsplit("-", 1)[0] for k in ids]
    return bootstrap(delta, blocks, samples, seed)
