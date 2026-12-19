"""Read-only paired comparison of two methods from a completed run."""
from pathlib import Path

from promptopt.analysis import audit
from promptopt.evaluation.evaluator import metrics
from promptopt.evaluation.statistics import contrast


def compare(out: Path, split: str, methods: list[str]) -> dict:
    if len(methods) != 2 or methods[0] == methods[1]:
        raise ValueError("compare requires two distinct methods: reference candidate")
    reference, candidate = methods
    cfg, _, _, measured = audit(out)
    scores, batches = {}, {}
    for method in methods:
        if method not in cfg["methods"]:
            raise ValueError(f"Unknown method {method!r}. Available: {', '.join(cfg['methods'])}")
        batch = [r for r in measured if r["split"] == split and r["method"] == method]
        batches[method] = batch
        stats = metrics(batch)
        scores[method] = {k: stats[k] for k in ("n", "successes", "tsr", "ila")}

    samples, seed = cfg["bootstrap_samples"], cfg["bootstrap_seed"]
    pair = contrast(batches[candidate], batches[reference], samples, seed)
    old = {r["id"]: r["success"] for r in batches[reference]}
    changed = {"fixed": [], "lost": []}
    for row in sorted(batches[candidate], key=lambda r: r["id"]):
        if row["success"] != old[row["id"]]:
            changed["fixed" if row["success"] else "lost"].append(row["id"])

    return {
        "split": split, "reference": reference, "candidate": candidate, "scores": scores,
        "delta_pp": {"tsr": 100 * pair["delta"],
                     "ila": 100 * (scores[candidate]["ila"] - scores[reference]["ila"])},
        "improved": pair["improved"], "regressed": pair["regressed"], "ids": changed,
        "tsr_delta_ci95_pp": {
            "task": [100 * pair["task_lo"], 100 * pair["task_hi"]],
            "block": [100 * pair["block_lo"], 100 * pair["block_hi"]],
        },
        "bootstrap": {"blocks": pair["blocks"], "samples": samples, "seed": seed},
    }
