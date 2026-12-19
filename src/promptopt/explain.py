"""Inspect saved target responses without running inference."""
from pathlib import Path

from promptopt.data.tasks import load
from promptopt.io import rows


def explain(out: Path, split: str, task_id: str, methods: list[str]) -> dict:
    task = next((t for t in load(split) if t["id"] == task_id), None)
    if task is None:
        raise ValueError(f"Unknown task ID {task_id!r} in split {split!r}")

    selected = {}
    for row in rows(out / "raw" / "evaluation.jsonl"):
        if row["split"] != split or row["id"] != task_id or row["method"] not in methods:
            continue
        method = row["method"]
        key = (split, task_id, method)
        if method in selected:
            raise ValueError(f"Duplicate evaluation for {key}")
        if row.get("user") != task["query"]:
            raise ValueError(f"Query mismatch with original task for {key}")
        selected[method] = {k: row[k] for k in ("prompt_id", "answer", "checks", "success")}
        if row.get("error"):
            selected[method]["error"] = row["error"]

    for method in methods:
        if method not in selected:
            raise ValueError(f"No evaluation for method {method!r} on {split}/{task_id}")
    return {"split": split, "id": task_id, "query": task["query"],
            "methods": {m: selected[m] for m in methods}}
