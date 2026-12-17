"""Pilot: separate process per model, no access to the three main partitions."""
from pathlib import Path
from promptopt.data.tasks import load
from promptopt.evaluation.evaluator import evaluate, metrics
from promptopt.io import dump, write_rows, prompt, digest
from promptopt.models.local import LocalQwen, PARAMETERS
from promptopt.optimizers.candidates import normalize, screen


def run_pilot(name: str, weights: Path, threads: int, out: Path) -> None:
    model = LocalQwen(name, weights, threads)
    tasks = load("pilot")
    base = prompt("initial")
    warm = model.generate(base, "Reply with OK.", "target", 10)
    data, summary = [], {"model": name, "manifest": model.info, "settings": PARAMETERS,
                         "threads": threads, "warmup_excluded": warm}
    def record(role, system, user, seed, method):
        row = dict(experiment="pilot-v1", model=name, revision=model.info["revision"],
                   method=method, role=role, system=system, user=user, split="pilot",
                   prompt_id=digest(system)[:12], seed=seed,
                   **model.generate(system, user, role, seed))
        data.append(row)
        return row

    def assess(system, method):
        results = []
        for t in tasks:
            r = record("target", system, t["query"], 1234, method)
            r.update(id=t["id"], kind=t["kind"], checks=evaluate(t, r["answer"]))
            r["success"] = all(r["checks"].values())
            results.append(r)
        elapsed = sum(r["seconds"] for r in results)
        summary[method] = dict(metrics(results), elapsed_seconds=elapsed,
                               seconds_per_task=elapsed/len(results),
                               output_tokens_per_second=sum(r["output_tokens"] for r in results)/elapsed,
                               truncated=sum(r["finish"] == "length" for r in results))

    assess(base, "baseline")
    suggestion = record("optimizer", prompt("editor"), prompt("rewrite").format(parent=base),
                        91, "rewrite")
    candidate, reason = screen(suggestion, {normalize(base)})
    summary.update(candidate=candidate, candidate_status=reason,
                   optimizer_seconds=suggestion["seconds"])
    if reason == "valid":
        assess(candidate, "rewrite")
    try:
        import resource
        import sys
        summary["max_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024)
    except ImportError:
        summary["max_rss_mib"] = None
    write_rows(out / "raw" / f"pilot-{name}.jsonl", data)
    dump(out / "metrics" / f"pilot-{name}.json", summary)
    print(name, summary["baseline"], reason, candidate, summary.get("rewrite"), flush=True)
