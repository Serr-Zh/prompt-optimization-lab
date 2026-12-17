"""Optional fixed contrast on a second model, without editing the prompts."""
from pathlib import Path
from promptopt.analysis import table
from promptopt.data.tasks import load
from promptopt.evaluation.evaluator import evaluate, metrics
from promptopt.evaluation.statistics import contrast
from promptopt.io import dump, digest, read, rows, write_rows
from promptopt.models.local import LocalQwen, PARAMETERS, models
from promptopt.pipeline import verify_frozen
from promptopt.tracking.ledger import Ledger, cost


def transfer(out: Path, weights: Path, resume: bool):
    run = read(out / "run.json")
    frozen = verify_frozen(out, run)
    if not (out / "complete.json").is_file():
        raise ValueError("Complete the primary evaluation first")
    cfg = run["configuration"]
    dest = out / "transfer"
    manifest = dict(source=read(out / "frozen.json")["sha256"], model=models()["q3"],
                    target=PARAMETERS["target"], seed=cfg["target_seed"], methods=["baseline","reflective"],
                    threads=cfg["threads"])
    marker = dest / "run.json"
    if marker.exists():
        if not resume or read(marker) != manifest:
            raise FileExistsError("Use --resume only with identical conditions")
        if (dest / "complete.json").exists():
            return summarize(out)
    dump(marker, manifest)
    backend = LocalQwen("q3", weights, cfg["threads"])
    ledger = Ledger(dest / ".state.sqlite", backend, cfg["id"]+"-transfer")
    try:
        tasks = load("test")
        for m in manifest["methods"]:
            for task in tasks:
                ledger.invoke(method=m, phase="transfer", step=frozen[m]["winner"],
                              system=frozen[m]["prompt"], user=task["query"], role="target",
                              task=task, seed=cfg["target_seed"])
            write_rows(dest / "responses.jsonl", ledger.events)
        dump(dest / "complete.json", {"digest": digest(ledger.events)})
    finally:
        ledger.close()
    return summarize(out)


def summarize(out: Path) -> dict:
    run = read(out / "run.json")
    frozen = verify_frozen(out, run)
    cfg = run["configuration"]
    dest = out / "transfer"
    meta, log = read(dest / "run.json"), rows(dest / "responses.jsonl")
    tasks = {r["id"]:r for r in load("test")}
    if (digest(log) != read(dest / "complete.json")["digest"]
            or meta["source"] != read(out / "frozen.json")["sha256"]
            or meta["model"] != models()["q3"] or len(log) != 2*len(tasks)):
        raise ValueError("Invalid transfer manifest")
    batches, scores = {}, []
    for m in ("baseline","reflective"):
        batch = [r for r in log if r["method"] == m]
        if len(batch) != len(tasks) or {r["id"] for r in batch} != set(tasks):
            raise ValueError("Missing or repeated test cases")
        for r in batch:
            task = tasks[r["id"]]
            checks = evaluate(task, r["answer"] if not r["error"] else "")
            if (r["system"] != frozen[m]["prompt"] or r["model"] != "q3"
                    or r["user"] != task["query"] or r["revision"] != meta["model"]["revision"]
                    or checks != r["checks"] or r["success"] != all(checks.values())):
                raise ValueError("Mismatched transfer row")
        batches[m] = batch
        score = metrics(batch)
        scores.append(dict(method=m, n=score["n"], successes=score["successes"],
                           tsr=score["tsr"], ila=score["ila"], **cost(batch)))
    stats = contrast(batches["reflective"], batches["baseline"], cfg["bootstrap_samples"],
                     cfg["bootstrap_seed"])
    summary = dict(scores=scores, comparison=stats)
    table(dest / "scores.csv", scores)
    dump(dest / "summary.json", summary)
    return summary
