"""Deterministic analysis of saved logs. Does not instantiate any language model."""
import csv
from collections import Counter
from pathlib import Path
from promptopt.data.tasks import FORMATS, SIZES, load
from promptopt.evaluation.evaluator import evaluate, metrics
from promptopt.evaluation.statistics import contrast
from promptopt.io import read, rows, dump, digest
from promptopt.pipeline import verify_frozen
from promptopt.tracking.ledger import cost


def table(path: Path, data: list[dict]) -> None:
    if data:
        with path.open("w", encoding="utf-8-sig", newline="") as out:
            w = csv.DictWriter(out, fieldnames=data[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(data)


def audit(out: Path):
    run = read(out / "run.json")
    frozen = verify_frozen(out, run)
    cfg = run["configuration"]
    completed = read(out / "complete.json")
    measured = rows(out / "raw/evaluation.jsonl")
    search = rows(out / "raw/search.jsonl")
    if (digest(measured) != completed["digest"] or completed["n"] != len(measured)
            or completed["freeze"] != read(out / "frozen.json")["sha256"]):
        raise ValueError("Diagnostics or evaluation have changed")
    if run["model"].get("sha256") is None:
        raise ValueError("Only a verified real run can be analyzed")
    tasks = {s: {t["id"]: t for t in load(s)} for s in ("train", "validation", "test")}
    logs = search + measured
    event_ids = {row["event"] for row in logs}
    if len(event_ids) != len(logs):
        raise ValueError("Duplicate event")
    by_event = {row["event"]: row for row in logs}
    for r in logs:
        if r["experiment"] != cfg["id"] or r["model"] != cfg["model"]:
            raise ValueError("Unexpected experiment or model")
        if r["revision"] != run["model"]["revision"]:
            raise ValueError("Unexpected model revision")
        source = by_event[r["source_event"]]
        check_fields = ("system", "user", "answer", "seed", "role", "input_tokens",
                        "output_tokens", "finish", "seconds", "error")
        if (any(r[k] != source[k] for k in check_fields) or source["cached"]
                or r["cached"] != (r["event"] != source["event"])):
            raise ValueError("Inconsistent cache provenance")
        if r["role"] == "target":
            task = tasks[r["split"]][r["id"]]
            expected = evaluate(task, r["answer"] if not r["error"] else "")
            if (r["checks"] != expected or r["success"] != all(expected.values())
                    or r["user"] != task["query"] or r["group"] != task["group"]
                    or r["kind"] != task["kind"]):
                raise ValueError(f"Check discrepancy: {r['id']}")
    if any(r["split"] == "test" or r["phase"] != "search" for r in search):
        raise ValueError("Unexpected record in selection log")
    for r in measured:
        if (r["system"] != frozen[r["method"]]["prompt"] or r["role"] != "target"
                or r["phase"] != ("test" if r["split"] == "test" else "diagnostic")):
            raise ValueError("Evaluation is not using a frozen winner")
    for m in cfg["methods"]:
        trail = read(out / "trajectories" / f"{m}.json")
        spent = cost([r for r in search if r["method"] == m])
        if (spent != trail["cost"] or spent["calls"] > trail["cap"]
                or trail["prompt"] != frozen[m]["prompt"]):
            raise ValueError("Inconsistent cost or winner")
        for split, expected in tasks.items():
            batch = [r for r in measured if r["method"] == m and r["split"] == split]
            if len(batch) != SIZES[split] or set(r["id"] for r in batch) != set(expected):
                raise ValueError(f"Wrong coverage: {m}, {split}")
    if {"halving", "random"} <= set(cfg["methods"]):
        pools = [[(r["seed"], r["answer"]) for r in search
                  if r["method"] == m and r["role"] == "optimizer"]
                 for m in ("halving", "random")]
        if pools[0] != pools[1]:
            raise ValueError("Halving and Random pools differ")
    return cfg, frozen, search, measured


def analyze(out: Path) -> dict:
    cfg, frozen, search, measured = audit(out)
    dest = out / "metrics"
    dest.mkdir(parents=True, exist_ok=True)
    branches = cfg["methods"]
    splits = ("train", "validation", "test")
    grouped = {(m, s): [r for r in measured if r["method"] == m and r["split"] == s]
               for m in branches for s in splits}
    results, errors, budget, changes, curves, decisions = [], [], [], [], [], []
    for m in branches:
        sub = [r for r in search if r["method"] == m]
        trail = read(out / "trajectories" / f"{m}.json")
        for c in trail["candidates"]:
            spent = [r for r in sub if r["step"] == c["step"]]
            decisions.append(dict(method=m, step=c["step"], prompt_id=c["prompt_id"],
                                  status=c["status"], decision=c["decision"],
                                  train_tsr=(c["train"] or {}).get("tsr"),
                                  validation_tsr=(c["validation"] or {}).get("tsr"),
                                  **cost(spent)))
        for dot in trail["trajectory"]:
            curves.append(dict(method=m, step=dot["step"], n=dot["n"], leader=dot["leader"],
                               note=dot["note"], tsr=dot["score"]["tsr"],
                               ila=dot["score"]["ila"], **dot["cost"]))
        for phase, events in (("search", sub), ("diagnostic", grouped[m, "train"] + grouped[m, "validation"]),
                              ("test", grouped[m, "test"])):
            c = cost(events)
            budget.append(dict(method=m, phase=phase, **c, tokens=c["input"]+c["output"],
                               physical_seconds=sum(r["seconds"] for r in events if not r["cached"]),
                               truncated=sum(r["finish"] == "length" for r in events),
                               chars=len(frozen[m]["prompt"])))
        for split in splits:
            batch = grouped[m, split]
            stats = metrics(batch)
            baseline = metrics(grouped["baseline", split])["tsr"]
            delta = stats["tsr"] - baseline
            results.append(dict(method=m, split=split, n=stats["n"], successes=stats["successes"],
                                tsr=stats["tsr"], ila=stats["ila"], delta_pp=100*delta,
                                relative_pct=100*delta/baseline if baseline else None,
                                **{f"bad_{k}": stats["errors"].get(k, 0)
                                   for k in ("format", "sequence", "case")}))
        baseline = {r["id"]: r for r in grouped["baseline", "test"]}
        for kind in FORMATS:
            batch = [r for r in grouped[m, "test"] if r["kind"] == kind]
            stats = metrics(batch)
            errors.append(dict(method=m, family=kind, n=len(batch), successes=stats["successes"],
                               tsr=stats["tsr"], ila=stats["ila"],
                               fixes=sum(r["success"] and not baseline[r["id"]]["success"] for r in batch),
                               losses=sum(not r["success"] and baseline[r["id"]]["success"] for r in batch),
                               **{f"bad_{k}": stats["errors"].get(k, 0)
                                  for k in ("format", "sequence", "case")}))
        for r in grouped[m, "test"]:
            old = baseline[r["id"]]
            if old["success"] != r["success"]:
                changes.append(dict(method=m, id=r["id"], change="fixed" if r["success"] else "lost",
                                    family=r["kind"], query=r["user"], baseline=old["answer"],
                                    response=r["answer"], before=old["checks"], after=r["checks"]))
    pairs = [(m, "baseline") for m in branches if m != "baseline"]
    pairs += [(m, "random") for m in ["reflective", "halving"] if m in branches and "random" in branches]
    intervals = [dict(method=m, reference=ref, **contrast(grouped[m, "test"], grouped[ref, "test"],
                                                         cfg["bootstrap_samples"], cfg["bootstrap_seed"]))
                 for m, ref in pairs]
    for name, items in [("scores", results), ("costs", budget), ("errors", errors),
                        ("comparisons", intervals), ("trajectories", curves), ("candidates", decisions)]:
        table(dest / f"{name}.csv", items)
    dump(dest / "changed_cases.json", changes)
    logs = search + measured
    summary = dict(scores=results, costs=budget, comparisons=intervals, errors=errors,
                   trajectories=curves, frozen=frozen, total_physical=cost([r for r in logs if not r["cached"]]),
                   total_logical=cost(logs), finishes=dict(Counter(r["finish"] for r in logs)))
    dump(dest / "summary.json", summary)
    return summary
