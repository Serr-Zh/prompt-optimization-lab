"""Two-phase seed sensitivity study with a shared freeze barrier."""
from pathlib import Path

from promptopt import pipeline
from promptopt.analysis import audit, table
from promptopt.evaluation.evaluator import metrics
from promptopt.io import dump, read
from promptopt.models.local import LocalQwen
from promptopt.tracking.ledger import cost


def plan(base, seeds):
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 or s > 2147483643 for s in seeds):
        raise ValueError("Provide unique optimizer seeds between 0 and 2147483643")
    if (base["model"], base["target_seed"], base["train_seed"], base["search_call_cap"]) != (
            "q25", 1234, 313, 208):
        raise ValueError("Sweep requires q25, target seed 1234, train seed 313 and cap 208")
    return [dict(base, id=f"{base['id']}-seed-{s}", optimizer_seed=s,
                 methods=["baseline", "random", "reflective"]) for s in seeds]


def frozen_stamp(path, cfg, model=None):
    run = read(path / "run.json")
    if run["configuration"] != cfg or (model is not None and run != pipeline.identity(cfg, model)):
        raise ValueError(f"Changed inputs for {path}")
    pipeline.verify_frozen(path, run)
    return read(path / "frozen.json")["sha256"]


def summarize(out: Path):
    """Audit the saved runs without requiring a model or its SQLite cache."""
    records = []
    for cfg in read(out / "plan.json"):
        seed = cfg["optimizer_seed"]
        path = out / str(seed)
        if frozen_stamp(path, cfg) != read(out / "freezes.json")[str(seed)]:
            raise ValueError(f"Changed freeze for {path}")
        _, winners, search, evaluated = audit(path)
        scores = {(m, split): metrics([r for r in evaluated
                                       if r["method"] == m and r["split"] == split])
                  for m in cfg["methods"] for split in ("train", "validation", "test")}
        delta = 100 * (scores["reflective", "test"]["tsr"] - scores["random", "test"]["tsr"])
        for method in cfg["methods"]:
            winner = winners[method]
            record = dict(seed=seed, method=method, winner=winner["winner"],
                          prompt_id=winner["prompt_id"], reflective_minus_random_pp=delta)
            for split in ("train", "validation", "test"):
                for key in ("tsr", "ila"):
                    record[f"{split}_{key}"] = scores[method, split][key]
            for phase, events in (("search", search), ("evaluation", evaluated)):
                batch = [r for r in events if r["method"] == method]
                physical = cost([r for r in batch if not r["cached"]])
                record.update({f"{phase}_calls": len(batch),
                               f"{phase}_physical": physical["calls"],
                               f"{phase}_tokens": physical["input"] + physical["output"],
                               f"{phase}_seconds": physical["seconds"]})
            records.append(record)
    dump(out / "summary.json", records)
    table(out / "summary.csv", records)


def sweep(base, seeds, phase, out: Path, weights: Path, resume=False):
    configs = plan(base, seeds)
    paths = [(out / str(c["optimizer_seed"]), c) for c in configs]
    manifest = out / "plan.json"
    barrier = out / "freezes.json"
    if phase not in ("search", "test"):
        raise ValueError("Choose search or test")
    if manifest.exists():
        if read(manifest) != configs:
            raise ValueError("Sweep plan changed. Use the original seeds and configuration")
        if phase == "search" and not resume:
            raise FileExistsError("Use --resume or choose a fresh --out")
    elif phase == "test":
        raise FileNotFoundError("Run sweep search first")
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Choose an empty sweep directory")
        dump(manifest, configs)

    if phase == "search":
        if barrier.exists() or any((p / "evaluation_started.json").exists() for p, _ in paths):
            if read(barrier) != {p.name: frozen_stamp(p, c) for p, c in paths}:
                raise ValueError("Sweep freeze changed")
            return
        for path, cfg in paths:
            config = path / "config.json"
            if config.exists() and read(config) != cfg:
                raise ValueError(f"Changed configuration for {path}")
            if not config.exists():
                dump(config, cfg)
        model = LocalQwen(base["model"], weights, base["threads"])
        for path, cfg in paths:
            pipeline.search(cfg, model, path, resume)
        dump(barrier, {p.name: frozen_stamp(p, c, model) for p, c in paths})
        return

    stamps = read(barrier)
    pending, completed = [], []
    for path, cfg in paths:
        if read(path / "config.json") != cfg or frozen_stamp(path, cfg) != stamps[path.name]:
            raise ValueError(f"Changed configuration or freeze for {path}")
        marker = path / "evaluation_started.json"
        if marker.exists() and (not resume or read(marker)["freeze"] != stamps[path.name]):
            raise ValueError(f"Check evaluation freeze and use --resume for {path}")
        if (path / "complete.json").exists():
            if not resume:
                raise FileExistsError("Completed evaluation. Use --resume")
            completed.append(path)
        else:
            if not (path / ".state.sqlite").is_file():
                raise FileNotFoundError(f"Missing cache for {path}")
            pending.append((path, cfg))
    if pending:
        model = LocalQwen(base["model"], weights, base["threads"])
        for path, cfg in paths:
            frozen_stamp(path, cfg, model)
    for path in completed:
        audit(path)
    if pending:
        for path, cfg in pending:
            pipeline.final_eval(cfg, model, path, resume)
    summarize(out)
