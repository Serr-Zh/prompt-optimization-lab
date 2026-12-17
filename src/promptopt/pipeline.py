"""Run, resume, freeze, then (separately) evaluate generalization."""
import hashlib
import logging
import random
from pathlib import Path
from promptopt.data.tasks import load
from promptopt.io import read, dump, digest, write_rows
from promptopt.models.local import PARAMETERS, Backend
from promptopt.optimizers.search import methods
from promptopt.tracking.ledger import Ledger, Branch

LOG = logging.getLogger("promptopt")


def panel(tasks: list[dict], seed: int) -> list[dict]:
    blocks = [tasks[i:i+12] for i in range(0, len(tasks), 12)]
    random.Random(seed).shuffle(blocks)
    return [task for block in blocks for task in block]


def identity(cfg: dict, backend: Backend) -> dict:
    import llama_cpp
    paths = sorted(Path("prompts").glob("*.txt")) + [Path("data/processed/manifest.json")]
    return dict(configuration=cfg, model=backend.info, parameters=PARAMETERS,
                backend_version=llama_cpp.__version__,
                inputs={p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def search(cfg: dict, backend: Backend, out: Path, resume: bool = False) -> dict:
    inputs = identity(cfg, backend)
    manifest = out / "run.json"
    if manifest.exists():
        if not resume:
            raise FileExistsError("Use --resume or choose a fresh --out")
        if read(manifest) != inputs:
            raise ValueError("Changed inputs: start a new experiment")
        if (out / "frozen.json").exists():
            return verify_frozen(out, inputs)
        if not (out / ".state.sqlite").exists():
            raise FileNotFoundError("Partial run has no cache; start with a fresh --out")
    dump(manifest, inputs)
    ledger = Ledger(out / ".state.sqlite", backend, cfg["id"])
    winners = {}
    try:
        train = panel(load("train"), cfg["train_seed"])
        validation = load("validation")
        for method in cfg["methods"]:
            if method not in methods():
                raise ValueError(f"Unsupported method: {method}")
            LOG.info("Selection: %s", method)
            cap = {"baseline": 0, "rewrite": 1}.get(method, cfg["search_call_cap"])
            branch = Branch(ledger, method, cfg, cap)
            result = methods()[method].run(branch, train, validation)
            dump(out / "trajectories" / f"{method}.json", result)
            winners[method] = {k: result[k] for k in ["prompt_id", "prompt", "winner"]}
            path = out / "best_prompts" / f"{method}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(result["prompt"] + "\n", encoding="utf-8")
            write_rows(out / "raw/search.jsonl", ledger.events)
            LOG.info("%s: winner=%s, calls=%s", method, result["winner"], result["cost"]["calls"])
        frozen = dict(inputs=digest(inputs), winners=winners,
                      search=digest(ledger.events))
        dump(out / "frozen.json", dict(**frozen, sha256=digest(frozen)))
        return winners
    finally:
        ledger.close()


def verify_frozen(out: Path, inputs: dict) -> dict:
    from promptopt.io import rows
    frozen = read(out / "frozen.json")
    stamp = frozen.pop("sha256")
    if (digest(frozen) != stamp or frozen["inputs"] != digest(inputs)
            or frozen["search"] != digest(rows(out / "raw/search.jsonl"))
            or list(frozen["winners"]) != inputs["configuration"]["methods"]):
        raise ValueError("Frozen experiment does not match the saved search")
    return frozen["winners"]


def final_eval(cfg: dict, backend: Backend, out: Path, resume: bool = False):
    inputs = identity(cfg, backend)
    winners = verify_frozen(out, inputs)
    if (out / "complete.json").exists():
        if resume:
            return
        raise FileExistsError("Final evaluation already completed")
    marker = out / "evaluation_started.json"
    if marker.exists() and not resume:
        raise FileExistsError("Evaluation already started; use --resume")
    dump(marker, {"freeze": read(out / "frozen.json")["sha256"]})
    ledger = Ledger(out / ".state.sqlite", backend, cfg["id"])
    try:
        for split in ("train", "validation", "test"):
            phase = "test" if split == "test" else "diagnostic"
            tasks = load(split)
            for method, winner in winners.items():
                LOG.info("Frozen evaluation: %s × %s", method, split)
                for task in tasks:
                    ledger.invoke(method=method, phase=phase, step=winner["winner"],
                                  system=winner["prompt"], user=task["query"], task=task,
                                  role="target", seed=cfg["target_seed"])
                write_rows(out / "raw/evaluation.jsonl", ledger.events)
        dump(out / "complete.json", {"digest": digest(ledger.events), "n": len(ledger.events),
                                     "freeze": read(marker)["freeze"]})
    finally:
        ledger.close()
