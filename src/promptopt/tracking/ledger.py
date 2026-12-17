"""Deterministic replay with transactional response caching per experiment."""
import sqlite3
import json
from pathlib import Path
from promptopt.io import digest
from promptopt.models.local import Backend
from promptopt.evaluation.evaluator import evaluate


def cost(rows: list[dict]) -> dict:
    return {"calls": len(rows),
            "target": sum(r["role"] == "target" for r in rows),
            "optimizer": sum(r["role"] == "optimizer" for r in rows),
            "input": sum(r["input_tokens"] for r in rows),
            "output": sum(r["output_tokens"] for r in rows),
            "seconds": sum(r["seconds"] for r in rows),
            "physical_calls": sum(not r["cached"] for r in rows),
            "technical_failures": sum(bool(r["error"]) for r in rows)}


class Ledger:
    """The first event pays physical cost. All logical calls count toward the cap."""
    def __init__(self, path: Path, model: Backend, run_id: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model, self.run_id = model, run_id
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache "
                        "(key TEXT PRIMARY KEY, first_event TEXT, response TEXT)")
        self.events: list[dict] = []

    def close(self):
        self.db.close()

    def invoke(self, *, method: str, phase: str, step: int, system: str, user: str,
               role: str, seed: int, task: dict | None = None) -> dict:
        if phase == "search" and task and task["split"] not in {"train", "validation"}:
            raise ValueError("Only Train and Validation may be accessed in search")
        key = digest([self.run_id, self.model.info, role, system, user, seed])
        uid = digest([key, phase, method, step, task["id"] if task else "proposal"])
        result = self.db.execute("SELECT first_event, response FROM cache WHERE key=?",
                                 (key,)).fetchone()
        if result is None:
            measured = self.model.generate(system, user, role, seed)
            with self.db:
                self.db.execute("INSERT INTO cache VALUES (?, ?, ?)",
                                (key, uid, json.dumps(measured)))
            first = uid
        else:
            first, serialized = result
            measured = json.loads(serialized)
        record = dict(experiment=self.run_id, phase=phase, method=method, step=step,
                      role=role, model=self.model.name, revision=self.model.info["revision"],
                      seed=seed, event=uid, source_event=first, cached=first != uid,
                      prompt_id=digest(system)[:12], system=system, user=user, **measured)
        if task:
            checks = evaluate(task, measured["answer"] if not measured["error"] else "")
            record.update(id=task["id"], kind=task["kind"], group=task["group"],
                          split=task["split"], checks=checks, success=all(checks.values()))
        else:
            record.update(id=f"proposal-{step}", split="optimizer")
        self.events.append(record)
        return record


class Branch:
    """Local limit for a method; separate from actual shared machine cost."""
    def __init__(self, ledger: Ledger, name: str, cfg: dict, cap: int):
        self.ledger, self.name, self.cfg, self.cap = ledger, name, cfg, cap
        self.start = len(ledger.events)

    @property
    def rows(self) -> list[dict]:
        return self.ledger.events[self.start:]

    def ensure(self, count: int):
        if len(self.rows) + count > self.cap:
            raise ValueError(f"{self.name}: budget exceeded before requesting {count} calls")

    def assess(self, text: str, tasks: list[dict], step: int) -> list[dict]:
        self.ensure(len(tasks))
        return [self.ledger.invoke(method=self.name, phase="search", step=step, system=text,
                                   user=t["query"], role="target", task=t,
                                   seed=self.cfg["target_seed"]) for t in tasks]

    def propose(self, system: str, user: str, step: int, seed: int) -> dict:
        self.ensure(1)
        return self.ledger.invoke(method=self.name, phase="search", role="optimizer",
                                  step=step, system=system, user=user, seed=seed)
