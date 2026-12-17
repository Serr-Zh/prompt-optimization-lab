"""Comparable optimization arms. No test task is supplied to these classes."""
from dataclasses import dataclass, field
import json
from typing import Protocol
from promptopt.io import prompt, digest
from promptopt.evaluation.evaluator import metrics
from promptopt.optimizers.candidates import normalize, screen
from promptopt.tracking.ledger import Branch, cost


@dataclass
class Candidate:
    text: str
    step: int
    parent: str | None
    status: str
    train: list[dict] = field(default_factory=list)
    validation: list[dict] = field(default_factory=list)
    filtered: bool = False

    def rank(self, validation=False):
        score = metrics(self.validation if validation else self.train)
        return score["tsr"], score["ila"], -len(self.text), -self.step

    def describe(self, winner) -> dict:
        if self is winner:
            reason = "selected" if self.step else "baseline_selected"
        elif self.status not in {"valid", "control"}:
            reason = self.status
        elif self.filtered:
            reason = "eliminated_at_screening"
        elif self.validation:
            reason = "lower_validation_rank"
        elif self.train:
            reason = "outside_train_shortlist"
        else:
            reason = "not_selected"
        return dict(text=self.text, prompt_id=digest(self.text)[:12], step=self.step,
                    parent=self.parent, status=self.status, decision=reason,
                    train=metrics(self.train) if self.train else None,
                    validation=metrics(self.validation) if self.validation else None)


class Optimizer(Protocol):
    def run(self, branch: Branch, train: list[dict], validation: list[dict]) -> dict: ...


def diagnostics(rows: list[dict]) -> str:
    failures = [{"query": r["user"], "output": r["answer"][:120],
                 "violations": [k for k, v in r["checks"].items() if not v]}
                for r in rows if not r["success"]]
    return json.dumps({"counts": metrics(rows)["errors"], "examples": failures[:2]},
                      ensure_ascii=False)


def snapshot(branch: Branch, step: int, leader: Candidate, count: int, note: str) -> dict:
    return dict(step=step, leader=leader.step, n=count, note=note,
                score=metrics(leader.train[:count]), cost=cost(branch.rows))


def finish(branch, candidates, winner, trajectory):
    return dict(method=branch.name, prompt=winner.text, prompt_id=digest(winner.text)[:12],
                winner=winner.step, trajectory=trajectory, cap=branch.cap, cost=cost(branch.rows),
                candidates=[c.describe(winner) for c in candidates])


class Baseline:
    def run(self, branch: Branch, train: list[dict], validation: list[dict]) -> dict:
        base = Candidate(prompt("initial"), 0, None, "control")
        return finish(branch, [base], base, [])


class Rewrite:
    def run(self, branch: Branch, train: list[dict], validation: list[dict]) -> dict:
        base = Candidate(prompt("initial"), 0, None, "control")
        row = branch.propose(prompt("editor"), prompt("rewrite").format(parent=base.text),
                             1, branch.cfg["rewrite_seed"])
        text, status = screen(row, {normalize(base.text)})
        edited = Candidate(text, 1, base.text, status)
        return finish(branch, [base, edited], edited if status == "valid" else base, [])


class Search:
    """Uniform independent sampling or one-parent reflection on a paired panel."""
    reflective = False

    def choose(self, branch: Branch, items: list[Candidate], validation, history):
        eligible = [item for item in items if item.train and not item.filtered]
        finalists = sorted(eligible, key=lambda x: x.rank(), reverse=True)
        for finalist in finalists[:branch.cfg["validation_slots"]]:
            finalist.validation = branch.assess(finalist.text, validation, finalist.step)
        winner = max([x for x in finalists if x.validation], key=lambda x: x.rank(True))
        return finish(branch, items, winner, history)

    def attempt(self, branch: Branch, parent: Candidate, step: int, seen: set[str]):
        if self.reflective:
            query = prompt("reflection").format(parent=parent.text,
                                                feedback=diagnostics(parent.train))
        else:
            query = prompt("candidate_generation").format(parent=parent.text)
        row = branch.propose(prompt("editor"), query, step, branch.cfg["optimizer_seed"]+step)
        text, status = screen(row, seen)
        if status == "valid":
            seen.add(normalize(text))
        return Candidate(text, step, parent.text, status)

    def run(self, branch: Branch, train: list[dict], validation: list[dict]) -> dict:
        cfg = branch.cfg
        n = cfg["uniform_examples"]
        base = Candidate(prompt("initial"), 0, None, "control")
        base.train = branch.assess(base.text, train[:cfg["halving_final"]], 0)[:n]
        seen, items, leader = {normalize(base.text)}, [base], base
        history = [snapshot(branch, 0, base, n, "initial")]
        for step in range(1, cfg["proposals"]+1):
            item = self.attempt(branch, leader if self.reflective else base, step, seen)
            items.append(item)
            if item.status == "valid":
                item.train = branch.assess(item.text, train[:n], step)
                if item.rank() > leader.rank():
                    leader = item
            history.append(snapshot(branch, step, leader, n, item.status))
        return self.choose(branch, items, validation, history)


class Reflective(Search):
    reflective = True


def methods():
    from promptopt.optimizers.halving import Halving
    return {"baseline": Baseline(), "rewrite": Rewrite(), "random": Search(),
            "reflective": Reflective(), "halving": Halving()}
