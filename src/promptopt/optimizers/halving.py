"""Two-stage budget allocation using exactly the independent proposal pool."""
from promptopt.io import prompt
from promptopt.optimizers.candidates import normalize
from promptopt.optimizers.search import Candidate, Search, snapshot
from promptopt.tracking.ledger import Branch


class Halving(Search):
    def run(self, branch: Branch, train: list[dict], validation: list[dict]) -> dict:
        cfg = branch.cfg
        first, final = cfg["halving_initial"], cfg["halving_final"]
        base = Candidate(prompt("initial"), 0, None, "control")
        base.train = branch.assess(base.text, train[:final], 0)
        seen, items = {normalize(base.text)}, [base]
        history = [snapshot(branch, 0, base, first, "initial")]
        for step in range(1, cfg["proposals"]+1):
            item = self.attempt(branch, base, step, seen)
            items.append(item)
            if item.status == "valid":
                item.train = branch.assess(item.text, train[:first], step)
            pool = [c for c in items if c.train]
            leader = max(pool, key=lambda x: Candidate(x.text, x.step, x.parent, x.status,
                                                        x.train[:first]).rank())
            history.append(snapshot(branch, step, leader, first, item.status))
        ranked = sorted([c for c in items[1:] if c.train], key=lambda x: x.rank(), reverse=True)
        for i, item in enumerate(ranked):
            if i < cfg["halving_survivors"]:
                item.train.extend(branch.assess(item.text, train[first:final], item.step))
            else:
                item.filtered = True
        winner = max([c for c in items if c.train and not c.filtered], key=lambda x: x.rank())
        history.append(snapshot(branch, cfg["proposals"]+1, winner, final, "promotion"))
        return self.choose(branch, items, validation, history)
