import pytest
from promptopt.optimizers.candidates import screen, normalize
from promptopt.optimizers.search import methods
from promptopt.tracking.ledger import Ledger, Branch
from promptopt.data.tasks import build
from promptopt.io import read


class Stub:
    name = "mock"
    info = {"revision": "mock-v1"}

    def __init__(self):
        self.requests = 0

    def generate(self, system, user, role, seed):
        self.requests += 1
        return dict(answer=f"Check order and output only required tokens {seed}." if role == "optimizer" else "",
                    input_tokens=1, output_tokens=1, seconds=0, finish="stop", error=None)


def test_refusals():
    r = dict(answer="Short", error=None, finish="stop")
    assert screen(r, set())[1] == "length"
    r["answer"] = "Return only exactly the requested output."
    assert screen(r, {normalize(r["answer"])})[1] == "duplicate"
    r["answer"] += " apple"
    assert screen(r, set())[1] == "copied_train_word"


def test_replay_budget_and_no_leakage(tmp_path):
    cfg = read("configs/main.json")
    model = Stub()
    for _ in range(2):
        ledger = Ledger(tmp_path / "mock.sqlite", model, "smoke")
        for name, alg in methods().items():
            b = Branch(ledger, name, cfg, {"baseline": 0, "rewrite": 1}.get(name, 208))
            result = alg.run(b, build("train"), build("validation"))
            assert result["cost"]["calls"] == b.cap
            with pytest.raises(ValueError):
                b.ensure(1)
            assert all(r["split"] != "test" for r in b.rows)
        with pytest.raises(ValueError):
            Branch(ledger, "no", cfg, 1).assess("p", [{"split":"test", "query":"sentinel"}], 0)
        if _ == 0:
            previous = model.requests
        assert model.requests == previous
        ledger.close()
