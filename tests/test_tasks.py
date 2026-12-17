import json
import pytest
from collections import Counter
from promptopt.data.tasks import FORMATS, SIZES, build, load, prepare
from promptopt.evaluation.evaluator import evaluate, metrics


def render(t):
    xs = t["words"][::-1] if t["reverse"] else t["words"]
    if t["upper"]:
        xs = [x.upper() for x in xs]
    return {"json": json.dumps(xs), "csv": ",".join(xs), "lines": "\n".join(xs),
            "bullets": "\n".join("- " + x for x in xs), "pipes": "|".join(xs),
            "brackets": "".join("[" + x + "]" for x in xs)}[t["kind"]]


def test_data(tmp_path):
    a = prepare(tmp_path)
    assert a == prepare(tmp_path)
    for name, size in SIZES.items():
        rows = load(name, tmp_path)
        assert Counter(t["kind"] for t in rows) == {k: size // 6 for k in FORMATS}
        assert set(Counter(t["group"] for t in rows).values()) == {2}
        assert len({tuple(sorted(t["words"])) for t in rows}) == size
    (tmp_path / "pilot.jsonl").write_bytes(b"bad")
    with pytest.raises(ValueError):
        load("pilot", tmp_path)


@pytest.mark.parametrize("task", build("pilot") + build("train"))
def test_oracles(task):
    s = render(task)
    assert all(evaluate(task, s).values())
    assert all(evaluate(task, " \n"+s.replace("\n", "\r\n")+"\n").values())
    assert not evaluate(task, s.swapcase())["case"]
    assert not evaluate(task, render(dict(task, reverse=not task["reverse"])))["sequence"]
    assert not evaluate(task, "Answer: " + s)["format"]
    assert not any(evaluate(task, "").values())


def test_json_and_metrics():
    t = dict(kind="json", reverse=False, upper=False, words=["sun", "moon"])
    assert all(evaluate(t, '["sun", "moon"]').values())
    for bad in ['["sun", "moon",]', '"sun moon"', '["sun","moon",2]', '~~~["sun","moon"]~~~']:
        assert not evaluate(t, bad)["format"]
    r = metrics([{"checks": evaluate(t, '["sun", "moon"]')},
                 {"checks": evaluate(t, '["SUN", "moon"]')}])
    assert r["tsr"] == .5 and r["ila"] == pytest.approx(5/6)
    with pytest.raises(ValueError):
        metrics([])
