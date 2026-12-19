import pytest

from promptopt.sensitivity import calculate


def test_seed_contrasts_and_ranges():
    scores, pairs, ranges, changes = calculate()
    assert [s["successes"] for s in scores] == [14, 16, 13, 12, 15, 16, 12, 14, 13]
    assert [p["tsr_pp"] for p in pairs] == pytest.approx([-300/84, 100/84, -100/84])
    assert [p["ila_pp"] for p in pairs] == pytest.approx([-1300/252, 0, 100/252])
    assert all(p["lo_pp"] <= 0 <= p["hi_pp"] for p in pairs)
    assert [r["tsr_span_pp"] for r in ranges if r["scope"] == "windows"] == pytest.approx(
        [0, 100/84, 300/84])
    assert sum(c["method"] == "random" for c in changes) == 9
    assert sum(c["method"] == "reflective" for c in changes) == 7
