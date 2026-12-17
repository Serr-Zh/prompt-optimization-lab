import pytest
from promptopt.evaluation.statistics import contrast, bootstrap


def test_paired_statistics():
    x = [{"id": str(i), "group": f"test-{i//2}-csv", "success": i < 2} for i in range(4)]
    y = [dict(r, success=False) for r in x]
    c = contrast(x, y[::-1], 500, 33)
    assert c == contrast(x, y, 500, 33)
    assert c["improved"] == 2 and c["regressed"] == 0
    assert c["blocks"] == 2 and c["delta"] == .5
    assert c["block_lo"] == 0 and c["block_hi"] == 1
    assert contrast(x, x, 500, 4)["task_hi"] == 0
    with pytest.raises(ValueError):
        contrast(x, y[:-1], 10, 4)
    with pytest.raises(ValueError):
        bootstrap([1, 0, 1], ["a", "a", "b"], 10, 4)


def test_pareto():
    from promptopt.figures import frontier
    assert frontier([(0, .1), (12, .1), (13, .2), (20, .15), (13, .2)]) == [True, False, True, False, True]
