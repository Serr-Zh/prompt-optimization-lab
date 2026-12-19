import json
from pathlib import Path
import sys

import pytest

from promptopt.cli import main
from promptopt.compare import compare
from promptopt.io import read


ROOT = Path("results")


def test_archive_pairs():
    summary = read(ROOT / "metrics/summary.json")
    changes = read(ROOT / "metrics/changed_cases.json")
    for pair in summary["comparisons"]:
        ref, method = pair["reference"], pair["method"]
        result = compare(ROOT, "test", [ref, method])
        for m in (ref, method):
            score = next(s for s in summary["scores"] if s["split"] == "test" and s["method"] == m)
            assert result["scores"][m] == {k: score[k] for k in ("n", "successes", "tsr", "ila")}
        assert result["delta_pp"]["tsr"] == 100 * pair["delta"]
        for unit in ("task", "block"):
            assert result["tsr_delta_ci95_pp"][unit] == [
                100 * pair[unit + "_lo"], 100 * pair[unit + "_hi"]]
        for kind, count in (("fixed", "improved"), ("lost", "regressed")):
            assert len(result["ids"][kind]) == result[count] == pair[count]
            if ref == "baseline":
                assert result["ids"][kind] == sorted(
                    r["id"] for r in changes if r["method"] == method and r["change"] == kind)


def test_compare_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", "promptopt compare --out results --split test "
                        "--methods baseline reflective".split())
    main()
    report = json.loads(capsys.readouterr().out)
    assert "test-007" in report["ids"]["lost"]
    assert report["delta_pp"]["ila"] == pytest.approx(-100 * 3 / 84)


@pytest.mark.parametrize("split,n", [("train", 60), ("validation", 36)])
def test_diagnostics(split, n):
    result = compare(ROOT, split, ["random", "baseline"])
    assert result["scores"]["random"]["n"] == n
    assert result["bootstrap"]["blocks"] == n // 12


@pytest.mark.parametrize("methods", [["baseline"], ["random", "random"], ["baseline", "unknown"]])
def test_bad_methods(methods):
    with pytest.raises(ValueError, match="method"):
        compare(ROOT, "test", methods)
