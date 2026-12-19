import csv
from pathlib import Path

from promptopt.error_report import LABELS, generate
from promptopt.io import read


def test_error_report(tmp_path):
    generate(tmp_path)
    root = Path("docs/error_analysis")
    for name in ("groups.csv", "tradeoffs.csv"):
        assert (tmp_path / name).read_bytes() == (root / name).read_bytes()
    for name in ("delta.png", "errors.png"):
        assert (tmp_path / name).stat().st_size > 1000
    with (tmp_path / "groups.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 75
    groups = {(r["group"], r["method"]): r for r in rows}
    summary = read("results/metrics/summary.json")
    for item in summary["errors"]:
        r = groups[LABELS[item["family"]], item["method"]]
        for k in ("n", "successes", "tsr", "ila", "bad_format", "bad_case", "bad_sequence"):
            assert float(r[k]) == item[k]
        assert int(r["fixed"]) == item["fixes"]
        assert int(r["lost"]) == item["losses"]
    for row in rows:
        base = groups[row["group"], "baseline"]
        for rule in ("format", "sequence", "case"):
            assert int(row["bad_" + rule]) == (int(base["bad_" + rule])
                                               - int(row["fixed_" + rule])
                                               + int(row["lost_" + rule]))
