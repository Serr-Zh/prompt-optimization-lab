from pathlib import Path
import shutil
import pytest
from promptopt.analysis import audit
from promptopt.io import read
from promptopt.transfer import summarize


@pytest.mark.skipif(not Path("results/complete.json").exists(), reason="No archived run")
def test_published_main_run():
    cfg, frozen, search, evaluated = audit(Path("results"))
    assert set(frozen) == set(cfg["methods"])
    assert len(evaluated) == 900
    assert len(search) == 625
    assert sum(not row["cached"] for row in search + evaluated) == 1077


@pytest.mark.skipif(not Path("results/transfer/complete.json").exists(), reason="No transfer run")
def test_transfer_from_archived_answers_without_weights(tmp_path):
    root = Path("results")
    files = ("frozen.json", "run.json", "raw/search.jsonl",
             "transfer/complete.json", "transfer/run.json", "transfer/responses.jsonl")
    for rel in files:
        (tmp_path / rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / rel, tmp_path / rel)
    expected = read(root / "transfer/summary.json")
    assert summarize(tmp_path) == expected
    assert sum(r["calls"] for r in expected["scores"]) == 168
