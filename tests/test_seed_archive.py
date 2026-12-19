"""Reproduce the two archived seeds offline, including the paired deltas."""
from pathlib import Path
import shutil

from promptopt.io import read
from promptopt.sweep import plan, summarize


def test_seed_archive(tmp_path):
    source = Path("experiments/seed-sweep")
    dest = tmp_path / "copy"
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("summary.*"))
    configs = plan(read("configs/main.json"), [5700, 6700])
    assert read(dest / "plan.json") == configs
    for cfg in configs:
        path = dest / str(cfg["optimizer_seed"])
        assert read(path / "config.json") == cfg
        frozen = read(path / "frozen.json")
        assert read(path / "evaluation_started.json")["freeze"] == frozen["sha256"]
        for m, winner in frozen["winners"].items():
            text = (path / "best_prompts" / f"{m}.txt").read_text(encoding="utf-8")
            assert text == winner["prompt"] + "\n"
    summarize(dest)
    assert read(dest / "summary.json") == read(source / "summary.json")
    assert (dest / "summary.csv").read_bytes() == (source / "summary.csv").read_bytes()
