import sys
from types import SimpleNamespace

import pytest

from promptopt import pipeline, sweep
from promptopt.io import read, rows
from test_search import Stub


@pytest.fixture
def study(tmp_path, monkeypatch):
    cfg = read("configs/main.json")
    model = Stub()
    model.name = "q25"
    model.info = dict(model.info, sha256="test-only")
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(__version__="stub"))
    monkeypatch.setattr(sweep, "LocalQwen", lambda *args: model)

    def run(phase="search", resume=False, seeds=(5700, 6700)):
        sweep.sweep(cfg, seeds, phase, tmp_path, tmp_path, resume)

    return run, model


def test_separate_runs_and_replay(study, tmp_path, monkeypatch):
    run, model = study
    load = pipeline.load

    def guarded(split):
        assert split != "test"
        return load(split)

    monkeypatch.setattr(pipeline, "load", guarded)
    run()
    requests = model.requests
    run(resume=True)
    assert model.requests == requests
    for seed in ("5700", "6700"):
        path = tmp_path / seed
        assert (path / ".state.sqlite").exists()
        cfg = read(path / "config.json")
        assert cfg["id"].endswith(seed) and cfg["optimizer_seed"] == int(seed)
        events = rows(path / "raw/search.jsonl")
        assert all(r["split"] != "test" for r in events)
        for method in ("random", "reflective"):
            assert sum(r["method"] == method for r in events) == 208
    with pytest.raises(ValueError):
        run("test", seeds=(5700,))
    with pytest.raises(FileExistsError):
        run()
    monkeypatch.setattr(pipeline, "load", load)
    run("test")
    before = model.requests
    run("test", resume=True)
    assert model.requests == before
    summary = read(tmp_path / "summary.json")
    assert len(summary) == 6 and all(r["evaluation_calls"] == 180 for r in summary)
    assert sum(r["search_physical"] + r["evaluation_physical"] for r in summary) == before


@pytest.mark.parametrize("file", ["frozen.json", "raw/search.jsonl", ".state.sqlite"])
def test_second_seed_blocks_first(study, tmp_path, file):
    run, model = study
    run()
    before = model.requests
    (tmp_path / "6700" / file).unlink()
    with pytest.raises(FileNotFoundError):
        run("test")
    assert model.requests == before
    assert not (tmp_path / "5700/evaluation_started.json").exists()


def test_interrupted_search(study, tmp_path, monkeypatch):
    run, model = study
    generate = model.generate

    def interrupt(*args):
        if model.requests == 10:
            raise RuntimeError("interrupted")
        return generate(*args)

    monkeypatch.setattr(model, "generate", interrupt)
    with pytest.raises(RuntimeError):
        run()
    with pytest.raises(FileNotFoundError):
        run("test")
    monkeypatch.setattr(model, "generate", generate)
    run(resume=True)
    assert model.requests == sum(not r["cached"] for s in ("5700", "6700")
                                 for r in rows(tmp_path / s / "raw/search.jsonl"))


def test_duplicate_seeds(study):
    with pytest.raises(ValueError, match="unique"):
        study[0](seeds=(5700, 5700))


def test_resume_second_evaluation(study, tmp_path, monkeypatch):
    run, model = study
    run()
    evaluate = pipeline.final_eval

    def stop_second(cfg, backend, path, resume):
        if path.name == "6700":
            raise RuntimeError("interrupted")
        evaluate(cfg, backend, path, resume)

    monkeypatch.setattr(pipeline, "final_eval", stop_second)
    with pytest.raises(RuntimeError):
        run("test")
    first = tmp_path / "5700/raw/evaluation.jsonl"
    before = first.stat().st_mtime_ns
    monkeypatch.setattr(pipeline, "final_eval", evaluate)
    run("test", resume=True)
    assert first.stat().st_mtime_ns == before
    assert (tmp_path / "6700/complete.json").is_file()
