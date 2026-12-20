from collections import Counter
from itertools import combinations
import pytest

from promptopt.data.tasks import FORMATS, LEXICON
from promptopt.extension import (
    ROOT, balanced, candidates, copy_grammar, example, grammar, panel, rank,
    run_batch, validate,
)
from promptopt.extension_data import tasks, VOCAB
from promptopt.io import rows


def test_disjoint_data():
    old = set(" ".join(LEXICON.values()).split())
    vocab = [set(v.split()) for v in VOCAB.values()]
    assert old.isdisjoint(set.union(*vocab))
    assert all(a.isdisjoint(b) for a, b in combinations(vocab, 2))
    for split, size in zip(VOCAB, [48, 144, 96, 480], strict=True):
        data = tasks(split)
        assert data == rows(ROOT / "data" / f"{split}.jsonl")
        assert len({tuple(sorted(t["words"])) for t in data}) == len(data) == size
        cells = Counter((t["kind"], len(t["words"]), t["upper"], t["reverse"]) for t in data)
        assert len(cells) == 48 and set(cells.values()) == {size//48}


def test_selection_panels():
    for batch, n in [(panel(), 24), (balanced("validation"), 48)]:
        assert len(batch) == n
        assert set(Counter(t["kind"] for t in batch).values()) == {n//6}
        for key in ["upper", "reverse"]:
            assert sum(t[key] for t in batch) == n//2
        assert sum(len(t["words"]) == 3 for t in batch) == n//2
    assert not {t["id"] for t in tasks("train")[:48]} & {t["id"] for t in panel()}
    with pytest.raises(ValueError):
        example(tasks("test")[0])
    bank = candidates()
    for name, count in [("six", 6), ("twelve", 12)]:
        assert bank[name].startswith(bank["author"])
        assert bank[name].count("Request:") == count


def test_decoder_inputs():
    for split in VOCAB:
        for t in tasks(split):
            q = t["query"]
            assert FORMATS[t["kind"]] in q
            syntax = grammar(q)
            assert "[a-zA-Z]+" in syntax
            restricted = copy_grammar(q)
            for w in t["words"]:
                assert f'"{w}"' in restricted and f'"{w.upper()}"' in restricted
            assert copy_grammar(q.replace("uppercase", "lowercase").replace(
                "reverse order", "original order")) == restricted
    with pytest.raises(ValueError):
        copy_grammar("unknown")


def test_resume_and_audit(monkeypatch, tmp_path):
    monkeypatch.setattr("promptopt.extension.ROOT", tmp_path)

    class Stub:
        def answer(self, system, query, syntax):
            return dict(answer="bad", finish="stop", seconds=0., input_tokens=1, output_tokens=1)

    data = panel()[:2]
    run_batch(Stub(), "author", "train", "a", data[:1])
    batch = run_batch(Stub(), "author", "train", "a", data)
    assert len(batch) == 2
    assert rank(batch, "a") > rank(batch, "aa")
    with pytest.raises(ValueError):
        run_batch(Stub(), "author", "train", "b", data)
    batch[0]["success"] = True
    with pytest.raises(ValueError):
        validate(batch, "author", "a", data)
