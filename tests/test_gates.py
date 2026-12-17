import pytest
from promptopt.io import dump, read, digest, write_rows
from promptopt.models.local import chatml, verify
from promptopt.pipeline import verify_frozen, panel
from promptopt.data.tasks import build


def test_freeze_changes(tmp_path):
    settings = dict(configuration={"methods": ["baseline"]})
    path = tmp_path / "raw/search.jsonl"
    data = [{"id": "train-001"}]
    write_rows(path, data)
    freeze = dict(winners={"baseline": {"prompt": "plain"}}, search=digest(data),
                  inputs=digest(settings))
    original = dict(**freeze, sha256=digest(freeze))
    dump(tmp_path / "frozen.json", original)
    assert verify_frozen(tmp_path, settings) == freeze["winners"]
    dump(tmp_path / "frozen.json", dict(**freeze, sha256="wrong"))
    with pytest.raises(ValueError):
        verify_frozen(tmp_path, settings)
    dump(tmp_path / "frozen.json", original)
    write_rows(path, data * 2)
    with pytest.raises(ValueError):
        verify_frozen(tmp_path, settings)


def test_integrity(tmp_path):
    from hashlib import sha256
    path = tmp_path / "not-weights.gguf"
    path.write_bytes(b"abcd")
    info = dict(bytes=4, sha256=sha256(b"abcd").hexdigest())
    verify(path, info)
    for payload in (b"bad", b"size"):
        path.write_bytes(payload)
        with pytest.raises(ValueError):
            verify(path, info)
    assert chatml("s", "u", True).endswith("<think>\n\n</think>\n\n")
    assert "<think>" not in chatml("s", "u", False)


def test_train_groups():
    train = build("train")
    selected = panel(train, 313)
    assert len({t["id"] for t in selected}) == 60
    assert selected == panel(train, 313)
    for size in (12, 24, 36):
        assert len({t["group"] for t in selected[:size]}) == size // 2
        assert {t["split"] for t in selected[:size]} == {"train"}
