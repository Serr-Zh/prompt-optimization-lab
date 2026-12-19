from promptopt.budget import calculate


def test_search_returns_and_tokens():
    steps, branches, screening = calculate()
    fixed = [b for b in branches if b["method"] != "halving"]
    assert len(fixed) == 6 and all(b["earliest_peak_tsr"] <= 2 for b in fixed)
    assert sum(b["late_tokens"] for b in fixed) == 20936
    assert sum(b["attempt_tokens"] for b in fixed) == 42162
    for b in branches:
        path = [s for s in steps if (s["seed"], s["method"]) == (b["seed"], b["method"])]
        assert sum(p["step_tokens"] for p in path) + b["validation_tokens"] == b["logical_tokens"]
        assert b["physical_tokens"] <= b["logical_tokens"]
        if b["method"] == "halving":
            assert [s["n"] for s in path] == [12, 12, 12, 12, 12, 36]
            assert path[-1]["candidate_tsr"] is None
            continue
        assert all(p["n"] == 24 for p in path)
        assert path[2]["leader_tsr"] == path[-1]["leader_tsr"]
        if not b["extra_successes"]:
            assert b["tokens_per_extra_success"] is None
    assert [r["step"] for r in screening if r["promoted"]] == [1, 4]
    assert [r["random_24"] for r in screening] == [6, 6, 5, 6]
