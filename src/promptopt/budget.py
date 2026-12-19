"""Reconstruct search costs and quality using only frozen search logs."""
from pathlib import Path

from matplotlib.figure import Figure

from promptopt.analysis import table
from promptopt.evaluation.evaluator import metrics
from promptopt.io import read, rows
from promptopt.pipeline import verify_frozen
from promptopt.sensitivity import RUNS
from promptopt.tracking.ledger import cost


def tokens(events):
    return sum(r["input_tokens"] + r["output_tokens"] for r in events)


def trace(seed, method, events, trail, winner):
    """Match each recorded checkpoint to its chronological prefix, before Validation."""
    points = []
    previous = 0
    for snap in trail["trajectory"]:
        k, n = snap["step"], snap["n"]
        cutoff = snap["cost"]["calls"]
        prefix = events[:cutoff]
        if cost(prefix) != snap["cost"] or any(r["split"] == "validation" for r in prefix):
            raise ValueError(f"Bad search prefix: {seed}/{method}/{k}")
        panel = [r["id"] for r in prefix if r["split"] == "train" and r["step"] == 0][:n]

        def score(step):
            batch = [r for r in prefix if r["step"] == step and r["split"] == "train"][:n]
            if len(batch) != n or [r["id"] for r in batch] != panel:
                raise ValueError("Mismatched Train panels")
            return metrics(batch)

        leader = score(snap["leader"])
        if leader != snap["score"]:
            raise ValueError("Leader does not match the saved answers")
        # Promotion extends two earlier candidates. It is not a fifth proposal.
        candidate = None if snap["note"] == "promotion" else score(k)
        points.append(dict(seed=seed, method=method, step=k, stage=snap["note"], n=n,
                           leader=snap["leader"], leader_successes=leader["successes"],
                           leader_tsr=leader["tsr"], leader_ila=leader["ila"],
                           candidate_successes=candidate and candidate["successes"],
                           candidate_tsr=candidate and candidate["tsr"],
                           candidate_ila=candidate and candidate["ila"],
                           calls=cutoff, tokens=tokens(prefix),
                           step_tokens=tokens(prefix[previous:])))
        previous = cutoff

    if cost(events) != trail["cost"] or trail["winner"] != winner["winner"]:
        raise ValueError("Inconsistent branch totals or winner")
    last = points[-1]
    result = dict(seed=seed, method=method, train_leader=last["leader"],
                  validation_winner=winner["winner"], calls=len(events),
                  logical_tokens=tokens(events), physical_tokens=tokens([r for r in events if not r["cached"]]),
                  validation_tokens=tokens(events[previous:]))
    if method != "halving":
        gain = last["leader_successes"] - points[0]["leader_successes"]
        first = next(p for p in points if p["leader_successes"] == last["leader_successes"])
        spent = last["tokens"] - points[0]["tokens"]
        result.update(extra_successes=gain, earliest_peak_tsr=first["step"],
                      attempt_tokens=spent, late_tokens=last["tokens"] - points[2]["tokens"],
                      tokens_per_extra_success=spent / gain if gain else None)
    return points, result


def calculate():
    steps, branches, screening = [], [], []
    for seed, path in RUNS.items():
        run = read(path / "run.json")
        frozen = verify_frozen(path, run)
        search = rows(path / "raw/search.jsonl")
        if run["configuration"]["optimizer_seed"] != seed or any(
                r["phase"] != "search" or r["split"] == "test" for r in search):
            raise ValueError(f"Unexpected search data in {path}")
        for method in ("random", "reflective", "halving"):
            if method not in frozen:
                continue
            events = [r for r in search if r["method"] == method]
            trail = read(path / "trajectories" / f"{method}.json")
            points, result = trace(seed, method, events, trail, frozen[method])
            steps.extend(points)
            branches.append(result)
            if method == "halving":
                for k in range(1, 5):
                    def batch(arm, split):
                        return [r for r in search if r["method"] == arm and r["step"] == k
                                and r["split"] == split]
                    h, r = batch("halving", "train"), batch("random", "train")
                    if [(x["id"], x["system"], x["checks"]) for x in h[:12]] != [
                            (x["id"], x["system"], x["checks"]) for x in r[:12]]:
                        raise ValueError("Different proposal or screening panel")
                    validation = batch("halving", "validation")
                    screening.append(dict(step=k, prompt_id=h[0]["prompt_id"],
                                          screen_12=metrics(h[:12])["successes"],
                                          random_24=metrics(r)["successes"],
                                          promoted=len(h) == 36,
                                          halving_36=metrics(h)["successes"] if len(h) == 36 else None,
                                          validation_36=metrics(validation)["successes"] if validation else None))
    return steps, branches, screening


def generate(dest=Path("docs/budget")):
    steps, branches, screening = calculate()
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("steps", steps), ("branches", branches), ("screening", screening)):
        table(dest / f"{name}.csv", data)
    fig = Figure(figsize=(10, 5.8), layout="constrained")
    axes = fig.subplots(2, 3, sharey=True)
    for row, method in enumerate(("random", "reflective")):
        for col, seed in enumerate(RUNS):
            ax = axes[row, col]
            series = [p for p in steps if p["seed"] == seed and p["method"] == method]
            ax.bar(range(5), [p["candidate_successes"] for p in series], color="#add5dc",
                   width=.65, label="Кандидат")
            ax.plot(range(5), [p["leader_successes"] for p in series], color="#883d14",
                    marker="o", lw=2, label="Лидер Train")
            ax.set(ylim=(0, 8), yticks=range(0, 9, 2), xticks=range(5))
            ax.set_title(f"{method.title()} · {seed}", loc="left", weight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            if not col:
                ax.set_ylabel("Успехи из 24")
    fig.supxlabel("Номер предложения   ·   0 — исходная инструкция")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(dest / "train.png", dpi=150)


if __name__ == "__main__":
    generate()
