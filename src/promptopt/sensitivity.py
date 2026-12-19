"""Descriptive seed sensitivity on the same 84 Test IDs."""
from pathlib import Path

from matplotlib.figure import Figure

from promptopt.analysis import audit, table
from promptopt.evaluation.evaluator import metrics
from promptopt.evaluation.statistics import contrast

RUNS = {4700: Path("results"), 5700: Path("experiments/seed-sweep/5700"),
        6700: Path("experiments/seed-sweep/6700")}
METHODS = ("baseline", "random", "reflective")
COLORS = ("#62748a", "#00796b", "#ae4c15")
LABELS = ["4700 · Linux", "5700 · Windows", "6700 · Windows"]


def calculate():
    scores, pairs, ranges = [], [], []
    batches = {}
    for seed, path in RUNS.items():
        cfg, frozen, _, evaluation = audit(path)
        if cfg["optimizer_seed"] != seed:
            raise ValueError(f"Unexpected optimizer seed in {path}")
        for method in METHODS:
            batch = [r for r in evaluation if r["split"] == "test" and r["method"] == method]
            batches[seed, method] = batch
            score = metrics(batch)
            scores.append(dict(seed=seed, method=method, prompt_id=frozen[method]["prompt_id"],
                               n=score["n"], successes=score["successes"],
                               tsr=score["tsr"], ila=score["ila"]))
        left, right = batches[seed, "reflective"], batches[seed, "random"]
        pair = contrast(left, right, cfg["bootstrap_samples"], cfg["bootstrap_seed"])
        pairs.append(dict(seed=seed, ila_pp=100 * (metrics(left)["ila"] - metrics(right)["ila"]),
                          tsr_pp=100 * pair["delta"], fixed=pair["improved"], lost=pair["regressed"],
                          lo_pp=100 * pair["block_lo"], hi_pp=100 * pair["block_hi"]))

    for method in METHODS:
        for scope, seeds in (("windows", (5700, 6700)), ("all", tuple(RUNS))):
            row = dict(method=method, scope=scope)
            for key in ("tsr", "ila"):
                values = [s[key] for s in scores if s["method"] == method and s["seed"] in seeds]
                row[key + "_min"] = min(values)
                row[key + "_max"] = max(values)
                row[key + "_span_pp"] = 100 * (max(values) - min(values))
            ranges.append(row)
    changes = []
    for method in METHODS:
        before = {r["id"]: r["success"] for r in batches[5700, method]}
        for r in batches[6700, method]:
            if before[r["id"]] != r["success"]:
                changes.append(dict(method=method, id=r["id"], change="fixed" if r["success"] else "lost"))
    return scores, pairs, ranges, changes


def generate(dest=Path("docs/sensitivity")):
    scores, pairs, ranges, changes = calculate()
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("scores", scores), ("pairs", pairs), ("ranges", ranges), ("changes", changes)):
        table(dest / f"{name}.csv", data)

    fig = Figure(figsize=(10, 4.2), layout="constrained")
    for ax, metric in zip(fig.subplots(1, 2), ("tsr", "ila")):
        ax.axvspan(-.5, .5, color="#f0f3f6")
        for j, method in enumerate(METHODS):
            values = [100 * s[metric] for s in scores if s["method"] == method]
            ax.scatter([i + (j-1)*.19 for i in range(3)], values, s=72, color=COLORS[j],
                       label=method.title(), zorder=3)
        ax.set(xticks=range(3), xticklabels=LABELS, xlim=(-.5, 2.5), ylabel=metric.upper() + ", %")
        ax.grid(axis="y", alpha=.25)
        ax.margins(y=.16)
        ax.spines[["top", "right"]].set_visible(False)
    fig.axes[0].legend(loc="lower center", bbox_to_anchor=(1.03, 1.01), ncol=3, frameon=False)
    fig.savefig(dest / "scores.png", dpi=150)

    fig = Figure(figsize=(8, 3.1), layout="constrained")
    ax = fig.subplots()
    ax.axvline(0, color="#657388", ls="--")
    for i, row in enumerate(pairs):
        color = COLORS[0 if i == 0 else 1]
        ax.plot([row["lo_pp"], row["hi_pp"]], [i, i], lw=3, color=color)
        ax.scatter(row["tsr_pp"], i, color=color, s=75, zorder=3)
        ax.text(row["tsr_pp"], i-.19, f'{row["tsr_pp"]:+.2f}', ha="center", color=color)
    ax.set(yticks=range(3), yticklabels=LABELS, ylim=(2.5, -.6),
           xlabel="Разность TSR, п. п.   ·   95%-е интервалы по блокам задач")
    ax.set_title("Reflective − Random на Test", loc="left", weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(dest / "pairs.png", dpi=150)


if __name__ == "__main__":
    generate()
