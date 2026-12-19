"""Rebuild descriptive Test tables and figures from the audited main run."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure

from promptopt.analysis import audit, table
from promptopt.data.tasks import FORMATS, load
from promptopt.evaluation.evaluator import metrics

RULES = ("format", "sequence", "case")
LABELS = {"csv": "CSV", "json": "JSON", "bullets": "Список", "lines": "Построчно",
          "pipes": "Вертикальная черта", "brackets": "Скобки"}


def breakdown():
    cfg, _, _, measured = audit(Path("results"))
    tasks = load("test")
    groups = {"Весь Test": tasks}
    for kind in FORMATS:
        label = LABELS[kind]
        groups[label] = [t for t in tasks if t["kind"] == kind]
    for n in (2, 3):
        groups[f"{n} слова"] = [t for t in tasks if len(t["words"]) == n]
    for reverse, label in enumerate(("Прямой порядок", "Обратный порядок")):
        groups[label] = [t for t in tasks if t["reverse"] == reverse]
        for n in (2, 3):
            groups[f"{label}, {n} слова"] = [t for t in groups[label] if len(t["words"]) == n]

    methods = cfg["methods"]
    rows = {(r["method"], r["id"]): r for r in measured if r["split"] == "test"}
    stats, trades = [], []
    for group, subset in groups.items():
        for method in methods:
            pairs = [(rows["baseline", t["id"]], rows[method, t["id"]]) for t in subset]
            score = metrics([new for old, new in pairs])
            fixed = sum(new["success"] and not old["success"] for old, new in pairs)
            lost = sum(old["success"] and not new["success"] for old, new in pairs)
            item = dict(group=group, method=method, n=len(pairs), successes=score["successes"],
                        tsr=score["tsr"], ila=score["ila"], fixed=fixed, lost=lost,
                        delta_pp=100 * (fixed - lost) / len(pairs))
            for rule in RULES:
                item["bad_" + rule] = score["errors"].get(rule, 0)
                changes = [int(b["checks"][rule]) - int(a["checks"][rule]) for a, b in pairs]
                item["fixed_" + rule] = changes.count(1)
                item["lost_" + rule] = changes.count(-1)
            stats.append(item)

    for t in tasks:
        old = rows["baseline", t["id"]]["checks"]
        for method in methods:
            new = rows[method, t["id"]]["checks"]
            gain = [k for k in RULES if new[k] and not old[k]]
            loss = [k for k in RULES if old[k] and not new[k]]
            if gain and loss:
                trades.append(dict(id=t["id"], method=method, fixed="+".join(gain), lost="+".join(loss)))
    return stats, trades


def heatmap(path, title, labels, methods, values, diverging=False):
    fig = Figure(figsize=(8.6, 1.4 + .48 * len(labels)), layout="constrained")
    ax = fig.subplots()
    limit = max(1, max(abs(x) for row in values for x in row))
    ax.imshow(values, cmap="BrBG" if diverging else "Blues", aspect="auto",
              vmin=-limit if diverging else 0, vmax=limit)
    ax.set_xticks(range(len(methods)), [m.title() for m in methods])
    ax.set_yticks(range(len(labels)), labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", weight="bold", pad=18)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            label = f"{value:+.1f}" if diverging and value else f"{value:.0f}"
            ax.text(j, i, label, ha="center", va="center", weight="bold",
                    color="white" if abs(value) > .58 * limit else "#142b40")
    fig.savefig(path, dpi=160)


def generate(dest: Path):
    if dest.resolve().is_relative_to(Path("results").resolve()):
        raise ValueError("Choose a destination outside the archived results")
    stats, trades = breakdown()
    dest.mkdir(parents=True, exist_ok=True)
    table(dest / "groups.csv", stats)
    table(dest / "tradeoffs.csv", trades)
    overall = [r for r in stats if r["group"] == "Весь Test"]
    methods = [r["method"] for r in overall]
    heatmap(dest / "errors.png", "Нарушения по правилам · число ответов из 84",
            ["Формат", "Состав и порядок", "Регистр"], methods,
            [[r["bad_" + k] for r in overall] for k in RULES])
    alternatives = [m for m in methods if m != "baseline"]
    lookup = {(r["group"], r["method"]): r for r in stats}
    shown = {"Весь Test", *LABELS.values(), "2 слова", "3 слова", "Прямой порядок", "Обратный порядок"}
    groups = list(dict.fromkeys(r["group"] for r in stats if r["group"] in shown))
    heatmap(dest / "delta.png", "Изменение TSR относительно Baseline · п. п.",
            [f"{g}  (n={lookup[g, 'baseline']['n']})" for g in groups], alternatives,
            [[lookup[g, m]["delta_pp"] for m in alternatives] for g in groups], diverging=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/error_analysis"))
    generate(parser.parse_args().out)
