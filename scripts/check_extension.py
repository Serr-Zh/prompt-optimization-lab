"""Plot measured paired outcomes and verify the published GPU experiment offline."""
import argparse
from pathlib import Path
import tempfile

from promptopt.analysis import table
from promptopt.extension import ROOT, report, tasks, validate, candidates
from promptopt.io import rows, read, prompt

LABELS = ["1.5B · исходный", "1.5B · авторский", "4B · исходный", "4B · авторский",
          "4B · авторский + 12 примеров", "4B · + синтаксис", "4B · + синтаксис и словарь"]


def breakdown():
    tasks_by_id = {t["id"]: t for t in tasks("test")}
    records = []
    for line in read(ROOT / "summary.json")["scores"]:
        name = line["method"]
        data = rows(ROOT / "raw/test" / f"{name}.jsonl")
        for field in ("kind", "reverse", "upper", "length"):
            groups = {}
            for r in data:
                t = tasks_by_id[r["id"]]
                key = len(t["words"]) if field == "length" else t[field]
                groups.setdefault(key, []).append(r["success"])
            for key, values in groups.items():
                records.append(dict(method=name, factor=field, value=key, n=len(values),
                                    successes=sum(values), tsr=sum(values)/len(values)))
    return records


def verify():
    for split in ("pilot", "train", "validation", "test"):
        if tasks(split) != rows(ROOT / "data" / f"{split}.jsonl"):
            raise ValueError(f"{split} archive mismatch")
    for name in ("q25", "baseline", "author", "grammar", "copy"):
        system = prompt("initial") if name in ("q25", "baseline") else candidates()["author"]
        validate(rows(ROOT / "raw/pilot" / f"{name}.jsonl"), name, system, tasks("pilot"),
                 name in ("grammar", "copy"))
    calculated = report()
    if read(ROOT / "summary.json") != calculated:
        raise ValueError("GPU summary mismatch")
    with tempfile.TemporaryDirectory() as folder:
        for key in ("scores", "comparisons", "breakdown"):
            path = Path(folder) / f"{key}.csv"
            table(path, breakdown() if key == "breakdown" else calculated[key])
            if path.read_text("utf-8-sig") != (ROOT / path.name).read_text("utf-8-sig"):
                raise ValueError(f"{key} mismatch")
    print("Verified GPU archive, selection and paired results")


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    scores = read(ROOT / "summary.json")["scores"]
    fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
    colors = ["#667890"] * 2 + ["#236694"] * 3 + ["#08785f"] * 2
    for i, (row, label, c) in enumerate(zip(scores, LABELS, colors, strict=True)):
        value = row["tsr"] * 100
        ax.barh(i, value, height=.62, color=c)
        ax.text(value + 1, i, f"{value:.1f}%".replace(".", ","), va="center", color="#163047")
    ax.set_yticks(range(len(scores)), LABELS)
    ax.set_xlim(0, 112)
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ee")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_title("Доля полностью верных ответов на 480 новых задачах", pad=15,
                 loc="left", weight="bold", color="#163047")
    fig.savefig(ROOT / "test.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    if parser.parse_args().render:
        table(ROOT / "breakdown.csv", breakdown())
        plot()
    verify()
