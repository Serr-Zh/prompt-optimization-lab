"""Publication views from measured records only. Run after analyze."""
import textwrap
from pathlib import Path
import numpy as np
from promptopt.analysis import analyze, table

LABELS = {"baseline": "Baseline", "rewrite": "Rewrite", "random": "Random",
          "reflective": "Reflective", "halving": "Halving"}
COLORS = {"baseline": "#67758C", "rewrite": "#4471BA", "random": "#7851B7",
          "reflective": "#007F79", "halving": "#C45B21"}
INK, DIM, GRID = "#162740", "#4A5A72", "#DEE5EF"
SPLIT_COLOR = ["#9BADCA", "#4270B9", "#007F79"]


def frontier(points: list[tuple[float, float]]) -> list[bool]:
    return [not any((u <= x and v >= y and (u < x or v > y)) for u, v in points)
            for x, y in points]


def generate(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    data = analyze(out)
    dest = out / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    names = list(data["frozen"])
    labels = [LABELS[m] for m in names]
    colors = [COLORS[m] for m in names]
    q = {(s["method"], s["split"]): s for s in data["scores"]}
    c = {(s["method"], s["phase"]): s for s in data["costs"]}
    main = [100*q[m, "test"]["tsr"] for m in names]
    n = q[names[0], "test"]["n"]
    x = np.arange(len(names))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.labelcolor": INK, "axes.edgecolor": GRID, "text.color": INK,
                         "xtick.color": DIM, "ytick.color": DIM, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "svg.fonttype": "none",
                         "svg.hashsalt": "formatlab-v1", "axes.axisbelow": True,
                         "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})

    def chart(title, subtitle, size=(10.5, 5.6)):
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(left=.105, right=.965, top=.78, bottom=.16)
        fig.text(.055, .92, title, size=17, weight="bold", va="center")
        fig.text(.055, .844, subtitle, size=11, color=DIM, va="center")
        ax.grid(axis="y", color=GRID, lw=.9)
        return fig, ax

    def save(fig, name):
        for ext in ("png", "svg"):
            kwargs = {"metadata": {"Date": None}} if ext == "svg" else {}
            fig.savefig(dest / f"{name}.{ext}", dpi=175, facecolor="white", **kwargs)
        plt.close(fig)

    fig, ax = chart("Полное выполнение задания", f"Один и тот же набор из {n} запросов для всех методов. Доля и число успехов на Test.")
    bars = ax.bar(x, main, color=colors, width=.63)
    ax.set_xticks(x, labels)
    ax.set_ylabel("TSR, %")
    ax.set_ylim(0, max(10, max(main)*1.32))
    ax.bar_label(bars, labels=[f"{v:.1f}%  ·  {q[m, 'test']['successes']}/{n}" for v, m in zip(main, names)],
                 padding=7, fontsize=11, fontweight="bold")
    save(fig, "01_quality")

    for key, title, desc, axis, name in [
        ("step", "Лучший результат по ходу поиска",
         "Одинаковая панель из 24 Train. Нулевой шаг – исходная инструкция.",
         "Число предложенных вариантов", "02_trajectory"),
        ("calls", "Что даёт дополнительный бюджет",
         "Логические обращения до отбора по Validation, включая генерацию вариантов.",
         "Вызовы оптимизатора и исполнителя", "03_budget")]:
        fig, ax = chart(title, desc)
        for method, marker, style in (("random", "o", "-"), ("reflective", "s", "--")):
            points = [p for p in data["trajectories"] if p["method"] == method]
            a = [p[key] if key == "step" else p["calls"] for p in points]
            b = [100*p["tsr"] for p in points]
            ax.plot(a, b, marker=marker, markersize=8 if method == "random" else 6,
                    label=LABELS[method], color=COLORS[method], lw=2.3, ls=style)
        if len(set(round(p["tsr"], 8) for p in data["trajectories"] if p["method"] in {"random","reflective"})) == 1:
            ax.text(.5, .47, "Обе линии совпадают: результат не менялся",
                    transform=ax.transAxes, ha="center", color=DIM, fontsize=11)
        ax.set_ylabel("Лучший TSR на Train, %")
        ax.set_xlabel(axis, labelpad=8)
        ax.set_xticks(sorted({p[key] for p in data["trajectories"] if p["method"] in {"random","reflective"}}))
        ax.set_ylim(0, max(10, ax.get_ylim()[1]*1.3))
        ax.legend(ncol=2, loc="upper left")
        save(fig, name)

    for key, unit, title, name in [
            ("tokens", "Вход + выход, токены", "Токены: поиск и применение", "04_tokens"),
            ("seconds", "Секунды генерации", "Время: поиск и применение", "05_time")]:
        fig, ax = chart(title, f"Раздельная цена по журналу вызовов. Применение – один проход {n} запросов Test.")
        for i, (phase, legend) in enumerate((("search", "Поиск с отбором"), ("test", "Применение"))):
            values = [c[m, phase][key] for m in names]
            bars = ax.bar(x + (i-.5)*.375, values, width=.36, color=SPLIT_COLOR[i+1], label=legend)
            ax.bar_label(bars, labels=[f"{v:.1f}" if key == "seconds" else str(v) for v in values],
                         padding=5, fontsize=9.8)
        ax.set_xticks(x, labels)
        ax.set_ylabel(unit)
        ax.set_ylim(0, ax.get_ylim()[1]*1.30)
        ax.legend(ncol=2, loc="upper left")
        save(fig, name)

    fig, ax = chart("Перенос выбранной инструкции", "Полные разбиения: 60 Train, 36 Validation, 84 Test. Везде один и тот же победитель ветви.")
    for i, split in enumerate(("train","validation","test")):
        values = [100*q[m, split]["tsr"] for m in names]
        bars = ax.bar(x + (i-1)*.251, values, width=.235, color=SPLIT_COLOR[i], label=split.title())
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, ax.get_ylim()[1]*1.28)
    ax.set_ylabel("TSR, %")
    ax.legend(ncol=3, loc="upper left")
    save(fig, "06_splits")

    def heat(title, subtitle, matrix, headings, scale, name):
        fig, ax = chart(title, subtitle)
        fig.subplots_adjust(left=.19, bottom=.15, top=.78)
        cmap = LinearSegmentedColormap.from_list("shade", ["#EDF4F7", "#84C2BE", "#005C58"])
        ax.grid(False)
        ax.imshow(matrix, vmin=0, vmax=scale, aspect="auto", cmap=cmap)
        ax.set_yticks(x, labels)
        ax.set_xticks(np.arange(len(headings)), headings)
        ax.tick_params(pad=10)
        for j, values in enumerate(matrix):
            for i, value in enumerate(values):
                ax.text(i, j, str(value), ha="center", va="center", fontsize=14,
                        weight="bold", color="white" if value >= .68*scale else INK)
        save(fig, name)

    heat("Какие требования нарушены", f"Число ошибок из {n} задач на Test. В одном ответе может быть несколько ошибок.",
         [[q[m, "test"]["bad_"+k] for k in ("format", "sequence", "case")] for m in names],
         ["Формат", "Состав и порядок слов", "Регистр"], n, "07_errors")

    wrapped = [textwrap.wrap(data["frozen"][m]["prompt"], width=78) for m in names]
    height = 1.8 + sum(.26*len(w)+.28 for w in wrapped)
    fig, ax = chart("Что именно получила модель", "Зафиксированные системные инструкции. Одинаковый текст означает один и тот же вариант.",
                    size=(11.8, max(height, 5.5)))
    ax.axis("off")
    y = .735
    for m, words in zip(names, wrapped):
        fig.text(.055, y, LABELS[m], va="top", fontsize=12, weight="bold", color=COLORS[m])
        fig.text(.21, y, "\n".join(words), va="top", fontsize=11.2, family="DejaVu Sans Mono")
        y -= (.26*len(words)+.28)/max(height, 5.5)
    save(fig, "08_prompts")

    fig, ax = chart("Неопределённость разности TSR",
                    "Парный bootstrap, 95%: тёмный – блоки формулировок, светлый – отдельные задачи.", (11.4,6.1))
    fig.subplots_adjust(left=.288, bottom=.17)
    ax.axvline(0, ls="--", color=DIM, lw=1.2)
    ax.grid(axis="x", color=GRID)
    y = np.arange(len(data["comparisons"]))
    for i, p in enumerate(data["comparisons"]):
        for kind, offset, color in [("block", -.08, "#006C66"), ("task", .08, "#A4BACF")]:
            ax.plot([100*p[kind+"_lo"], 100*p[kind+"_hi"]], [i+offset]*2, color=color, lw=3,
                    marker="|", ms=10)
            ax.plot([100*p["delta"]], [i+offset], "o", color=color, ms=7)
    ax.set_yticks(y, [LABELS[p["method"]] + " − " + LABELS[p["reference"]] for p in data["comparisons"]])
    ax.set_xlabel("Разница, процентные пункты", labelpad=10)
    ax.invert_yaxis()
    save(fig, "09_intervals")

    values = [(c[m,"search"]["tokens"], q[m,"test"]["tsr"]) for m in names]
    optimal = frontier(values)
    table(out/"metrics/pareto.csv",
          [dict(method=m, search_tokens=t, test_tsr=v, nondominated=ok)
           for m, (t,v), ok in zip(names, values, optimal)])
    fig, ax = chart("Цена поиска и качество на Test",
                    "По горизонтали – токены оптимизации. Кольцо выделяет недоминируемые наблюдения.")
    ax.set_xscale("symlog", linthresh=300)
    for m, (t,v), ok in zip(names, values, optimal):
        if ok:
            ax.scatter(t, 100*v, s=300, facecolors="none", edgecolors=INK, linewidths=1.6)
        ax.scatter(t, 100*v, s=117, color=COLORS[m], label=LABELS[m], edgecolors="white")
    ax.set_xticks([0,100,300,1000,3000,10000,30000], ["0","100","300","1k","3k","10k","30k"])
    ax.set_xlim(-70, max(40000, max(t for t,v in values)*1.4))
    ax.set_ylim(0, max(10, max(main)*1.34))
    ax.set_ylabel("TSR, %")
    ax.set_xlabel("Токены поиска, линейно до 300, далее логарифм", labelpad=8)
    ax.legend(ncol=5, loc="upper left", handletextpad=.3, columnspacing=.7, fontsize=10)
    save(fig, "10_pareto")
    per_family = [[e["successes"] for e in data["errors"] if e["method"] == m] for m in names]
    heat("Полные успехи по формату ответа", "Число полностью верных ответов из 14 запросов каждого формата на Test.",
         per_family, ["CSV", "JSON", "Маркеры", "Строки", "Черта |", "Скобки"], 14, "11_families")
