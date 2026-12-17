"""Write the checked Markdown tables for the report. Does not perform inference."""
from pathlib import Path
import argparse
from promptopt.analysis import analyze
from promptopt.figures import LABELS


def f(number, signed=False):
    return (f"{number:+.2f}" if signed else f"{number:.2f}").replace(".", ",").replace("-", "−")


def render(out: Path):
    d = analyze(out)
    names = list(d["frozen"])
    scores = {(r["method"],r["split"]): r for r in d["scores"]}
    costs = {(r["method"],r["phase"]): r for r in d["costs"]}
    lines = ["# Численные результаты основной серии",
             "", "Сформировано из журналов после проверки хешей и повторного вычисления всех правил.",
             "", "## Качество", "",
             "| Метод | Train TSR, % | Val TSR, % | Test, успехи | Test TSR, % | Test ILA, % | Δ, п.п. | Отн. Δ, % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in names:
        t = scores[m,"test"]
        rt = "н/о" if t["relative_pct"] is None else f(t["relative_pct"], True)
        lines.append(f"| {LABELS[m]} | {f(100*scores[m,'train']['tsr'])} | "
                     f"{f(100*scores[m,'validation']['tsr'])} | {t['successes']}/{t['n']} | "
                     f"{f(100*t['tsr'])} | {f(100*t['ila'])} | {f(t['delta_pp'],True)} | {rt} |")
    lines += ["", "## Парная разность на Test", "",
              "Первая ветвь минус вторая, процентные пункты. Интервалы перцентильные, 95%. "
              "Исправления и потери считаются относительно второй ветви.", "",
              "| Сравнение | Δ | По задачам | По шаблонам | Исправлено | Потери |",
              "|---|---:|---:|---:|---:|---:|"]
    for p in d["comparisons"]:
        lines.append(f"| {LABELS[p['method']]} − {LABELS[p['reference']]} | {f(100*p['delta'],True)} | "
                     f"[{f(100*p['task_lo'])}; {f(100*p['task_hi'])}] | "
                     f"[{f(100*p['block_lo'])}; {f(100*p['block_hi'])}] | "
                     f"{p['improved']} | {p['regressed']} |")
    for title,phase in (("Стоимость оптимизации с отбором","search"),("Применение на Test","test")):
        lines += ["", f"## {title}", "",
                  "| Метод | Target | Optimizer | Токены входа | Токены выхода | Время, с | Новые генерации | Длина, симв. |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m in names:
            r = costs[m,phase]
            lines.append(f"| {LABELS[m]} | {r['target']} | {r['optimizer']} | {r['input']} | "
                         f"{r['output']} | {f(r['seconds'])} | {r['physical_calls']} | {r['chars']} |")
    lines += ["", "Число логических вызовов учитывает повторы; фактическая генерация на общей машине "
              "выполняется один раз для каждого уникального обращения. Время автономного метода – сумма "
              "длительностей первых генераций его запросов. Полная диагностика Train и Validation "
              "отдельно приведена в [costs.csv](costs.csv).", "", "## Нарушенные требования на Test", "",
              "| Метод | Формат | Состав и порядок слов | Регистр |", "|---|---:|---:|---:|"]
    for m in names:
        t = scores[m,"test"]
        lines.append(f"| {LABELS[m]} | {t['bad_format']} | {t['bad_sequence']} | {t['bad_case']} |")
    lines += ["", "## Сколько задач решено в каждом формате", "",
              "В каждом столбце максимум 14. Одна задача может нарушить сразу несколько требований.", "",
              "| Метод | CSV | JSON | Маркеры | Строки | Вертикальная черта | Скобки |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m in names:
        a = [str(row["successes"]) for row in d["errors"] if row["method"] == m]
        lines.append(f"| {LABELS[m]} | " + " | ".join(a) + " |")
    t, l = d["total_physical"], d["total_logical"]
    lines += ["", "## Полный расход одной серии", "",
              f"Поиск, диагностика и Test: {l['calls']} логических вызовов, {t['calls']} фактических "
              f"генераций, {t['input']} входных и {t['output']} выходных токенов, "
              f"{f(t['seconds'])} с суммарного физического времени вызовов. "
              f"Технических ошибок: {t['technical_failures']}. Пилоты и перенос не включены."]
    (out / "metrics" / "tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results"))
    render(p.parse_args().out)
