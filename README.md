# Prompt Optimization Lab

**Automatic Prompt Optimization for Large Language Models under Limited Computational Budgets**

Курсовой проект по машинному обучению, ИТМО. **Сравнительный анализ методов автоматической оптимизации промптов для повышения точности выполнения инструкций языковыми моделями при ограниченном вычислительном бюджете.**

Когда парсер ждёт ровно `BLUE,RED`, даже разумное пояснение или лишний пробел может сделать ответ непригодным. Поможет ли модели автоматически найденная системная инструкция и окупится ли поиск? Веса LLM и запросы пользователя неизменны. Критерий успеха – одновременно выполненные формат, регистр и последовательность слов. Это не проверка фактических знаний.

## Результаты эксперимента

**Random дал 16 полных успехов из 84, baseline – 14.** Прирост +2,38 п.п., но 95% парный интервал по блокам [−2,38; +8,33] включает ноль. Основной метод Reflective исправил три и испортил четыре ответа относительно baseline. Убедительных оснований считать дополнительный поиск полезным на этой постановке нет.

| Метод | Полных успехов | TSR | Точность правил | Вызовы поиска |
|---|---:|---:|---:|---:|
| Baseline | 14/84 | 16,67% | 54,76% | 0 |
| Rewrite | 15/84 | 17,86% | 51,19% | 1 |
| Random | 16/84 | 19,05% | 56,35% | 208 |
| Reflective | 13/84 | 15,48% | 51,19% | 208 |
| Halving | 13/84 | 15,48% | 51,98% | 208 |

![Качество на отложенных задачах](results/figures/01_quality.png)

[Разбор гипотез и ошибок](docs/results.md) · [Численные таблицы](results/metrics/tables.md) · [Исходные ответы](results/raw/) · [Тексты победителей](results/best_prompts/) · [Графики PNG и SVG](results/figures/)

**Дополнительная проверка:** без нового поиска на Qwen3 0.6B исходная инструкция дала 14/84, а перенесённая Reflective – 12/84. [Отдельные результаты](results/transfer/summary.json), [фиксированный протокол](docs/transfer_protocol.md).

## Для защиты

[Редактируемые слайды с заметками](presentation/prompt-optimization-lab.pptx) · [PDF](presentation/prompt-optimization-lab.pdf) · [Речь и вопросы](presentation/defense_notes.md) · [Сверка с требованиями](docs/rubric.md)

## Устройство

```mermaid
flowchart LR
  D[Train] --> T[Target LLM]
  P[Промпт] --> T --> V[Три проверки]
  V --> E[Ошибки и оценки] --> G[Optimizer LLM] --> P
  V --> S[Финалисты]
  H[Validation] --> S --> F[Фиксация победителей]
  F --> Q[Отложенный Test]
```

* **FormatLab**: 12 пилотных и 180 основных задач, 60/36/84. Синтетический набор на английском языке. Шесть форматов, разные словари и формулировки в каждом разбиении. [Детали и ограничения](docs/dataset_description.md).
* **Qwen2.5 1.5B Instruct Q4_K_M**, обе роли на CPU. В пилоте 1/12 до и 3/12 после перезаписи; это не итоговая оценка. Альтернативы и их показатели: [выбор модели](docs/model_selection.md), [окружение](docs/hardware_environment.md).
* **Baseline** без оптимизации; **Rewrite** за один вызов; **Random** – четыре независимых кандидата; **Reflective** – четыре последовательных правки по ошибкам; **Halving** – парный контроль с ранним отсевом. Для трёх поисковых ветвей максимум 208 логических вызовов с отбором по Validation. [Протокол и гипотезы](docs/experiment_protocol.md).
* [Математика](docs/problem_formulation.md) · [Научный обзор](docs/research_review.md) · [16 источников](docs/references.bib) · [Архитектура](docs/architecture.md).
* Основные работы: [APE](https://arxiv.org/abs/2211.01910), [ProTeGi](https://aclanthology.org/2023.emnlp-main.494/), [GEPA](https://arxiv.org/abs/2507.19457), [BudgetAPO](https://arxiv.org/abs/2610.05671).

## Запуск с нуля

Из корневого каталога после распаковки. Python 3.12, Git для переноса истории. Путь запускаемого Python должен соответствовать активированной среде.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS: `python3.12 -m venv .venv` и `source .venv/bin/activate`. Если PowerShell запрещает активацию, можно явно обращаться к `.\.venv\Scripts\python.exe` и `.\.venv\Scripts\promptopt.exe` без изменения политики. Следующие команды общие.

```bash
python -m pip install -e ".[dev]"
promptopt smoke
promptopt prepare
```

Для выполнения реальных генераций требуется CPU-бэкенд. В Linux x86_64 проверена установка wheel. Доступность готового пакета на других ОС зависит от версии Python и платформы; при сборке из исходников необходимы CMake и C++ компилятор. [Руководство backend](https://github.com/abetlen/llama-cpp-python).

```bash
python -m pip install -e ".[llm]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
promptopt download --model q25
promptopt pilot --model q25
promptopt search
promptopt test
promptopt analyze
promptopt figures
```

Для отдельного переноса, уже после основной оценки: `promptopt download --model q3` и `promptopt transfer`. Для проверки включённых ответов без повторной генерации: `promptopt transfer --out results --resume`.

`download` загружает открытый GGUF по ревизии и сверяет длину и SHA-256 по [манифесту](configs/models.json); повтор на готовом файле только проверяет его. Для полного пилота повторить `download` и `pilot` поочерёдно с `--model q25-small` и `--model q3`. Порядок исходного пилота: q25-small → q25 → q3. Веса в `weights/`, не в архиве. Сетевой доступ после загрузки не нужен.

* `search` использует [конфигурацию](configs/main.json), пишет выбранные инструкции в `runs/local/best_prompts` и хешированный `frozen.json`. `test` требует сохранённую заморозку и отдельно запускает финальную диагностику и оценку; **не используйте Test для выбора**. Возобновление: `promptopt search --resume` или `promptopt test --resume`. Сохраните локальный `.state.sqlite`. Для нового опыта меняйте `--out runs/new` у всех соответствующих команд.
* Включённый `results/` предназначен для чтения, новые запуски по умолчанию идут в `runs/local/`. Тестовые mock-ответы пишутся только во временные папки. CLI эквивалентен `python -m promptopt.cli`.
* Для восстановления истории выполнить из корня распакованного архива `git clone prompt-optimization-lab.bundle ../promptopt-history`. Клон содержит исходники и результаты, но не сам bundle. Ничего не опубликовано.

## Анализ ошибок на Test

[Отчёт с тепловыми картами и таблицами](docs/error_analysis.md) показывает, как меняются ошибки по форматам, числу слов и порядку. Для пересчёта по архиву выполните `python -m promptopt.error_report --out runs/error-analysis`.

## Парное сравнение без модели

```bash
promptopt compare --out results --split test --methods baseline reflective
```

Команда проверяет журналы завершённого запуска и печатает JSON. Первый метод служит контролем. TSR и ILA в `scores` даны в долях, разности второго и первого метода в `delta_pp` — в процентных пунктах. Для разности TSR показаны парные 95%-е интервалы bootstrap по задачам и блокам формулировок с параметрами исходного запуска. Доступны `train`, `validation` и `test`. Первые два раздела служат для диагностики.

В `ids.fixed` перечислены переходы от неудачи к полному успеху, в `ids.lost` — обратные переходы. Для разбора любого ID передайте его в `explain` с теми же методами и разделом.

## Разбор одного ответа без модели

Из корня проекта после установки пакета выполните

```bash
promptopt explain --out results --split test --id test-007 --methods baseline reflective
```

Команда сверяет запрос с исходной задачей и выводит JSON в терминал. Для каждого метода показаны идентификатор промпта, исходный ответ, сохранённые проверки, общий успех и техническая ошибка, если она была. Переводы строк видны как `\n`. Файлы не изменяются.

В примере Baseline ответил `brook,ant,turtle` и прошёл все проверки. У Reflective в `brook, ant, turtle` появились пробелы после запятых. Нарушен только формат.

## Перепроверка готового результата

Без скачивания модели, после установки варианта `.[dev]`:

```bash
promptopt analyze --out results
promptopt figures --out results
python scripts/export_tables.py --out results
python scripts/check_notebooks.py
```

[Перенос Git и точное окружение](docs/reproducibility.md) · [Что объяснять на защите](docs/project_explanation.md) · [Ограничения](docs/limitations.md). Тесты, ноутбуки и пересчёт архивных метрик проверены на Linux и Windows 11. Генерация проверена на Linux.

## Лицензии

Код, документация и синтетические входные данные проекта – [MIT](LICENSE). Веса Qwen – Apache-2.0 по карточкам издателя. Для сторонних пакетов и материалов действуют их собственные лицензии.
