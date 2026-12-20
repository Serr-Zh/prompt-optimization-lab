# Prompt Optimization Lab

[![Проверка на Ubuntu и Windows](https://github.com/Serr-Zh/prompt-optimization-lab/actions/workflows/validate.yml/badge.svg?branch=main)](https://github.com/Serr-Zh/prompt-optimization-lab/actions/workflows/validate.yml)

**Стоит ли тратить 208 вызовов модели на подбор системной инструкции?** В основной серии на Qwen2.5 поиск по ошибкам (Reflective) дал 13 полных успехов из 84, исходная инструкция — 14. Независимые предложения (Random) дали 16. При семи блоках формулировок данных недостаточно, чтобы уверенно говорить о выигрыше.

Курсовая работа по машинному обучению, ИТМО. Меняется только системный текст. Модель должна переставить слова, выбрать регистр и вывести ответ в точном формате. Например, `BLUE,RED` проходит все проверки, а `BLUE, RED` нарушает запрет на пробелы.

[Слайды PDF](presentation/prompt-optimization-lab.pdf) · [PPTX с заметками](presentation/prompt-optimization-lab.pptx) · [Доклад и вопросы](presentation/defense_notes.md) · [Критерии ИТМО](docs/rubric.md) · [Быстрый старт](#быстрый-старт)

## Результаты основной серии

Linux, seed редактора 4700, Qwen2.5-1.5B-Instruct Q4_K_M. **TSR** — доля задач, где верны сразу три проверки. **ILA** — доля пройденных проверок из 252. Бюджет поиска включает отбор финалистов. Применение готовых инструкций учитывается отдельно.

| Метод | Как выбирается инструкция | Успехи Test | TSR | ILA | Вызовы поиска |
|---|---|---:|---:|---:|---:|
| Baseline | Исходный текст | 14/84 | 16,67% | 54,76% | 0 |
| Rewrite | Одна перезапись без отбора | 15/84 | 17,86% | 51,19% | 1 |
| Random | Четыре независимых предложения | 16/84 | 19,05% | 56,35% | 208 |
| Reflective | Четыре попытки с разбором ошибок лидера | 13/84 | 15,48% | 51,19% | 208 |
| Halving | Тот же пул, что у Random, с ранним отсевом | 13/84 | 15,48% | 51,98% | 208 |

![Доля полных успехов по методам на 84 задачах](results/figures/01_quality.png)

В [заранее выбранном сравнении](docs/experiment_protocol.md) разность TSR Reflective − Baseline составила **−1,19 п. п.** Парный 95%-й интервал по блокам равен [−7,14; +4,76] п. п. Для Random − Baseline разность +2,38 п. п., интервал [−2,38; +8,33]. Оба включают ноль.

## Быстрый старт

Из корня клона создайте виртуальное окружение Python 3.12. Для установки пакетов нужен доступ к PyPI. После установки все проверки ниже работают локально без GPU, весов и ключей API.

**Windows PowerShell** — подойдёт и полный путь к установленному Python 3.12 вместо `py -3.12`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
$env:Path = "$PWD\.venv\Scripts;$env:Path"
```

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

**Проверка на обеих системах**

```bash
python -m pip check
promptopt smoke
python scripts/check_archive.py
python scripts/check_notebooks.py
```

[CI](.github/workflows/validate.yml) выполняет эти проверки на Ubuntu и Windows. Скрипт пересчитывает сводки основной серии и переноса на Qwen3 во временной папке. Для сохранения копии укажите новый каталог через `--out runs/audit-01`. Дополнительные seed проверяет [отдельный тест](tests/test_seed_archive.py) в составе `smoke`.

### От сравнения к одному ответу

```bash
promptopt compare --out results --split test --methods baseline reflective
promptopt explain --out results --split test --id test-007 --methods baseline reflective
```

`compare` выводит JSON. Первый метод служит контролем. В `scores` метрики даны в долях, в `delta_pp` — разности второго и первого метода в процентных пунктах. У Reflective три исправления и четыре потери. Один из ID в `ids.lost` — `test-007`.

`explain` показывает исходный запрос, ID промпта, ответы с видимыми пробелами и переводами строк, проверки и техническую ошибку при её наличии. В этом примере нужно вывести слова в обратном порядке, в нижнем регистре и без пробелов.

| Метод | Ответ | Формат | Состав и порядок | Регистр |
|---|---|---|---|---|
| Baseline | `"brook,ant,turtle"` | Да | Да | Да |
| Reflective | `"brook, ant, turtle"` | Нет | Да | Да |

Обе команды читают архив без изменений. Доступны разделы `train`, `validation` и `test`.

## Архитектура эксперимента

FormatLab содержит 192 синтетических англоязычных запроса. Для выбора модели выделено 12 пилотных задач. В основной серии словари и формулировки разделены между выборками, шесть типов формата общие. Одна локальная LLM работает редактором и исполнителем. Правила проверяет Python.

```mermaid
flowchart LR
    A["Редактор"] --> B["Кандидаты"]
    B --> C["Исполнитель на Train · 60"]
    C --> D["Три проверки"]
    D -. "Ошибки только для Reflective" .-> A
    D --> E["Финалисты на Validation · 36"]
    E --> F["Заморозка промптов"]
    F --> G["Test · 84"]
    G --> H["Парные метрики"]
```

Схема показывает поисковые ветви. Для каждой из них лимит складывается из 36 контрольных ответов, 4 предложений, 96 оценок кандидатов и до 72 оценок на Validation. [Журнал и SQLite](src/promptopt/tracking/ledger.py) разделяют логические вызовы и фактическую генерацию. [Пайплайн](src/promptopt/pipeline.py) проверяет заморозку перед оценкой.

## Что меняется при повторе

В двух дополнительных запусках на Windows разность TSR Reflective − Random сменилась с +1,19 на −1,19 п. п. Оба раза отрыв составил одну задачу. На Linux отличались и ответы самого Baseline, поэтому нельзя приписать весь разброс трёх запусков случайности редактора. Интервалы на рисунке отражают вариацию блоков задач внутри запуска.

![Разница TSR Reflective и Random для трёх seed](docs/sensitivity/pairs.png)

**Бюджет.** В шести ветвях Random и Reflective попытки 3–4 потребовали 49,7% токенов предложений и их проверки без роста лучшего TSR на панели Train. При этом у Reflective 4700 на Validation победило третье предложение. Для выбора лимита по Test нужен отдельный протокол.

**Перенос.** На Qwen3 0.6B без нового поиска Baseline дал 14/84, а перенесённый Reflective — 12/84. Использованы те же задачи.

## Требования для генерации

| Режим | Что потребуется |
|---|---|
| Анализ журналов | Python 3.12 и зависимости `.[dev]`. Достаточно CPU |
| Генерация q25 | Совместимый 64-битный CPU, `llama-cpp-python==0.3.38`, около 1,12 ГБ под веса плюс среда, кеш и журналы |
| Проверенные конфигурации | 6 потоков, контекст 1024 токена. Основная серия на Xeon Platinum 8370C с 9,7 ГиБ RAM, дополнительные запуски на Core i5-12450H. Минимальный объём RAM не измерялся |

[Инструкция для повторения](docs/reproducibility.md) · [Модели и контрольные суммы](configs/models.json) · [Особенности CPU на Windows](experiments/seed-sweep/README.md)

<details>
<summary>Повторить поиск с реальной моделью</summary>

Для Linux x86_64 в активном окружении с `.[dev]` установите CPU-бэкенд. На Windows для Alder Lake используйте инструкцию выше.

```bash
python -m pip install -e ".[llm]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
promptopt download --model q25
promptopt search --out runs/repeat
# После проверки runs/repeat/frozen.json
promptopt test --out runs/repeat
promptopt analyze --out runs/repeat
promptopt figures --out runs/repeat
```

Для повторения двух дополнительных seed используйте отдельную папку.

```bash
promptopt sweep --seeds 5700 6700 --phase search --out runs/repeat-seeds
# После проверки обеих заморозок и freezes.json
promptopt sweep --seeds 5700 6700 --phase test --out runs/repeat-seeds
```

План фиксируется до поиска. Для каждого seed создаются отдельные конфигурация, журналы и кеш. При прерывании сохраните `.state.sqlite` и повторите ту же фазу с `--resume`. Новые результаты храните в `runs/`. Каталоги `results/` и `experiments/` содержат архивы. Повторный запуск на тех же задачах не добавляет независимый Test.

</details>

## Карта проекта

| Что изучить | Материалы |
|---|---|
| Постановка и научный контекст | [Задача](docs/problem_formulation.md), [обзор](docs/research_review.md), [библиография](docs/references.bib) |
| Данные и выбор модели | [FormatLab](docs/dataset_description.md), [пилот](docs/model_selection.md), [оборудование](docs/hardware_environment.md) |
| Реализация | [Архитектура](docs/architecture.md), [поиск](src/promptopt/optimizers/), [проверки](src/promptopt/evaluation/), [тесты](tests/) |
| Основная серия | [Гипотезы и выводы](docs/results.md), [таблицы](results/metrics/tables.md), [ответы](results/raw/), [промпты](results/best_prompts/), [графики](results/figures/) |
| Дополнительный анализ | [Ошибки](docs/error_analysis.md), [устойчивость](docs/sensitivity.md), [бюджет](docs/budget.md), [архив seed](experiments/seed-sweep/) |
| Границы выводов | [Ограничения](docs/limitations.md), [перенос на Qwen3](docs/transfer_protocol.md), [сводка переноса](results/transfer/summary.json) |
| Практический разбор | [Четыре ноутбука](notebooks/), [объяснение проекта](docs/project_explanation.md), [CLI](src/promptopt/cli.py) |

## Лицензии

Код, документация и синтетические входные данные проекта распространяются по [MIT](LICENSE). Веса Qwen имеют лицензию Apache-2.0. Для сторонних пакетов и материалов действуют их собственные лицензии.
