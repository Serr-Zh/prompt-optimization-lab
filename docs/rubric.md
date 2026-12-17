# Сверка с требованиями ИТМО

| Критерий | Где проверить |
|---|---|
| Узкая задача, что предсказывается и зачем | [Постановка](problem_formulation.md), первые четыре слайда |
| Подходы и источники | [Обзор](research_review.md), [библиография](references.bib) |
| Происхождение, лицензия, размеры, признаки | [Набор](dataset_description.md), [словарь полей](../data/README.md), [генератор](../src/promptopt/data/tasks.py) |
| Гипотезы до проверки | [Протокол](experiment_protocol.md), Git `152df0b`; [отдельное условие переноса](transfer_protocol.md) |
| Подготовка данных и отсутствие пересечений | [Тесты генератора и валидатора](../tests/test_tasks.py), [разбор данных](../notebooks/01_data_analysis.ipynb) |
| Baseline и основные методы | [Алгоритмы](../src/promptopt/optimizers/search.py), [ранний отсев](../src/promptopt/optimizers/halving.py) |
| Выбор и отдельная проверка | [Заморозка](../results/frozen.json), Git `7064212`, [контроль неизменности](../tests/test_gates.py) |
| Оценка, ошибки, аналитическая часть | [Результаты](results.md), [метрики](../results/metrics/), [ноутбук результатов](../notebooks/03_results_analysis.ipynb) |
| Ограничения, развитие, использование ИИ | [Ограничения](limitations.md), [объяснение](project_explanation.md) |
| Самостоятельный запуск и Git | [Инструкция](reproducibility.md), [README](../README.md), bundle в ZIP |
| Доклад до 10 минут, источники после благодарности | [План](../presentation/outline.md), [текст и вопросы](../presentation/defense_notes.md), [слайды](../presentation/prompt-optimization-lab.pptx) |

Сам проект не заменяет личного понимания решения и выполнения организационных требований: бронь темы, выбор слота, согласование формата ИИ-помощи и защита остаются за студентом. Репозиторий нигде не опубликован.
