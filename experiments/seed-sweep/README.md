# Две дополнительные серии поиска на Qwen2.5

20 декабря 2026 года выполнен [зафиксированный протокол](../../README.md#чувствительность-к-seed-поиска) из коммита `b056b5a`. Базовые seed редактора 5700 и 6700 записаны в [план](plan.json) до первой генерации. Каждая ветвь использует четыре попытки с приращениями 1–4. В обеих сериях target seed 1234 и train seed 313. После двух поисков проверены журналы, победители и [общий список контрольных сумм](freezes.json). Только затем отдельной командой запущена оценка.

## Результаты

| Seed | Метод | Шаг победителя | Test, успехи | TSR | ILA | Физические генерации за обе фазы |
|---:|---|---:|---:|---:|---:|---:|
| 5700 | Baseline | 0 | 12/84 | 14,29% | 51,98% | 144 |
| 5700 | Random | 2 | 15/84 | 17,86% | 54,76% | 328 |
| 5700 | Reflective | 1 | 16/84 | 19,05% | 54,76% | 292 |
| 6700 | Baseline | 0 | 12/84 | 14,29% | 51,98% | 108 |
| 6700 | Random | 2 | 14/84 | 16,67% | 52,38% | 328 |
| 6700 | Reflective | 2 | 13/84 | 15,48% | 52,78% | 292 |

Разность TSR Reflective − Random равна +1,19 п. п. при 5700 и −1,19 п. п. при 6700. В каждой паре разрыв составляет одну задачу. Двух seed недостаточно для надёжной оценки разброса.

Оба раза Baseline дал одинаковые ответы на всех 84 задачах. При сравнении с исходным Baseline на Linux отличаются 15 текстов. На `test-031` и `test-052` полный успех сменился неудачей, поэтому на Windows получено 12/84 вместо 14/84. Seed редактора не участвует в генерации Baseline. Причина различий между окружениями отдельно не исследовалась.

Каждая поисковая ветвь Random и Reflective использовала 208 логических вызовов. Всего 832 вызова поиска и 1080 оценки, из них 1492 физические генерации и 420 обращений к кешу. Расход составил 100 755 токенов и 736,52 с генерации. Технических ошибок не зарегистрировано.

[CSV](summary.csv) и [JSON](summary.json) включают показатели на полных Train, Validation и Test. Поля `*_tokens` суммируют входные и выходные токены физических генераций. Время дано в секундах по измерениям вызовов модели, без загрузки и проверки весов. Кеш в пределах seed общий для всех методов. При повторном запросе физический расход отнесён к первому методу.

Для каждого seed в каталогах [5700](5700/) и [6700](6700/) сохранены конфигурация, манифесты, тексты победителей в `best_prompts/`, история кандидатов в `trajectories/` и построчные журналы в `raw/`. Кеши SQLite остались в локальном рабочем каталоге. Чтобы проверить сводки без модели, выполните из корня установленного проекта

```bash
python -m pytest -q tests/test_seed_archive.py
```

Эти запуски повторяют те же 84 задачи Test. Они показывают чувствительность к seed в пределах данного окружения. Исторический seed 4700 запускался на другой платформе с пятью методами. Различия с ним могут зависеть и от окружения. По Test промпты не отбирались.

## Окружение и повтор

Windows 11, Intel Core i5-12450H, 6 потоков CPU, Python 3.12.15, `llama-cpp-python==0.3.38`. Ревизия и SHA-256 весов Q4_K_M зафиксированы в [run.json](5700/run.json). Стандартный Windows wheel завершался с ошибкой `0xc000001d` в `llama_backend_init` до первой генерации. Для обеих фаз использованы [официальные CPU DLL b12651](https://github.com/ggml-org/llama.cpp/releases/tag/b12651) с той же ревизией llama.cpp, что и [подмодуль версии 0.3.38](https://github.com/abetlen/llama-cpp-python/tree/v0.3.38/vendor/llama.cpp) (`f5e6915c28f10330885fcb9243a93ae98d3115ab`). Загружен `ggml-cpu-alderlake.dll`. Системные библиотеки не менялись.

Для такого же запуска установите пакет с зависимостями `.[dev,llm]`, загрузите q25 штатной командой и распакуйте из `llama-b12651-bin-win-cpu-x64.zip` в `runs/llama-b12651` файлы `ggml-base.dll`, `ggml-cpu-alderlake.dll`, `ggml-cpu-haswell.dll`, `ggml.dll`, `llama.dll`, `libomp.dll` и `mtmd.dll`. SHA-256 использованного ZIP — `b2d794fa7587aba29f654d717ff9b73e31caeabf50a7766692903008bbe0855d`.

В PowerShell из корня проекта задайте путь к DLL для текущего процесса. Ниже выбран новый каталог повтора. В исходном запуске использовался `runs/seed-sweep` с `--resume` на поиске после ошибки инициализации.

```powershell
$env:LLAMA_CPP_LIB_PATH = (Resolve-Path runs/llama-b12651).Path
$env:MTMD_CPP_LIB = $env:LLAMA_CPP_LIB_PATH
$entry = @'
import ctypes, os
from pathlib import Path
lib = Path(os.environ["LLAMA_CPP_LIB_PATH"])
os.environ["PATH"] = str(lib) + os.pathsep + os.environ["PATH"]
ggml = ctypes.CDLL(str(lib / "ggml.dll"))
ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
ggml.ggml_backend_load_all_from_path.restype = None
ggml.ggml_backend_load_all_from_path(os.fsencode(lib))
import llama_cpp
llama_cpp.llama_backend_init()
print(llama_cpp.llama_print_system_info(), flush=True)
from promptopt.cli import main
main()
'@
$entry | .\.venv\Scripts\python.exe - sweep --seeds 5700 6700 --out runs/repeat-seeds --phase search
# После успешного поиска и проверки обоих frozen.json
$entry | .\.venv\Scripts\python.exe - sweep --seeds 5700 6700 --out runs/repeat-seeds --phase test
```
