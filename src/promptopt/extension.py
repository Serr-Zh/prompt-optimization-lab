"""FormatLab extension: pair every method on identical inputs, never repair outputs."""
import argparse
import json
from pathlib import Path

from promptopt.evaluation.evaluator import evaluate, metrics
from promptopt.extension_data import tasks
from promptopt.data.tasks import FORMATS
from promptopt.io import digest, dump, prompt, read, rows

ROOT = Path("experiments/gpu")


def score(batch):
    result = metrics(batch)
    return dict(**result, tokens=sum(r["input_tokens"] + r["output_tokens"] for r in batch),
                seconds=sum(r["seconds"] for r in batch))


def run_batch(model, name, split, system, items, constrained=False):
    path = ROOT / "raw" / split / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    records = rows(path) if path.exists() else []
    validate(records, name, system, items[:len(records)], constrained)
    with path.open("a", encoding="utf-8", newline="\n") as out:
        for t in items[len(records):]:
            decoder = copy_grammar if name == "copy" else grammar
            syntax = decoder(t["query"]) if constrained else None
            answer = model.answer(system, t["query"], syntax)
            checks = evaluate(t, answer["answer"])
            row = dict(id=t["id"], group=t["group"], method=name, split=t["split"],
                       user=t["query"], prompt_id=digest(system)[:12], constrained=constrained,
                       model="q25" if name.startswith("q25") else "q4b",
                       checks=checks, success=all(checks.values()), **answer)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            records.append(row)
    print(split, name, score(records), flush=True)
    return records


def validate(batch, name, system, items, constrained=False):
    for r, t in zip(batch, items, strict=True):
        checks = evaluate(t, r["answer"])
        if (r["id"] != t["id"] or r["user"] != t["query"] or r["group"] != t["group"]
                or r["split"] != t["split"] or r["method"] != name or r["checks"] != checks
                or r["success"] != all(checks.values()) or r["prompt_id"] != digest(system)[:12]
                or r["constrained"] != constrained or r["model"] != ("q25" if name.startswith("q25") else "q4b")):
            raise ValueError(f"Inconsistent {name} row for {t['id']}")
    return batch


def grammar(query):
    """Select syntax from the visible request. No labels or list of allowed words."""
    kind, = [k for k, phrase in FORMATS.items() if phrase in query]
    expressions = {
        "csv": 'word ("," word)+',
        "pipes": 'word ("|" word)+',
        "lines": r'word ("\n" word)+',
        "bullets": r'"- " word ("\n- " word)+',
        "brackets": '("[" word "]")+',
        "json": r'"[" item ("," " "? item)+ "]"',
    }
    rules = [f"root ::= {expressions[kind]}", "word ::= [a-zA-Z]+"]
    if kind == "json":
        rules.append(r'item ::= "\"" word "\""')
    return "\n".join(rules) + "\n"


def copy_grammar(query):
    """Constrain spelling and count only in addition to syntax, allow repetitions."""
    import re
    source, = re.findall(r"\b[a-z]+, [a-z]+(?:, [a-z]+)?(?=\.|, (?:use|write) | to )", query)
    words = source.split(", ")
    choices = sorted({w for token in words for w in (token, token.upper())})
    syntax = grammar(query).replace("[a-zA-Z]+", " | ".join(map(json.dumps, choices)))
    root, rules = syntax.split("\n", 1)
    count = len(words) if "square brackets" in query else len(words) - 1
    return root.replace(")+", "){" + str(count) + "}") + "\n" + rules


def example(t):
    """Render a labeled demonstration strictly from the first Train block."""
    if t["split"] != "train":
        raise ValueError("Only Train demonstrations are permitted")
    words = [w.upper() if t["upper"] else w for w in t["words"]]
    if t["reverse"]:
        words.reverse()
    formatted = {"json": json.dumps(words), "csv": ",".join(words), "pipes": "|".join(words),
                 "lines": "\n".join(words), "bullets": "\n".join("- " + w for w in words),
                 "brackets": "".join(f"[{w}]" for w in words)}
    answer = formatted[t["kind"]]
    if not all(evaluate(t, answer).values()):
        raise ValueError("Invalid demonstration")
    return f"Request: {t['query']}\nAnswer:\n{answer}"


def candidates():
    author = (ROOT / "author.txt").read_text(encoding="utf-8").strip()
    train = tasks("train")[:48]
    demos = [t for t in train if t["reverse"] and len(t["words"]) == 3
             and t["upper"] == (list(FORMATS).index(t["kind"]) % 2 == 0)]
    extra = [t for t in train if not t["reverse"] and len(t["words"]) == 2
             and t["upper"] != (list(FORMATS).index(t["kind"]) % 2 == 0)]
    def include(batch):
        return author + "\n\nExamples:\n" + "\n\n".join(map(example, batch))
    return {"author": author, "six": include(demos), "twelve": include(demos + extra)}


def panel():
    return [t for i, t in enumerate(tasks("train")[48:])
            if (t["upper"] + t["reverse"] + len(t["words"]) + i//8) % 2 == 0
            and i//48 == (t["reverse"] + t["upper"]) % 2]


def balanced(split):
    return [t for i, t in enumerate(tasks(split))
            if (t["upper"] + t["reverse"] + len(t["words"]) + i//8 + i//48) % 2 == 0]


def rank(data, text):
    s = metrics(data)
    return s["tsr"], s["ila"], -len(text)


def pilot(model, small):
    items = tasks("pilot")
    if small:
        run_batch(model, "q25", "pilot", prompt("initial"), items)
        return
    run_batch(model, "baseline", "pilot", prompt("initial"), items)
    run_batch(model, "author", "pilot", candidates()["author"], items)
    for name in ("grammar", "copy"):
        run_batch(model, name, "pilot", candidates()["author"], items, True)


def new_instruction(model, records):
    from promptopt.optimizers.search import diagnostics
    path = ROOT / "editor.json"
    system = "You optimize system instructions. Return only the revised English instruction, no analysis."
    query = ("Improve this instruction for rearranging and formatting lists of words. "
             "Keep it general, concise (under 90 words), avoid copying the example words.\n"
             + candidates()["author"] + "\nTraining diagnostics: " + diagnostics(records))
    if not path.exists() and model is not None:
        dump(path, dict(system=system, user=query, **model.answer(system, query, max_tokens=192)))
    editor = read(path)
    if editor["system"] != system or editor["user"] != query or editor["finish"] != "stop":
        raise ValueError("Invalid editor record")
    return editor["answer"].strip()


def select(model=None):
    """Replay the same ranking from logged batches for the offline audit."""
    bank = candidates()
    result = {}
    train = panel()
    val = balanced("validation")

    def get(split, name, items):
        if model is not None:
            data = run_batch(model, name, split, bank[name], items)
        else:
            data = validate(rows(ROOT / "raw" / split / f"{name}.jsonl"), name, bank[name], items)
        result.setdefault(split, {})[name] = dict(score=score(data), digest=digest(data))
        return data

    batches = {name: get("train", name, train) for name in bank}
    bank["edited"] = new_instruction(model, batches["author"])
    batches["edited"] = get("train", "edited", train)
    finalists = sorted(bank, key=lambda n: rank(batches[n], bank[n]), reverse=True)[:2]
    validation = {n: get("validation", n, val) for n in finalists}
    winner = max(finalists, key=lambda n: rank(validation[n], bank[n]))
    return dict(config=read("configs/extension.json"), small=read("configs/models.json")["q25"],
                decoders=["plain", "grammar", "copy"], baseline=prompt("initial"), bank=bank,
                train_ids=[t["id"] for t in train], validation_ids=[t["id"] for t in val],
                selection=result, editor=digest(read(ROOT / "editor.json")), winner=winner)


def freeze(model):
    if (ROOT / "frozen.json").exists() or (ROOT / "raw/test").exists():
        raise FileExistsError("Selection already closed")
    plan = select(model)
    dump(ROOT / "frozen.json", dict(plan=plan, sha256=digest(plan)))


def methods():
    locked = read(ROOT / "frozen.json")
    plan = select()
    if locked != dict(plan=plan, sha256=digest(plan)):
        raise ValueError("Search records or frozen plan changed")
    best = plan["bank"][plan["winner"]]
    return {"q25": plan["baseline"], "q25_author": plan["bank"]["author"],
            "baseline": plan["baseline"], "author": plan["bank"]["author"],
            "selected": best, "grammar": best, "copy": best}


def test(model, small):
    systems = methods()
    items = tasks("test")
    for name, system in systems.items():
        if name.startswith("q25") != small:
            continue
        if name == "selected" and system == systems["author"]:
            print("Selected author, reusing identical observations")
            continue
        run_batch(model, name, "test", system, items, name in ("grammar", "copy"))


def report():
    from promptopt.evaluation.statistics import contrast
    systems = methods()
    items = tasks("test")
    data, summary = {}, []
    for name, system in systems.items():
        reused = name == "selected" and system == systems["author"]
        if reused:
            data[name] = data["author"]
        else:
            data[name] = validate(rows(ROOT / "raw/test" / f"{name}.jsonl"),
                                  name, system, items, name in ("grammar", "copy"))
        s = score(data[name])
        summary.append(dict(method=name, prompt_id=digest(system)[:12],
                            successes=s["successes"], n=s["n"], tsr=s["tsr"], ila=s["ila"],
                            tokens=0 if reused else s["tokens"], seconds=0 if reused else s["seconds"],
                            truncated=sum(r["finish"] == "length" for r in data[name]),
                            **{"bad_" + k: s["errors"].get(k, 0) for k in ("format", "sequence", "case")}))
    pairs = [("baseline", "q25"), ("q25_author", "q25"), ("author", "baseline"),
             ("selected", "baseline"), ("selected", "author"), ("grammar", "selected"),
             ("copy", "grammar"), ("copy", "baseline"), ("author", "q25_author")]
    comparisons = [dict(method=m, reference=b, **contrast(data[m], data[b], 10000, 2026))
                   for m, b in pairs]
    return dict(scores=summary, comparisons=comparisons,
                logs={k: digest(v) for k, v in data.items()}, freeze=read(ROOT / "frozen.json")["sha256"])


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["pilot", "search", "test", "report"])
    parser.add_argument("--small", action="store_true", help="Use Qwen2.5 control")
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--lib", type=Path, default=Path("runs/vulkan12651"))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.out != ROOT and not (args.out / "author.txt").exists() and args.phase in ("pilot", "search"):
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "author.txt").write_bytes((ROOT / "author.txt").read_bytes())
    ROOT = args.out
    if args.phase == "report":
        from promptopt.analysis import table
        output = report()
        if (ROOT / "summary.json").exists():
            if read(ROOT / "summary.json") != output:
                raise ValueError("Archived results changed")
            print("GPU archive verified")
            return
        dump(ROOT / "summary.json", output)
        for key in ("scores", "comparisons"):
            table(ROOT / f"{key}.csv", output[key])
        return
    if args.phase == "search" and args.small:
        parser.error("Search uses the 4B model")
    if args.phase == "test":
        methods()
    from promptopt.gpu import Runner
    model = Runner("q25" if args.small else "q4b", args.lib, args.device)
    try:
        if args.phase == "pilot":
            pilot(model, args.small)
        elif args.phase == "search":
            freeze(model)
        else:
            test(model, args.small)
    finally:
        model.model.close()
        model.api.llama_backend_free()


if __name__ == "__main__":
    main()
