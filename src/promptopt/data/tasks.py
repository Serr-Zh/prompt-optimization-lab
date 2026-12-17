"""Deterministic, split-specific instruction tasks. No external records."""
import hashlib
import json
import random
from pathlib import Path

DATA_DIR = Path("data/processed")
LEXICON = {
    "pilot": "otter kiwi crane maple dune stove flute cherry bell castle helmet tulip",
    "train": ("apple ocean piano tiger pearl rocket peach bear comet coral cape planet "
              "moon forest leaf bread violin owl desk stone train beach acorn camel "
              "avocado lily drone velvet wheat fox bottle pencil cedar lemon drum plum"),
    "validation": ("rabbit candle chair grape mirror lake mug rose river balloon owllet "
                   "basket cave moss storm lemony pine frog quartz cliff chest cloud snow bark"),
    "test": ("melon cometary cheese eagle panda honey whale sand star cactus butter pepper "
             "bean turtle palace swing cherrywood bronze kite garden spoon chalk hill jade "
             "ant willow cotton amber kettle shark fjord orange lilac cherryade mist beetle "
             "truck dolphin peachy cottonwood island chip bird forested wagon canoe arrow shell")
}
# One independent wording block per group. No group crosses partitions.
WORDS = {
    "pilot": [("Transform these words: {x}.", "Use {order} and {case}.", "Return only {fmt}.")],
    "train": [
        ("Words: {x}.", "Use {case}, in {order}.", "Only output {fmt}."),
        ("For the items {x},", "apply {order} and {case}.", "Respond solely with {fmt}."),
        ("Reformat {x}.", "Choose {case} and {order}.", "The whole answer must be {fmt}."),
        ("Your inputs are {x}.", "Write them in {order}, using {case}.", "Produce just {fmt}."),
        ("Work with the terms {x}.", "Convert them to {case} in {order}.", "Send back only {fmt}."),
    ],
    "validation": [
        ("Given the words {x},", "use {case} in {order}.", "Provide nothing except {fmt}."),
        ("Take {x}.", "Place these in {order} using {case}.", "Give only {fmt}."),
        ("Format the sequence {x}.", "The requirements are {order} and {case}.", "Reply with {fmt} and nothing else."),
    ],
    "test": [
        ("Starting from {x},", "put the items in {order} with {case}.", "Limit your response to {fmt}."),
        ("Read this word list: {x}.", "Apply {case} and {order}.", "Your entire reply should be {fmt}."),
        ("For this sequence: {x},", "use {order} with {case}.", "Output {fmt} only."),
        ("Here are the source terms: {x}.", "Set them in {order}, using {case}.", "I need just {fmt}."),
        ("You receive {x}.", "Format them in {case} and {order}.", "Deliver only {fmt}."),
        ("Process these entries: {x}.", "Use both {order} and {case}.", "The output should contain only {fmt}."),
        ("Use the following words: {x}.", "Write the result in {order} and {case}.", "Return nothing but {fmt}."),
    ],
}
FORMATS = {
    "csv": "one line of comma-separated words without spaces",
    "json": "a valid JSON array of strings without a code block",
    "bullets": "a list with one word per line, each line starting with a hyphen and one space",
    "lines": "one word per line, without bullets or numbering",
    "pipes": "one line of words separated by | without spaces",
    "brackets": "one line with each word in square brackets, no spaces or separators",
}
SIZES = {"pilot": 12, "train": 60, "validation": 36, "test": 84}


def build(split: str) -> list[dict]:
    """Two tasks per wording × format. Each half-round covers all six formats."""
    rng = random.Random("formatlab-v1/" + split)
    vocab = LEXICON[split].split()
    tasks, used = [], set()
    for block, wording in enumerate(WORDS[split]):
        for member in range(2):
            for i, (kind, fmt) in enumerate(FORMATS.items()):
                n = 2 + ((member + i + block) % 2)
                while True:
                    payload = rng.sample(vocab, n)
                    key = tuple(sorted(payload))
                    if key not in used:
                        used.add(key)
                        break
                upper = (i // 2 + member + block) % 2 == 0
                reverse = (i + block // 2 + member) % 2 == 1
                prompt = " ".join(wording).format(
                    x=", ".join(payload), case="uppercase" if upper else "lowercase",
                    order="reverse order" if reverse else "original order", fmt=fmt)
                tasks.append(dict(id=f"{split}-{len(tasks)+1:03d}", split=split,
                                  group=f"{split}-{block}-{kind}", query=prompt,
                                  kind=kind, words=payload, upper=upper, reverse=reverse))
    return tasks


def encode(tasks: list[dict]) -> bytes:
    return "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks).encode()


def prepare(dest: Path = DATA_DIR) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    stats, seen, templates, groups, vocab = {}, set(), set(), set(), set()
    for split, expected in SIZES.items():
        tasks = build(split)
        current = {t["query"].casefold() for t in tasks}
        names = {t["group"] for t in tasks}
        lex = set(LEXICON[split].split())
        forms = set(WORDS[split])
        if (len(current) != expected or current & seen or names & groups
                or forms & templates or vocab & lex or len(names) != expected // 2):
            raise ValueError(f"Overlap or incorrect size: {split}")
        seen |= current
        groups |= names
        templates |= forms
        vocab |= lex
        payload = encode(tasks)
        (dest / f"{split}.jsonl").write_bytes(payload)
        stats[split] = dict(n=len(tasks), groups=len(names), words=len(lex),
                            sha256=hashlib.sha256(payload).hexdigest())
    (dest / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def load(split: str, dest: Path = DATA_DIR) -> list[dict]:
    if split not in SIZES:
        raise KeyError(split)
    blob = (dest / f"{split}.jsonl").read_bytes()
    if blob.replace(b"\r\n", b"\n") != encode(build(split)):
        raise ValueError(f"Unexpected data in {split}. Re-run prepare.")
    return [json.loads(line) for line in blob.splitlines()]
