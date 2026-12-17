"""Formal checks for FormatLab. Do not repair fences, casing or delimiters."""
import json
import re
from collections import Counter

WORD = r"[A-Za-z]+"
PATTERNS = {
    "csv": rf"{WORD}(?:,{WORD})+",
    "bullets": rf"- {WORD}(?:\n- {WORD})+",
    "lines": rf"{WORD}(?:\n{WORD})+",
    "pipes": rf"{WORD}(?:\|{WORD})+",
    "brackets": rf"(?:\[{WORD}\]){{2,}}",
}


def evaluate(task: dict, answer: str) -> dict[str, bool]:
    """Three atomic requirements. Success is their conjunction."""
    text = answer.replace("\r\n", "\n").strip()
    tokens = re.findall(WORD, text)
    if task["kind"] == "json":
        try:
            values = json.loads(text)
        except (ValueError, RecursionError):
            values = None
        valid = (isinstance(values, list) and len(values) >= 2
                 and all(isinstance(s, str) and re.fullmatch(WORD, s) for s in values))
        if valid:
            tokens = values
    else:
        valid = re.fullmatch(PATTERNS[task["kind"]], text) is not None
    expected = task["words"][::-1] if task["reverse"] else task["words"]
    return {"format": valid,
            "sequence": [t.lower() for t in tokens] == expected,
            "case": bool(tokens) and all(t.isupper() if task["upper"] else t.islower()
                                         for t in tokens)}


def metrics(rows: list[dict]) -> dict:
    """Micro-average elementary checks, keeping every technical failure."""
    if not rows:
        raise ValueError("Empty evaluation")
    checks = [r["checks"] for r in rows]
    errors = Counter(k for c in checks for k, v in c.items() if not v)
    total = sum(len(c) for c in checks)
    correct = sum(all(c.values()) for c in checks)
    return dict(n=len(rows), successes=correct, tsr=correct/len(rows),
                ila=1-sum(errors.values())/total, errors=dict(errors),
                failures=sum(bool(r.get("error")) for r in rows))
