"""Shared guards for proposed general instructions, not for target answers."""
import re
from promptopt.data.tasks import LEXICON


def normalize(s: str) -> str:
    return " ".join(s.lower().strip().rstrip(".!").split())


def screen(response: dict, seen: set[str]) -> tuple[str, str]:
    text = response["answer"].strip().strip('"“”').strip()
    if response["error"] or response["finish"] == "length":
        return text, "generation_failure"
    if not 5 <= len(text.split()) <= 50 or len(text) > 400:
        return text, "length"
    if any(c in text for c in ("<|", "```", "\n", "<think>", "{", "}")):
        return text, "malformed"
    # Restrict the filter to resources available during search, never test vocabulary.
    if set(re.findall(r"[a-z]+", text.lower())) & set(LEXICON["train"].split()):
        return text, "copied_train_word"
    if normalize(text) in seen:
        return text, "duplicate"
    return text, "valid"
