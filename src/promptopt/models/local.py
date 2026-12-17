"""CPU-only Qwen ChatML generation with verified public GGUF weights."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Protocol
from urllib.request import urlopen


def models() -> dict:
    return json.loads(Path("configs/models.json").read_text(encoding="utf-8"))


def verify(path: Path, info: dict):
    if path.stat().st_size != info["bytes"]:
        raise ValueError(f"Incorrect number of bytes: {path.name}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError(f"Wrong SHA-256: {path.name}")


def download(name: str, weights: Path) -> Path:
    info = models()[name]
    weights.mkdir(exist_ok=True, parents=True)
    path = weights / info["file"]
    if path.is_file():
        verify(path, info)
        return path
    url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{info['file']}"
    part = path.with_suffix(".part")
    with urlopen(url, timeout=120) as resp, part.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    verify(part, info)
    part.replace(path)
    return path


class Backend(Protocol):
    name: str
    info: dict
    def generate(self, system: str, user: str, role: str, seed: int) -> dict: ...


def chatml(system: str, user: str, q3: bool) -> str:
    prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
              f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
    return prompt + ("<think>\n\n</think>\n\n" if q3 else "")


PARAMETERS = {
    "target": dict(max_tokens=40, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
    "optimizer": dict(max_tokens=80, temperature=0.8, top_p=0.95, top_k=40, min_p=0.0),
}


class LocalQwen:
    def __init__(self, name: str, weights: Path, threads: int):
        from llama_cpp import Llama
        self.name = name
        self.info = models()[name]
        path = weights / self.info["file"]
        verify(path, self.info)
        self.model = Llama(model_path=str(path), n_ctx=1024, n_threads=threads,
                           n_threads_batch=threads, n_gpu_layers=0, verbose=False)

    def generate(self, system: str, user: str, role: str, seed: int) -> dict:
        text = chatml(system, user, self.name == "q3")
        ids = self.model.tokenize(text.encode(), add_bos=False, special=True)
        args = PARAMETERS[role]
        t0 = perf_counter()
        if len(ids) + args["max_tokens"] > 1024:
            raise ValueError("Context limit")
        try:
            response = self.model.create_completion(prompt=ids, seed=seed, **args,
                                                    repeat_penalty=1.0, stop=["<|im_end|>"])
        except (RuntimeError, ValueError) as exc:
            return dict(answer="", error=type(exc).__name__, input_tokens=len(ids),
                        output_tokens=0, finish="error", seconds=perf_counter()-t0)
        choice = response["choices"][0]
        used = response["usage"]
        return dict(answer=choice["text"], input_tokens=used["prompt_tokens"],
                    output_tokens=used["completion_tokens"], seconds=perf_counter()-t0,
                    finish=choice["finish_reason"], error=None)
