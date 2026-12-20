"""GPU runner for the separate FormatLab extension (Windows, llama.cpp b12651)."""
import ctypes
import os
from pathlib import Path
from time import perf_counter

from promptopt.io import read
from promptopt.models.local import chatml, models, verify


def load_gpu(folder, index):
    lib = folder.resolve(strict=True)
    os.environ["GGML_VK_VISIBLE_DEVICES"] = str(index)
    os.environ["LLAMA_CPP_LIB_PATH"] = os.environ["MTMD_CPP_LIB"] = str(lib)
    os.environ["PATH"] = str(lib) + os.pathsep + os.environ["PATH"]
    ggml = ctypes.CDLL(str(lib / "ggml.dll"))
    ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
    ggml.ggml_backend_load_all_from_path.restype = None
    ggml.ggml_backend_load_all_from_path(os.fsencode(lib))
    import llama_cpp
    llama_cpp.llama_backend_init()
    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("GPU offload unavailable")
    return llama_cpp


class Runner:
    def __init__(self, name, lib=Path("runs/vulkan12651"), device=1):
        info = models()["q25"] if name == "q25" else read("configs/extension.json")["model"]
        path = Path("weights") / info["file"]
        verify(path, info)
        self.api = load_gpu(lib, device)
        self.model = self.api.Llama(model_path=str(path), n_ctx=2048, n_batch=256, n_threads=6,
                                    n_threads_batch=6, n_gpu_layers=-1, verbose=True)
        self.model.verbose = False

    def answer(self, system, query, grammar=None, max_tokens=40):
        tokens = self.model.tokenize(chatml(system, query, False).encode(), add_bos=False, special=True)
        if len(tokens) + max_tokens > 2048:
            raise ValueError("Exceeded context")
        constraint = self.api.LlamaGrammar.from_string(grammar, verbose=False) if grammar else None
        start = perf_counter()
        reply = self.model.create_completion(prompt=tokens, seed=1234, temperature=0, top_p=1,
                                             top_k=0, min_p=0, repeat_penalty=1.0, max_tokens=max_tokens,
                                             stop=["<|im_end|>"], grammar=constraint)
        choice = reply["choices"][0]
        return dict(answer=choice["text"], finish=choice["finish_reason"],
                    seconds=perf_counter()-start, input_tokens=len(tokens),
                    output_tokens=reply["usage"]["completion_tokens"])
