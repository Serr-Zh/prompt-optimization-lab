"""Fetch pinned files for the Windows i5-12450H / Vulkan experiment."""
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZipFile

from promptopt.io import read
from promptopt.models.local import models, verify

RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12651/"
ZIP_SHA = "e58fa9a137d8046c69334005ad6fb3e904ddc7e56f2a61ad1b844335826ef3f4"


def fetch(url, path, sha):
    path.parent.mkdir(parents=True, exist_ok=True)
    source = path if path.exists() else path.with_suffix(path.suffix + ".partial")
    if source != path:
        subprocess.run(["curl.exe", "-fL", "--retry", "4", "-C", "-", "-o", str(source), url],
                       check=True)
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Checksum mismatch: {source}")
    if source != path:
        source.rename(path)


def main():
    archive = Path("runs/vulkan12651.zip")
    fetch(RELEASE + "llama-b12651-bin-win-vulkan-x64.zip", archive, ZIP_SHA)
    with ZipFile(archive) as z:
        for lib in ("ggml-base", "ggml-cpu-alderlake", "ggml-vulkan", "ggml", "llama", "libomp", "mtmd"):
            z.extract(lib + ".dll", archive.with_suffix(""))
    for info in (models()["q25"], read("configs/extension.json")["model"]):
        url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{info['file']}"
        path = Path("weights") / info["file"]
        fetch(url, path, info["sha256"])
        verify(path, info)
        print("Verified", path)


if __name__ == "__main__":
    main()
