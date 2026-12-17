"""Run clean notebooks with nbclient or in isolated offline Python processes."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import nbformat


def check(path: Path, mode: str):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    if mode == "python":
        # No shell magics or notebook-only syntax in this repository.
        code = "\n\n".join(c.source for c in notebook.cells if c.cell_type == "code")
        subprocess.run([sys.executable, "-c", code], check=True, timeout=180)
    else:
        from nbclient import NotebookClient
        from jupyter_client import AsyncKernelManager
        with tempfile.TemporaryDirectory() as work:
            manager = AsyncKernelManager(kernel_name="python3")
            if mode == "ipc":
                manager.transport, manager.ip = "ipc", str(Path(work) / "kernel")
            client = NotebookClient(notebook, timeout=180, km=manager, kernel_name="python3")
            client.execute(cwd=str(Path.cwd()), cleanup_kc=True)
    print(path.name, mode, "OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--mode", choices=["jupyter", "ipc", "python"], default="jupyter")
    args = parser.parse_args()
    for path in args.paths or sorted(Path("notebooks").glob("*.ipynb")):
        check(path, args.mode)


if __name__ == "__main__":
    main()
