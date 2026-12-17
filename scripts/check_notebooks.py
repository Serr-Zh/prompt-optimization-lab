"""Run clean notebooks with nbclient or in isolated offline Python processes."""
import argparse
from pathlib import Path
import subprocess
import sys
import nbformat


def check(path: Path, mode: str):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    if mode == "ipython":
        # Separate IPython process per notebook. No sockets or shell magics.
        program = """
import sys
import nbformat
from IPython.core.interactiveshell import InteractiveShell
shell = InteractiveShell.instance()
book = nbformat.read(sys.argv[1], as_version=4)
for cell in book.cells:
    if cell.cell_type == "code":
        result = shell.run_cell(cell.source, store_history=False)
        result.raise_error()
"""
        subprocess.run([sys.executable, "-c", program, str(path)], check=True, timeout=180)
    else:
        from nbclient import NotebookClient
        client = NotebookClient(notebook, timeout=180, kernel_name="python3")
        client.execute(cwd=str(Path.cwd()))
    print(path.name, mode, "OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--mode", choices=["jupyter", "ipython"], default="ipython")
    args = parser.parse_args()
    for path in args.paths or sorted(Path("notebooks").glob("*.ipynb")):
        check(path, args.mode)


if __name__ == "__main__":
    main()
