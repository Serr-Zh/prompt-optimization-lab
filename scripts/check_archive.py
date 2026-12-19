"""Recompute archived reports in a fresh directory, without loading weights."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from promptopt.analysis import analyze
from promptopt.io import read
from promptopt.transfer import summarize


def check(out: Path):
    source = Path("results")
    omit = shutil.ignore_patterns("metrics", "figures", "summary.json", "*.csv")
    shutil.copytree(source, out, ignore=omit)
    analyze(out)
    summarize(out)
    for name in ("metrics/summary.json", "transfer/summary.json"):
        if read(out / name) != read(source / name):
            raise ValueError(f"Recomputed {name} differs from the archive")
        print(name, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Keep reports in a new directory")
    args = parser.parse_args()
    if args.out:
        check(args.out)
    else:
        with TemporaryDirectory() as tmp:
            check(Path(tmp) / "audit")
