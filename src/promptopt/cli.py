"""Single command line for preparation, experiments and analysis."""
import argparse
from pathlib import Path
from promptopt.data.tasks import prepare
from promptopt.models.local import download, models


def main():
    parser = argparse.ArgumentParser(prog="promptopt")
    parser.add_argument("command", choices=["prepare", "download", "pilot"])
    parser.add_argument("--model", default="q25", choices=list(models()))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, default=Path("runs/local"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare())
    if args.command == "download":
        print(download(args.model, args.weights))
    if args.command == "pilot":
        from promptopt.pilot import run_pilot
        run_pilot(args.model, args.weights, args.threads, args.out)


if __name__ == "__main__":
    main()
