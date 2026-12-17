"""Run from the root of a project checkout: promptopt --help."""
import argparse
import logging
from pathlib import Path
from promptopt.data.tasks import prepare
from promptopt.io import read
from promptopt.models.local import download, models


def main():
    parser = argparse.ArgumentParser(prog="promptopt")
    parser.add_argument("command", choices=["prepare", "download", "pilot", "search", "test", "analyze", "figures", "transfer", "smoke"])
    parser.add_argument("--model", default="q25", choices=list(models()), help="For pilot/download only")
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, default=Path("runs/local"))
    parser.add_argument("--config", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--threads", type=int, default=6, help="Pilot threads; main uses config")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "prepare":
        print(prepare())
    elif args.command == "download":
        print(download(args.model, args.weights))
    elif args.command == "pilot":
        from promptopt.pilot import run_pilot
        run_pilot(args.model, args.weights, args.threads, args.out)
    elif args.command == "transfer":
        from promptopt.transfer import transfer
        print(transfer(args.out, args.weights, args.resume))
    elif args.command == "figures":
        from promptopt.figures import generate
        generate(args.out)
    elif args.command == "analyze":
        from promptopt.analysis import analyze
        print(analyze(args.out)["total_physical"])
    elif args.command == "smoke":
        import pytest
        raise SystemExit(pytest.main(["-q", "tests"]))
    else:
        from promptopt.pipeline import search, final_eval
        from promptopt.models.local import LocalQwen
        cfg = read(args.config)
        model = LocalQwen(cfg["model"], args.weights, cfg["threads"])
        run = search if args.command == "search" else final_eval
        run(cfg, model, args.out, args.resume)


if __name__ == "__main__":
    main()
