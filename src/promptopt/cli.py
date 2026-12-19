"""Run from the root of a project checkout: promptopt --help."""
import argparse
import logging
from pathlib import Path
from promptopt.data.tasks import prepare
from promptopt.io import read
from promptopt.models.local import download, models


def main():
    parser = argparse.ArgumentParser(prog="promptopt")
    parser.add_argument("command", choices=["prepare", "download", "pilot", "sweep", "search", "test", "analyze", "compare", "explain", "figures", "transfer", "smoke"])
    parser.add_argument("--model", default="q25", choices=list(models()), help="For pilot/download only")
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--out", type=Path, default=Path("runs/local"))
    parser.add_argument("--config", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--threads", type=int, default=6, help="Pilot threads; main uses config")
    parser.add_argument("--resume", action="store_true")
    group = parser.add_argument_group("compare / explain")
    group.add_argument("--split", choices=["train", "validation", "test"])
    group.add_argument("--id", dest="task_id", help="Task ID, e.g. test-007")
    group.add_argument("--methods", nargs="+", help="For compare: reference candidate")
    sweep_args = parser.add_argument_group("sweep")
    sweep_args.add_argument("--seeds", nargs="+", type=int)
    sweep_args.add_argument("--phase", choices=["search", "test"])
    args = parser.parse_args()
    if args.command != "sweep" and (args.phase or args.seeds):
        parser.error("--phase and --seeds require sweep")
    if args.command in ("compare", "explain"):
        import json
        if not (args.split and args.methods):
            parser.error(f"{args.command} requires --split and --methods")
        try:
            if args.command == "compare":
                from promptopt.compare import compare
                if args.task_id is not None:
                    parser.error("--id is only available for explain")
                report = compare(args.out, args.split, args.methods)
            else:
                from promptopt.explain import explain
                if not args.task_id:
                    parser.error("explain requires --id")
                report = explain(args.out, args.split, args.task_id, args.methods)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))
        return
    if args.split or args.task_id is not None or args.methods:
        parser.error("--split, --id and --methods are only available for compare or explain")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "sweep":
        from promptopt.sweep import sweep
        if not args.phase or not args.seeds:
            parser.error("sweep requires --seeds and --phase")
        try:
            sweep(read(args.config), args.seeds, args.phase, args.out, args.weights, args.resume)
        except (ValueError, KeyError, OSError, ImportError) as exc:
            parser.error(str(exc))
    elif args.command == "prepare":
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
