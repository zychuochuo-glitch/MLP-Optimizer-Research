"""Run, resume, and verify the five MLP experiments."""

import argparse
import fcntl
import json
import logging
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import torch

from configs import EPOCHS, SEEDS
from datasets import load_data
from experiments import exp1_batch_size, exp2_optimizers, exp4_network_depth, exp5_learning_rate
from utils.files import write_json
from utils.reporting import report
from utils.training import Settings, train

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "exp1": exp1_batch_size, "exp2": exp2_optimizers,
    "exp4": exp4_network_depth, "exp5": exp5_learning_rate,
}
SUITES = ("exp1", "exp2", "exp3", "exp4", "exp5")
FIGURES = {
    "exp1": ("4.1", "4.2"), "exp2": ("4.3", "4.4", "4.9"), "exp3": ("4.5",),
    "exp4": ("3.2", "4.6", "4.7"), "exp5": ("4.8",),
}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="all", choices=("all", *SUITES))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--smoke", action="store_true", help="Use small stratified subsets and a separate output namespace")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs and resume interrupted runs")
    parser.add_argument("--check", action="store_true", help="Verify existing output without training or downloading")
    args = parser.parse_args(argv)
    args.epochs = args.epochs if args.epochs is not None else (2 if args.smoke else EPOCHS)
    args.seeds = args.seeds if args.seeds is not None else ([SEEDS[0]] if args.smoke else list(SEEDS))
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed <= 2**32 - 1 - args.epochs for seed in args.seeds):
        parser.error("use distinct nonnegative NumPy-compatible seeds with room for the epoch offset")
    return args


def plan(experiment, seeds):
    suites = SUITES if experiment == "all" else (experiment,)
    training = set(suites)
    if "exp3" in training:
        training.add("exp2")
    runs = [(spec, seed) for name, module in EXPERIMENTS.items() if name in training
            for spec in module.runs() for seed in seeds]
    return suites, runs


def check_results(output, suites, runs, smoke, epochs):
    """Verify the requested run matrix and required output files."""
    problems = []
    anomalies = []
    figures = {"2.1", "2.2", "2.3", "3.1", "3.3"}
    for suite in suites:
        figures.update(FIGURES[suite])
    paths = [output / "figures" / f"fig{figure}.png" for figure in sorted(figures)]
    paths += [output / "tables" / f"{suite}-{kind}.csv"
              for suite in suites for kind in ("runs", "summary")]
    names = {spec.dataset for spec, _ in runs}
    paths += [output / "csv" / f"{name}-split.json" for name in sorted(names)]
    for spec, seed in runs:
        run_id = spec.name(seed)
        paths.extend([output / "csv" / f"{run_id}-epochs.csv",
                      output / "logs" / f"{run_id}-config.json",
                      output / "checkpoints" / f"{run_id}.pt"])
        path = output / "tables" / f"{run_id}.json"
        if not path.is_file():
            problems.append(str(path))
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        config_path = output / "logs" / f"{run_id}-config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config["epochs"] != epochs or config["seed"] != seed or config["smoke"] != smoke:
                problems.append(f"configuration mismatch: {run_id}")
        if row["profile"] != ("smoke" if smoke else "formal"):
            problems.append(f"wrong profile: {run_id}")
        if row["status"] == "nonfinite":
            anomalies.append(run_id)
        elif row["status"] != "completed" or row["epoch"] != epochs:
            problems.append(f"unfinished: {run_id}")
        if spec.experiment == "exp1" and row["steps"]:
            paths.append(output / "csv" / f"{run_id}-steps.csv")
    problems.extend(str(path) for path in paths if not path.is_file() or not path.stat().st_size)
    if problems:
        raise ValueError(f"Missing or inconsistent outputs ({len(problems)}): " + ", ".join(problems[:12]))
    print(f"Verified {len(runs)} runs and {len(figures)} figures; nonfinite runs: {len(anomalies)}.")
    for run_id in anomalies:
        print(f"  nonfinite: {run_id}")


def execute(args, output, suites, runs):
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device auto or --device cpu.")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    output.joinpath("logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(output / "logs" / f"{args.experiment}.log", encoding="utf-8")
    ])
    logger = logging.getLogger(__name__)
    run_ids = [spec.name(seed) for spec, seed in runs]
    write_json(output / "logs" / f"{args.experiment}-invocation.json", {
        "profile": "smoke" if args.smoke else "formal", "suites": suites, "seeds": args.seeds,
        "epochs": args.epochs, "threads": args.threads, "device": device, "data_root": str(args.data_root),
        "python": platform.python_version(), "platform": platform.platform(),
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "versions": {package: version(package) for package in
                     ("torch", "torchvision", "numpy", "scikit-learn", "matplotlib")},
        "expected_runs": run_ids,
    })
    logger.info("profile=%s device=%s seeds=%s epochs=%s runs=%s output=%s",
                "smoke" if args.smoke else "formal", device, args.seeds, args.epochs, len(runs), output)
    datasets = {}
    failures = []
    for name in sorted({spec.dataset for spec, _ in runs}):
        try:
            datasets[name] = load_data(name, args.data_root, output, args.smoke, not args.no_download)
        except (OSError, RuntimeError) as error:
            failures.append(name)
            logger.error("%s", error)
    for spec, seed in runs:
        if spec.dataset in datasets:
            settings = Settings(output, args.epochs, device, args.smoke,
                                args.resume or args.experiment == "exp3", args.threads)
            train(spec, seed, datasets[spec.dataset], settings)
    eligible = [spec.name(seed) for spec, seed in runs if spec.dataset in datasets]
    report(output, args.smoke, suites, datasets, eligible)
    if failures:
        raise ValueError(f"Required datasets unavailable: {', '.join(failures)}. Available results were saved.")
    check_results(output, suites, runs, args.smoke, args.epochs)


def main(argv=None):
    args = arguments(argv)
    output = args.output.resolve() / ("smoke" if args.smoke else "")
    suites, runs = plan(args.experiment, args.seeds)
    try:
        if args.check:
            check_results(output, suites, runs, args.smoke, args.epochs)
        else:
            output.mkdir(parents=True, exist_ok=True)
            with (output / ".run.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError(f"Another run is writing to {output}.") from error
                execute(args, output, suites, runs)
    except KeyboardInterrupt:
        print("Interrupted. Use --resume with the same arguments to restart at the last saved epoch.",
              file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
