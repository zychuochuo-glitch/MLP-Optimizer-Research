"""Shared seeded training, epoch-boundary recovery and final evaluation."""

import hashlib
import logging
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader

from configs import MOMENTUM, WIDTHS
from models import build_model, build_optimizer
from utils.files import atomic_path, write_csv, write_json

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    output: object
    epochs: int
    device: str = "cpu"
    smoke: bool = False
    resume: bool = False
    threads: int = 1


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def batches(dataset, size, seed=None):
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=size, shuffle=seed is not None, generator=generator)


@torch.inference_mode()
def evaluate(model, dataset, device, classes, macro=False):
    model.eval()
    loss_sum = 0.0
    correct = 0
    actual, predicted = [], []
    for features, labels in batches(dataset, 512):
        features, labels = features.to(device), labels.to(device)
        logits = model(features.flatten(1))
        loss = nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        if not math.isfinite(loss):
            return {"loss": None, "accuracy": None}
        guesses = logits.argmax(1)
        loss_sum += loss
        correct += (guesses == labels).sum().item()
        if macro:
            actual.extend(labels.tolist())
            predicted.extend(guesses.tolist())
    values = {"loss": loss_sum / len(dataset), "accuracy": correct / len(dataset)}
    if macro:
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, predicted, labels=list(range(classes)), average="macro", zero_division=0)
        values.update(macro_precision=float(precision), macro_recall=float(recall), macro_f1=float(f1))
    return values


def train_epoch(model, optimizer, data, spec, seed, epoch, device, previous):
    """Track actual budget consumption, including early truncation or nonfinite loss."""
    model.train()
    batch_size = spec.batch_size or len(data)
    updates, samples = 0, 0
    loss_sum = 0.0
    observed = []
    anomaly = ""
    stop = ""
    synchronize(device)
    start = time.perf_counter()
    for features, labels in batches(data, batch_size, seed + epoch):
        optimizer.zero_grad(set_to_none=True)
        features, labels = features.to(device), labels.to(device)
        loss = nn.functional.cross_entropy(model(features.flatten(1)), labels)
        scalar = loss.item()
        samples += len(labels)
        if not math.isfinite(scalar):
            anomaly = "NaN" if math.isnan(scalar) else "Inf"
            break
        loss.backward()
        optimizer.step()
        updates += 1
        loss_sum += scalar * len(labels)
        if spec.experiment == "exp1":
            synchronize(device)
            observed.append({
                "epoch": epoch, "step": previous.get("steps", 0) + updates,
                "samples": previous.get("samples", 0) + samples,
                "elapsed_seconds": previous.get("elapsed_seconds", 0) + time.perf_counter() - start,
                "loss": scalar,
            })
        if updates * batch_size >= len(data):
            continue
        if spec.step_limit is not None and updates >= spec.step_limit:
            stop = "step_budget"
            break
        if spec.time_limit is not None:
            synchronize(device)
            if time.perf_counter() - start >= spec.time_limit:
                stop = "time_budget"
                break
    synchronize(device)
    seconds = time.perf_counter() - start
    return {
        "epoch": epoch, "epoch_steps": updates, "epoch_samples": samples,
        "steps": previous.get("steps", 0) + updates,
        "samples": previous.get("samples", 0) + samples,
        "train_loss": loss_sum / samples if samples and not anomaly else None,
        "epoch_seconds": seconds, "elapsed_seconds": previous.get("elapsed_seconds", 0) + seconds,
        "truncation": stop, "anomaly": anomaly,
    }, observed


def oscillation(losses):
    """Mean absolute adjacent loss change at the caller's sampling cadence."""
    if len(losses) < 2:
        return None
    return statistics.mean(abs(right - left) for left, right in zip(losses, losses[1:]))


def train(spec, seed, split, settings):
    run_id = spec.name(seed)
    output = settings.output
    checkpoint = output / "checkpoints" / f"{run_id}.pt"
    config = {
        "spec": asdict(spec), "seed": seed, "epochs": settings.epochs, "device": settings.device,
        "smoke": settings.smoke, "threads": settings.threads, "torch": str(torch.__version__),
        "split_sizes": {key: len(values) for key, values in split.indices.items()},
        "split_hash": hashlib.sha256(str(split.indices).encode()).hexdigest(),
        "preprocessing": split.preprocessing,
        "widths": list(WIDTHS[spec.dataset][spec.architecture]), "momentum": MOMENTUM,
        "initialization": "xavier_uniform", "loss": "cross_entropy",
    }
    seed_all(seed)
    device = torch.device(settings.device)
    model = build_model(spec.dataset, spec.architecture).to(device)
    optimizer = build_optimizer(spec.optimizer, model.parameters(), spec.lr)
    history, observations = [], []
    summary = None
    if checkpoint.exists():
        if not settings.resume:
            raise ValueError(f"{run_id} already exists. Use --resume or choose a new output directory.")
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"Checkpoint settings differ for {run_id}. Use the original arguments.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, observations, summary = saved["history"], saved["observations"], saved["summary"]
    write_json(output / "logs" / f"{run_id}-config.json", config)

    def persist():
        with atomic_path(checkpoint) as temporary:
            torch.save({"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "history": history, "observations": observations, "summary": summary}, temporary)

    if summary is None:
        first_epoch = len(history) + 1
        if history and history[-1]["anomaly"]:
            first_epoch = settings.epochs + 1
        for epoch in range(first_epoch, settings.epochs + 1):
            # Epoch-local seeding makes the replay of an interrupted epoch deterministic.
            seed_all(seed + epoch)
            row, observed = train_epoch(model, optimizer, split.train, spec, seed, epoch,
                                        device, history[-1] if history else {})
            if not row["anomaly"]:
                val = evaluate(model, split.validation, device, split.classes)
                row.update(val_loss=val["loss"], val_accuracy=val["accuracy"])
                if val["loss"] is None:
                    row["anomaly"] = "NaN/Inf in validation"
            history.append(row)
            observations.extend(observed)
            persist()
            LOGGER.info("%s epoch=%s steps=%s samples=%s loss=%s val=%s %s %s",
                        run_id, epoch, row["steps"], row["samples"], row["train_loss"],
                        row.get("val_loss"), row["truncation"], row["anomaly"])
            if row["anomaly"]:
                break
        last = history[-1]
        losses = [row["train_loss"] for row in history if row["train_loss"] is not None]
        summary = {
            **asdict(spec), "run": run_id, "seed": seed, "profile": "smoke" if settings.smoke else "formal",
            **last, "status": "nonfinite" if last["anomaly"] else "completed",
            "truncated_epochs": sum(bool(row["truncation"]) for row in history),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "loss_oscillation": oscillation(losses),
            "batch_loss_oscillation": oscillation([row["loss"] for row in observations]),
            "converged": (not last["anomaly"] and len(losses) > 1
                          and losses[-1] <= 0.95 * losses[0]) if settings.epochs > 1 else None,
        }
        if not last["anomaly"]:
            training = evaluate(model, split.train, device, split.classes)
            if training["loss"] is None:
                summary.update(status="nonfinite", anomaly="NaN/Inf in final training evaluation",
                               converged=False)
            else:
                summary.update(train_eval_loss=training["loss"], train_accuracy=training["accuracy"],
                               accuracy_gap=training["accuracy"] - last["val_accuracy"],
                               loss_gap=last["val_loss"] - training["loss"])
                if spec.experiment in {"exp2", "exp4"}:
                    testing = evaluate(model, split.test, device, split.classes, macro=True)
                    summary.update(test_accuracy=testing.pop("accuracy"), test_loss=testing.pop("loss"),
                                   **testing)
                    if summary["test_loss"] is None:
                        summary.update(status="nonfinite", anomaly="NaN/Inf in final test", converged=False)
        persist()
    write_csv(output / "csv" / f"{run_id}-epochs.csv", history)
    write_csv(output / "csv" / f"{run_id}-steps.csv", observations)
    write_json(output / "tables" / f"{run_id}.json", summary)
    return summary
