"""Aggregate measured runs and generate publication figures from their artifacts."""

import csv
import json
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from configs import LEARNING_RATES, OPTIMIZERS, WIDTHS
from experiments.exp3_generalization import summarize
from models import build_model
from utils.files import atomic_path, write_csv

METRICS = (
    "train_loss", "train_eval_loss", "val_loss", "train_accuracy", "val_accuracy",
    "test_loss", "test_accuracy", "macro_precision", "macro_recall", "macro_f1",
    "accuracy_gap", "loss_gap", "elapsed_seconds", "epoch_seconds", "steps", "samples",
    "parameters", "loss_oscillation", "batch_loss_oscillation", "converged", "truncated_epochs",
)


def aggregate(rows):
    groups = defaultdict(list)
    keys = ("experiment", "dataset", "architecture", "optimizer", "label", "lr")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    results = []
    for key, group in groups.items():
        result = dict(zip(keys, key))
        result.update(profile=group[0]["profile"], n_runs=len(group),
                      n_nonfinite=sum(row["status"] == "nonfinite" for row in group))
        for metric in METRICS:
            values = [row[metric] for row in group if row.get(metric) is not None
                      and (row["status"] == "completed" or metric in {
                          "elapsed_seconds", "epoch_seconds", "steps", "samples", "parameters",
                          "truncated_epochs", "converged",
                      })]
            result[f"{metric}_n"] = len(values)
            result[f"{metric}_mean"] = statistics.mean(map(float, values)) if values else None
            result[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
        results.append(result)
    return results


def label(row):
    return row["label"] or row["optimizer"]


class Figures:
    def __init__(self, output, smoke):
        self.output = output
        self.prefix = "SMOKE • " if smoke else ""
        plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                             "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22})

    def save(self, fig, number, title):
        fig.suptitle(self.prefix + title, weight="bold")
        fig.tight_layout()
        try:
            with atomic_path(self.output / "figures" / f"fig{number}.png") as path:
                fig.savefig(path, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)

    def diagram(self, number, title, lines):
        fig, ax = plt.subplots(figsize=(9, max(2.2, 0.75 * len(lines))))
        ax.axis("off")
        for index, cells in enumerate(lines):
            positions = np.linspace(0.10, 0.90, len(cells)) if len(cells) > 1 else [0.5]
            y = 1 - (index + 0.5) / len(lines)
            for x, cell in zip(positions, cells):
                ax.text(x, y, cell, ha="center", va="center", transform=ax.transAxes,
                        fontsize=9, bbox={"boxstyle": "round,pad=0.4", "fc": "#e4eef9", "ec": "#476484"})
            for left, right in zip(positions, positions[1:]):
                ax.annotate("→", ((left + right) / 2, y), xycoords="axes fraction", ha="center", va="center")
        self.save(fig, number, title)

    def protocol(self):
        self.diagram("2.1", "Shallow and deep Fashion-MNIST MLPs", [
            ["Shallow", *map(str, WIDTHS["fashion"]["shallow"])],
            ["Deep", *map(str, WIDTHS["fashion"]["deep"])],
        ])
        self.diagram("2.2", "Gradient descent batch sizes", [
            ["BGD: entire split", "One update / epoch"],
            ["SGD: 1 example", "One update / example"],
            ["MBGD: 64 examples", "One update / batch"],
        ])
        self.diagram("2.3", "Optimizer families", [
            ["Momentum", "Momentum / NAG"],
            ["Adaptive step size", "Adagrad / RMSprop"],
            ["Adaptive moments", "Adam / AMSGrad"],
        ])
        self.diagram("3.1", "Experimental workflow", [
            ["Fixed split", "Seeded training", "Validation", "Final evaluation", "Tables / plots"],
        ])

    def datasets(self, data):
        if "moons" in data:
            fig, ax = plt.subplots(figsize=(6, 4))
            for name in ("train", "validation", "test"):
                features, _ = dataset_arrays(getattr(data["moons"], name))
                ax.scatter(*features.T, s=6, alpha=0.55, label=name)
            ax.set(xlabel="Standardized feature 1", ylabel="Standardized feature 2")
            ax.legend()
            self.save(fig, "3.2", "Two Moons splits")
        if "fashion" in data:
            fig, axes = plt.subplots(2, 5, figsize=(8, 4))
            samples = {}
            subset = data["fashion"].train
            for image, target in subset:
                samples.setdefault(target, image.squeeze())
                if len(samples) == 10:
                    break
            classes = subset.dataset.classes
            for idx, ax in enumerate(axes.flat):
                ax.imshow(samples[idx], cmap="gray", vmin=0, vmax=1)
                ax.set_title(classes[idx], fontsize=8)
                ax.axis("off")
            self.save(fig, "3.3", "Fashion-MNIST training examples")

    def bars(self, number, title, rows, metric, units, labels=label):
        available = [row for row in rows if row[f"{metric}_mean"] is not None]
        fig, ax = plt.subplots(figsize=(8, 4))
        if not available:
            ax.text(0.5, 0.5, "No finite observations", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            self.save(fig, number, title)
            return
        ax.bar(range(len(available)), [row[f"{metric}_mean"] for row in available],
               yerr=[row[f"{metric}_std"] or 0 for row in available], capsize=3)
        ax.set_xticks(range(len(available)), [labels(row) for row in available], rotation=25, ha="right")
        ax.set_ylabel(units)
        self.save(fig, number, title)

    def epochs(self, number, title, rows, metric, units):
        series = defaultdict(lambda: defaultdict(list))
        for row in rows:
            for record in self.read_run(row, "epochs"):
                if record.get(metric):
                    series[label(row)][int(record["epoch"])].append(float(record[metric]))
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, points in series.items():
            x = sorted(points)
            means = np.array([statistics.mean(points[epoch]) for epoch in x])
            std = np.array([statistics.stdev(points[epoch]) if len(points[epoch]) > 1 else 0 for epoch in x])
            ax.plot(x, means, marker=".", label=name)
            ax.fill_between(x, means - std, means + std, alpha=0.12)
        if series:
            ax.legend()
        ax.set(xlabel="Epoch", ylabel=units)
        self.save(fig, number, title)

    def read_run(self, row, kind):
        with (self.output / "csv" / f'{row["run"]}-{kind}.csv').open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def batches(self, rows):
        seed = min(row["seed"] for row in rows)
        columns = (("epoch", "Epoch"), ("step", "Optimizer updates"),
                   ("samples", "Processed samples"), ("elapsed_seconds", "Training time (s)"))
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for row in rows:
            if row["seed"] != seed:
                continue
            epochs = self.read_run(row, "epochs")
            steps_path = self.output / "csv" / f'{row["run"]}-steps.csv'
            steps = self.read_run(row, "steps") if steps_path.exists() else []
            for ax, (key, caption) in zip(axes.flat, columns):
                source = epochs if key == "epoch" else steps
                loss = "train_loss" if key == "epoch" else "loss"
                records = [record for record in source if record.get(loss)]
                ax.plot([float(record[key]) for record in records],
                        [float(record[loss]) for record in records], label=label(row), linewidth=0.9)
                ax.set(xlabel=caption, ylabel="Cross-entropy")
        axes[0, 0].legend()
        self.save(fig, "4.1", f"Gradient descent loss (seed {seed})")

    def boundaries(self, rows, split):
        rows = [row for row in rows if row["dataset"] == "moons" and row["status"] == "completed"]
        if not rows:
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.text(0.5, 0.5, "No finite Two Moons checkpoints", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            self.save(fig, "4.6", "Two Moons decision boundaries")
            return
        seed = min(row["seed"] for row in rows)
        rows = [row for row in rows if row["seed"] == seed]
        features, labels = dataset_arrays(split.train)
        x, y = [np.linspace(axis.min() - 0.4, axis.max() + 0.4, 180) for axis in features.T]
        xx, yy = np.meshgrid(x, y)
        grid = torch.tensor(np.column_stack((xx.ravel(), yy.ravel())), dtype=torch.float32)
        fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True)
        for ax in axes.flat:
            ax.set_visible(False)
        for row in rows:
            i = ("shallow", "deep").index(row["architecture"])
            j = ("SGD", "Momentum", "Adam").index(row["optimizer"])
            ax = axes[i, j]
            ax.set_visible(True)
            model = build_model("moons", row["architecture"])
            checkpoint = self.output / "checkpoints" / f'{row["run"]}.pt'
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
            with torch.inference_mode():
                predictions = model(grid).softmax(1)[:, 1].numpy().reshape(xx.shape)
            ax.contourf(xx, yy, predictions, levels=np.linspace(0, 1, 11), cmap="coolwarm", vmin=0, vmax=1)
            if predictions.min() < 0.5 < predictions.max():
                ax.contour(xx, yy, predictions, levels=[0.5], colors="#222222", linewidths=1)
            ax.scatter(*features.T, c=labels, cmap="coolwarm", s=5, edgecolors="none")
            ax.set_title(f'{row["architecture"]} / {row["optimizer"]}')
            ax.set(xlabel="Standardized feature 1", ylabel="Standardized feature 2")
        self.save(fig, "4.6", f"Two Moons decision boundaries (seed {seed})")

    def sensitivity(self, rows):
        matrix = np.full((len(OPTIMIZERS), len(LEARNING_RATES)), np.nan)
        for row in rows:
            if row["val_accuracy_mean"] is not None:
                matrix[OPTIMIZERS.index(row["optimizer"]), LEARNING_RATES.index(row["lr"])] = row["val_accuracy_mean"]
        fig, (heat, curve) = plt.subplots(1, 2, figsize=(12, 4.8))
        image = heat.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        heat.set_yticks(range(len(OPTIMIZERS)), OPTIMIZERS)
        heat.set_xticks(range(len(LEARNING_RATES)), [f"{lr:g}" for lr in LEARNING_RATES])
        heat.grid(False)
        for i, name in enumerate(OPTIMIZERS):
            curve.plot(LEARNING_RATES, matrix[i], marker="o", label=name)
            for j, value in enumerate(matrix[i]):
                heat.text(j, i, f"{value:.2f}" if np.isfinite(value) else "—",
                          ha="center", va="center", color="black" if not np.isfinite(value) or value > 0.55 else "white")
        fig.colorbar(image, ax=heat, label="Mean validation accuracy")
        heat.set_xlabel("Learning rate")
        curve.set(xscale="log", xlabel="Learning rate", ylabel="Mean validation accuracy", ylim=(0, 1.02))
        curve.legend(fontsize=8)
        self.save(fig, "4.8", "Learning-rate sensitivity")


def dataset_arrays(dataset):
    features, labels = zip(*dataset)
    return torch.stack(features).numpy(), np.asarray(labels)


def report(output, smoke, suites, data, expected):
    rows = [json.loads(path.read_text(encoding="utf-8")) for run_id in expected
            if (path := output / "tables" / f"{run_id}.json").exists()]
    figures = Figures(output, smoke)
    figures.protocol()
    figures.datasets(data)
    for suite in ("exp1", "exp2", "exp4", "exp5"):
        subset = [row for row in rows if row["experiment"] == suite]
        if suite not in suites or not subset:
            continue
        means = aggregate(subset)
        write_csv(output / "tables" / f"{suite}-runs.csv", subset)
        write_csv(output / "tables" / f"{suite}-summary.csv", means)
        if suite == "exp1":
            figures.batches(subset)
            figures.bars("4.2", "Batch methods training time", means, "elapsed_seconds", "Training time (s)")
        elif suite == "exp2":
            figures.epochs("4.3", "Optimizer training loss", subset, "train_loss", "Cross-entropy")
            figures.epochs("4.4", "Optimizer validation accuracy", subset, "val_accuracy", "Accuracy (fraction)")
            figures.bars("4.9", "Optimizer training time", means, "elapsed_seconds", "Training time (s)")
        elif suite == "exp4":
            if "moons" in data:
                figures.boundaries(subset, data["moons"])
            figures.bars("4.7", "Shallow and deep MLP test accuracy", means, "test_accuracy",
                         "Accuracy (fraction)", lambda row: f'{row["dataset"]} / {row["architecture"]} / {label(row)}')
        else:
            figures.sensitivity(means)
    if "exp3" in suites:
        baseline = [row for row in rows if row["experiment"] == "exp2"]
        write_csv(output / "tables" / "exp3-runs.csv", summarize(baseline))
        means = aggregate(baseline)
        write_csv(output / "tables" / "exp3-summary.csv", means)
        figures.bars("4.5", "Optimizer generalization", means, "test_accuracy", "Test accuracy (fraction)")
    return rows
