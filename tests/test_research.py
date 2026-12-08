import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from configs import OPTIMIZERS, Run
from datasets import load_data
from main import arguments, plan
from models import build_model, build_optimizer
from utils import training
from utils.reporting import aggregate
from utils.training import Settings, evaluate, train


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


def test_moons_split_and_train_only_scaling(tmp_path):
    split = load_data("moons", tmp_path, tmp_path)
    assert [len(split.indices[key]) for key in ("train", "validation", "test")] == [1400, 300, 300]
    assert sorted(sum(split.indices.values(), [])) == list(range(2000))
    features = torch.stack([sample for sample, _ in split.train])
    assert torch.allclose(features.mean(dim=0), torch.zeros(2), atol=1e-6)
    assert torch.allclose(features.std(dim=0, unbiased=False), torch.ones(2), atol=1e-6)
    saved = json.loads((tmp_path / "csv/moons-split.json").read_text())
    assert saved["indices"] == split.indices
    assert load_data("moons", tmp_path, tmp_path).indices == split.indices


@pytest.mark.parametrize("dataset,inputs,classes", [("fashion", 784, 10), ("moons", 2, 2)])
def test_depth_and_parameter_matching(dataset, inputs, classes):
    shallow, deep = [build_model(dataset, architecture) for architecture in ("shallow", "deep")]
    assert deep(torch.zeros(4, inputs)).shape == (4, classes)
    assert len(deep) > len(shallow)
    counts = [sum(parameter.numel() for parameter in model.parameters()) for model in (shallow, deep)]
    assert abs(counts[0] - counts[1]) / max(counts) < 0.04


@pytest.mark.parametrize("name", ("SGD", *OPTIMIZERS))
def test_optimizers_change_parameters(name):
    torch.manual_seed(1)
    model = build_model("moons", "shallow")
    optimizer = build_optimizer(name, model.parameters(), 0.001)
    before = model[0].weight.detach().clone()
    model(torch.ones(4, 2)).square().mean().backward()
    optimizer.step()
    assert not torch.equal(before, model[0].weight)
    assert optimizer.param_groups[0]["lr"] == 0.001
    if name in {"SGD", "Momentum", "NAG"}:
        assert optimizer.param_groups[0]["momentum"] == (0 if name == "SGD" else 0.9)
        assert optimizer.param_groups[0]["nesterov"] == (name == "NAG")
    if name in {"Adam", "AMSGrad"}:
        assert optimizer.param_groups[0]["amsgrad"] == (name == "AMSGrad")


def test_metric_macro_includes_all_classes():
    data = TensorDataset(torch.tensor([[4.0, 0.0], [4.0, 0.0], [0.0, 4.0]]), torch.tensor([0, 1, 1]))
    metrics = evaluate(torch.nn.Identity(), data, torch.device("cpu"), 2, macro=True)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_precision"] == pytest.approx(0.75)
    assert metrics["macro_recall"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx(2 / 3)


def test_experiment_matrix_and_defaults():
    args = arguments([])
    suites, runs = plan("all", args.seeds)
    assert len(suites) == 5
    assert len({spec.name(seed) for spec, seed in runs}) == len(runs) == 135
    assert len(plan("exp3", [42])[1]) == 6
    assert len(plan("all", [42])[1]) == 45
    assert arguments(["--smoke"]).epochs == 2


def test_step_accounting(tmp_path):
    split = load_data("moons", tmp_path, tmp_path, smoke=True)
    settings = Settings(tmp_path, 1, smoke=True)
    for batch_size, expected_steps, expected_samples, cap in ((0, 1, 128, None), (1, 7, 7, 7),
                                                                (64, 2, 128, None)):
        run = Run("exp1", "moons", "shallow", "SGD", batch_size=batch_size,
                  step_limit=cap, label=f"batch{batch_size}")
        result = train(run, 42, split, settings)
        assert (result["steps"], result["samples"]) == (expected_steps, expected_samples)
        assert result["truncated_epochs"] == int(cap is not None)
        with (tmp_path / "csv" / f"{run.name(42)}-steps.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == expected_steps
        assert int(rows[-1]["samples"]) == expected_samples


def test_interrupted_epoch_replays_exactly(tmp_path, monkeypatch):
    split = load_data("moons", tmp_path, tmp_path, smoke=True)
    run = Run("exp4", "moons", "deep")
    reference = Settings(tmp_path / "reference", 3, smoke=True)
    interrupted = replace(reference, output=tmp_path / "interrupted")
    train(run, 42, split, reference)
    original = training.train_epoch

    def interrupt_on_second(*args, **kwargs):
        if args[5] == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(training, "train_epoch", interrupt_on_second)
        with pytest.raises(KeyboardInterrupt):
            train(run, 42, split, interrupted)
    resumed = train(run, 42, split, replace(interrupted, resume=True))
    assert resumed["steps"] == 6
    assert "macro_f1" in resumed
    for settings in (reference, interrupted):
        state = torch.load(settings.output / "checkpoints" / f"{run.name(42)}.pt", weights_only=True)
        if settings is reference:
            reference_weights = state["model"]
        else:
            assert all(torch.equal(weight, reference_weights[key]) for key, weight in state["model"].items())
    with pytest.raises(ValueError, match="settings differ"):
        train(run, 42, split, replace(interrupted, resume=True, epochs=4))


def test_nonfinite_logged_without_polluting_statistics(tmp_path):
    split = load_data("moons", tmp_path, tmp_path, smoke=True)
    broken = TensorDataset(torch.full((4, 2), float("nan")), torch.zeros(4, dtype=torch.long))
    run = Run("exp5", "moons", "deep")
    row = train(run, 42, replace(split, train=broken), Settings(tmp_path, 2, smoke=True))
    assert row["status"] == "nonfinite"
    assert row["anomaly"] == "NaN"
    assert row["steps"] == 0
    assert row["samples"] == 4
    summary = aggregate([row])[0]
    assert summary["n_nonfinite"] == 1
    assert summary["val_accuracy_n"] == 0
    assert summary["converged_mean"] == 0
    valid = dict(row, status="completed", val_accuracy=0.6)
    summary = aggregate([valid, dict(valid, val_accuracy=0.8)])[0]
    assert summary["val_accuracy_mean"] == pytest.approx(0.7)
    assert summary["val_accuracy_std"] == pytest.approx(np.std([0.6, 0.8], ddof=1))
