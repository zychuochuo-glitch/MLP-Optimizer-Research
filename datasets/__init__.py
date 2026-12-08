"""Reproducible splits and training-only preprocessing."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Subset, TensorDataset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

from configs import MOONS_NOISE, SMOKE_LIMITS, SPLIT_SEED
from utils.files import write_json


class OfficialFashionMNIST(FashionMNIST):
    """Use the dataset authors' HTTPS repository with torchvision checksum checks."""

    mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        "https://fashion-mnist.s3.eu-central-1.amazonaws.com/",
    ]

    @property
    def raw_folder(self):
        return str(Path(self.root) / "FashionMNIST" / "raw")


@dataclass
class Splits:
    train: object
    validation: object
    test: object
    classes: int
    indices: dict
    preprocessing: dict


def split_indices(labels, held_out, seed):
    return train_test_split(np.arange(len(labels)), test_size=held_out,
                            random_state=seed, stratify=labels)


def limited(indices, labels, count):
    if len(indices) <= count:
        return indices
    selected, _ = split_indices(np.asarray(labels)[indices], len(indices) - count, SPLIT_SEED)
    return indices[selected]


def load_data(name, root, output, smoke=False, download=True):
    """Keep original indices and official test indices in their respective namespaces."""
    if name == "moons":
        features, labels = make_moons(n_samples=2000, noise=MOONS_NOISE, random_state=SPLIT_SEED)
        train, holdout = split_indices(labels, 600, SPLIT_SEED)
        val_local, test_local = split_indices(labels[holdout], 300, SPLIT_SEED)
        indices = dict(train=train, validation=holdout[val_local], test=holdout[test_local])
        if smoke:
            indices = {key: limited(idx, labels, count)
                       for (key, idx), count in zip(indices.items(), SMOKE_LIMITS)}
        scaler = StandardScaler().fit(features[indices["train"]])
        dataset = TensorDataset(torch.from_numpy(scaler.transform(features).astype(np.float32)),
                                torch.as_tensor(labels, dtype=torch.long))
        datasets = [Subset(dataset, idx.tolist()) for idx in indices.values()]
        preprocessing = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                         "noise": MOONS_NOISE}
        classes = 2
    else:
        try:
            training = OfficialFashionMNIST(root, train=True, transform=ToTensor(), download=download)
            testing = OfficialFashionMNIST(root, train=False, transform=ToTensor(), download=False)
        except (RuntimeError, OSError) as error:
            raise RuntimeError(
                f"Fashion-MNIST unavailable under {root}. Check the dataset mirror or place the "
                "official files in FashionMNIST/raw and retry. "
                f"Original error: {error}"
            ) from error
        train, validation = split_indices(training.targets.numpy(), 6000, SPLIT_SEED)
        indices = dict(train=train, validation=validation, test=np.arange(len(testing)))
        if smoke:
            indices = {
                "train": limited(train, training.targets, SMOKE_LIMITS[0]),
                "validation": limited(validation, training.targets, SMOKE_LIMITS[1]),
                "test": limited(indices["test"], testing.targets, SMOKE_LIMITS[2]),
            }
        datasets = [Subset(source, idx.tolist()) for source, idx in
                    zip((training, training, testing), indices.values())]
        preprocessing = {"scaling": "uint8 / 255", "official_test": True}
        classes = 10
    serialized = {key: idx.tolist() for key, idx in indices.items()}
    write_json(output / "csv" / f"{name}-split.json",
               {"seed": SPLIT_SEED, "preprocessing": preprocessing, "indices": serialized})
    return Splits(*datasets, classes, serialized, preprocessing)
