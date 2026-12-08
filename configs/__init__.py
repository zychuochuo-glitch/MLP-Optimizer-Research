"""Shared protocol defaults and immutable run specifications."""

from dataclasses import dataclass

OPTIMIZERS = ("Momentum", "NAG", "Adagrad", "RMSprop", "Adam", "AMSGrad")
LEARNING_RATES = (0.1, 0.01, 0.001, 0.0001)
SEEDS = (42, 123, 2026)
SPLIT_SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MOMENTUM = 0.9
MOONS_NOISE = 0.20
SGD_STEPS_PER_EPOCH = 5000
SGD_SECONDS_PER_EPOCH = 60
SMOKE_LIMITS = (128, 64, 64)

WIDTHS = {
    "fashion": {
        "default": (784, 256, 128, 64, 10),
        "shallow": (784, 512, 10),
        "deep": (784, 400, 192, 96, 48, 10),
    },
    "moons": {"shallow": (2, 80, 2), "deep": (2, 16, 12, 10, 2)},
}


@dataclass(frozen=True)
class Run:
    experiment: str
    dataset: str = "fashion"
    architecture: str = "default"
    optimizer: str = "Adam"
    lr: float = LEARNING_RATE
    batch_size: int = BATCH_SIZE  # Zero means full batch.
    step_limit: int | None = None
    time_limit: int | None = None
    label: str = ""

    def name(self, seed):
        return f"{self.experiment}-{self.dataset}-{self.architecture}-{self.label or self.optimizer}-lr{self.lr:g}-s{seed}"
