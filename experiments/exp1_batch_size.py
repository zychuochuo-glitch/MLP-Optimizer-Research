"""Compare full, single-example and mini-batch SGD on Fashion-MNIST."""

from configs import Run, SGD_SECONDS_PER_EPOCH, SGD_STEPS_PER_EPOCH


def runs():
    return [
        Run("exp1", optimizer="SGD", batch_size=0, label="BGD"),
        Run("exp1", optimizer="SGD", batch_size=1, label="SGD",
            step_limit=SGD_STEPS_PER_EPOCH, time_limit=SGD_SECONDS_PER_EPOCH),
        Run("exp1", optimizer="SGD", label="MBGD"),
    ]
