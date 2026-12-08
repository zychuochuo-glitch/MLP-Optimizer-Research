"""Compare parameter-matched shallow and deep MLPs on both datasets."""

from itertools import product

from configs import Run


def runs():
    return [Run("exp4", dataset, architecture, optimizer) for dataset, architecture, optimizer
            in product(("moons", "fashion"), ("shallow", "deep"), ("SGD", "Momentum", "Adam"))]
