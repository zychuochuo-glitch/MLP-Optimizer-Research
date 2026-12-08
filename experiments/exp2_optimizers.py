"""Six optimizers evaluated under identical training conditions."""

from configs import OPTIMIZERS, Run


def runs():
    return [Run("exp2", optimizer=optimizer) for optimizer in OPTIMIZERS]
