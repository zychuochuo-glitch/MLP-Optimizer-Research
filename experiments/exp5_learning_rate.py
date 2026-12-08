"""Evaluate learning-rate sensitivity with validation data."""

from itertools import product

from configs import LEARNING_RATES, OPTIMIZERS, Run


def runs():
    return [Run("exp5", optimizer=optimizer, lr=lr)
            for optimizer, lr in product(OPTIMIZERS, LEARNING_RATES)]
