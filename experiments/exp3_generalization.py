"""Derive generalization metrics from the final experiment-two checkpoints."""


def summarize(rows):
    columns = ("run", "optimizer", "seed", "status", "test_accuracy", "macro_precision",
               "macro_recall", "macro_f1", "train_loss", "train_eval_loss", "val_loss", "train_accuracy",
               "val_accuracy", "accuracy_gap", "loss_gap")
    return [{column: row.get(column) for column in columns} for row in rows]
