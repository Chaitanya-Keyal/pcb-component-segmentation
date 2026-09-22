"""Writer for classification_stats.json and segmentation_stats.json.

The assignment requires the same key schema across every trial, so rows go
through append_trial() instead of being written by hand. A row that is missing
a key, or carries one outside the schema, is rejected.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

REQUIRED_KEYS: List[str] = [
    "config_name",
    "seed",
    "epochs",
    "total_params",
    "trainable_params",
    "train_loss",
    "val_loss",
    "val_metrics",
    "test_metrics",
    "threshold",
    "data_ratio",
    "runtime",
    "checkpoint_name",
]

SCHEMA_DOC: Dict[str, str] = {
    "config_name": "trial identifier, matching the trial module under src/<task>/trials/",
    "seed": "random seed used for this run",
    "epochs": "epochs actually trained",
    "total_params": "all parameters in the model",
    "trainable_params": "parameters with requires_grad=True; this is P_i in the efficiency term",
    "train_loss": "per-epoch mean training loss",
    "val_loss": "per-epoch mean validation loss",
    "val_metrics": "metrics on the held-out validation split, used for model and threshold selection",
    "test_metrics": "metrics on the official test partition, computed once after freezing",
    "threshold": "t*, selected on validation and frozen before test evaluation",
    "data_ratio": "r_i = N_distinct_train_data_used / N_official_train",
    "runtime": "{train_seconds, eval_seconds, device, world_size}",
    "checkpoint_name": "filename of the checkpoint this row describes",
}


def _empty(task: str) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "task": task,
        "group_id": "04",
        "key_schema": SCHEMA_DOC,
        "required_keys": REQUIRED_KEYS,
        "trials": [],
    }


def load(path: str | pathlib.Path, task: str) -> Dict[str, Any]:
    p = pathlib.Path(path)
    return json.loads(p.read_text()) if p.exists() else _empty(task)


def validate_row(row: Dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in row]
    if missing:
        raise ValueError(f"trial row is missing required keys: {missing}")
    extra = [k for k in row if k not in REQUIRED_KEYS]
    if extra:
        raise ValueError(
            f"trial row has keys outside the schema: {extra}. Either add them to "
            "REQUIRED_KEYS for every task, or nest them under val_metrics, "
            "test_metrics or runtime."
        )


def append_trial(path: str | pathlib.Path, task: str, row: Dict[str, Any]) -> None:
    """Add one trial row, replacing any existing row with the same name and seed."""
    validate_row(row)
    doc = load(path, task)
    key = (row["config_name"], row["seed"])
    doc["trials"] = [t for t in doc["trials"] if (t["config_name"], t["seed"]) != key]
    doc["trials"].append(row)
    doc["trials"].sort(key=lambda t: (t["config_name"], t["seed"]))
    pathlib.Path(path).write_text(json.dumps(doc, indent=2) + "\n")
