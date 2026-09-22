"""Writer for classification_stats.json / segmentation_stats.json.

The assignment requires the *same key schema across trials*, so trial rows are never
hand-written: every training run appends through ``append_trial``, which validates the
row against REQUIRED_KEYS and refuses to write a partial record.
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
    "config_name": "str - trial identifier, matches the trial module under src/<task>/trials/",
    "seed": "int - random seed used for this run",
    "epochs": "int - epochs actually trained",
    "total_params": "int - all parameters in the model",
    "trainable_params": "int - parameters with requires_grad=True (this is P_i for E_i)",
    "train_loss": "list[float] - per-epoch mean training loss",
    "val_loss": "list[float] - per-epoch mean validation loss",
    "val_metrics": "dict - metrics on the held-out validation split (used for model/threshold selection)",
    "test_metrics": "dict - metrics on the official test partition (computed once, after freezing)",
    "threshold": "float - t*, selected on validation and frozen before test evaluation",
    "data_ratio": "float - r_i = N_distinct_train_data_used / N_official_train",
    "runtime": "dict - {train_seconds, eval_seconds, device, world_size}",
    "checkpoint_name": "str - filename of the checkpoint this row describes",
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
    if not p.exists():
        return _empty(task)
    return json.loads(p.read_text())


def validate_row(row: Dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in row]
    if missing:
        raise ValueError(f"trial row is missing required keys: {missing}")
    extra = [k for k in row if k not in REQUIRED_KEYS]
    if extra:
        raise ValueError(
            f"trial row has keys outside the frozen schema: {extra}. "
            "Add them to REQUIRED_KEYS for every task, or nest them under val_metrics/"
            "test_metrics/runtime - the schema must stay identical across trials."
        )


def append_trial(path: str | pathlib.Path, task: str, row: Dict[str, Any]) -> None:
    """Append (or replace, if config_name+seed already present) one trial row."""
    validate_row(row)
    doc = load(path, task)
    key = (row["config_name"], row["seed"])
    doc["trials"] = [t for t in doc["trials"] if (t["config_name"], t["seed"]) != key]
    doc["trials"].append(row)
    doc["trials"].sort(key=lambda t: (t["config_name"], t["seed"]))
    pathlib.Path(path).write_text(json.dumps(doc, indent=2) + "\n")
