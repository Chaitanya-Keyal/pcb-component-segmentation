"""Writer for the stats files: classification_stats.json and segmentation_stats.json
(Assignment I), semantic_stats.json and instance_stats.json (Assignment II).

Each assignment fixes the keys every trial row must have, so rows go through append_trial()
instead of being written by hand. A row that is missing a key, or carries one outside its
schema, is rejected.
"""

import json
import pathlib

SCHEMA_DOC = {
    "config_name": "trial name, e.g. the model and the setting it changes",
    "seed": "random seed used for this run",
    "epochs": "epochs actually trained",
    "total_params": "all parameters in the model",
    "trainable_params": "parameters with requires_grad=True; this is P_i in the efficiency term",
    "train_loss": "per-epoch mean training loss",
    "val_loss": "per-epoch mean validation loss",
    "val_metrics": "metrics on the validation split, used for model and threshold selection",
    "test_metrics": "metrics on the official test partition, computed once after freezing",
    "threshold": "t*, selected on validation and frozen before test evaluation",
    "data_ratio": "r_i = N_distinct_train_data_used / N_official_train",
    "runtime": "{train_seconds, eval_seconds, device, world_size}",
    "checkpoint_name": "filename of the checkpoint this row describes",
}
# Assignment II, Sec. 7.
A2_SCHEMA_DOC = {
    "run_id": "run name: the setting it changes, then the seed",
    "task": "semantic (Question 1) or instance (Question 2); one trained model serves both",
    "seed": "random seed used for this run",
    "train_loss": "per-epoch mean training loss (every decoder layer, weighted)",
    "val_loss": "per-epoch mean loss on the source validation tiles",
    "val_metrics": "Sec. 6 scores on whole source boards against their ground truth: "
    "source_val chose the checkpoint and threshold; source_test is held out, report only",
    "params_total": "all parameters in the model",
    "params_inference": "parameters used at inference (all of them): P_i in the efficiency term",
    "params_trainable": "parameters with requires_grad=True",
    "runtime": "{train_seconds, eval_seconds, ms_per_tile (whole-board inference per 1024 px "
    "tile, stitching included), train_peak_gpu_gb, inference_peak_gpu_gb, device}",
    "data_source": "what the model was trained and selected on (source data only), and r_i",
    "threshold": "confidence threshold, chosen on source validation",
    "checkpoint": "filename of the checkpoint this row describes",
    "teacher_version": "the teacher labels the run learned from: none for the annotated source "
    "labels; a run trained on one of our own teacher copies' labels names that copy (the "
    "instructor's teacher outputs were never available)",
    "pseudo_metrics": "the final run only: agreement with our own first teacher copy on the 12 "
    "public DSLR sample photos, the copy cleaned with the dataset's board masks "
    "(scripts/a2_teacher.py diagnostic); pseudo-reference agreement, not accuracy; null for "
    "every other run",
}


def _empty(task, schema):
    return {
        "schema_version": 1,
        "task": task,
        "group_id": "04",
        "key_schema": schema,
        "required_keys": list(schema),
        "trials": [],
    }


def load(path, task, schema=SCHEMA_DOC):
    p = pathlib.Path(path)
    return json.loads(p.read_text()) if p.exists() else _empty(task, schema)


def validate_row(row, schema=SCHEMA_DOC):
    missing = [k for k in schema if k not in row]
    if missing:
        raise ValueError(f"trial row is missing required keys: {missing}")
    extra = [k for k in row if k not in schema]
    if extra:
        raise ValueError(
            f"trial row has keys outside the schema: {extra}. Either add them to the schema "
            "for every task, or nest them under the metrics or runtime keys."
        )


def _key(row):
    return row["run_id"] if "run_id" in row else (row["config_name"], row["seed"])


def append_trial(path, task, row, schema=SCHEMA_DOC):
    """Add one trial row, replacing any existing row for the same run."""
    validate_row(row, schema)
    doc = load(path, task, schema)
    doc["trials"] = [t for t in doc["trials"] if _key(t) != _key(row)]
    doc["trials"].append(row)
    doc["trials"].sort(key=lambda t: str(_key(t)))
    pathlib.Path(path).write_text(json.dumps(doc, indent=2) + "\n")
