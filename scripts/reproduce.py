#!/usr/bin/env python3
"""Recompute the paper's headline point estimates using Python's standard library."""

import csv
import json
import math
from pathlib import Path
from statistics import fmean


DATA = Path(__file__).resolve().parents[1] / "data"
ARMS = ("Q", "F", "P", "PF", "G")
TASKS = ("hellaswag", "mmlu")


def read_rows(path, fields):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(fields).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        for row in reader:
            yield reader.line_num, row


def ripple(path):
    counts = dict.fromkeys(TASKS, 0)
    correct = {task: dict.fromkeys(ARMS, 0) for task in TASKS}
    seen = set()
    scalar_fixes = shared_fixes = 0
    for line, row in read_rows(path, ("task", "item_id", "gold", *ARMS)):
        task = row["task"]
        item = (task, row["item_id"])
        if task not in counts or not row["item_id"] or item in seen:
            raise ValueError(f"{path.name}:{line}: unknown task, empty ID, or duplicate item {item}")
        seen.add(item)
        if any(row[key] not in ("0", "1", "2", "3") for key in ("gold", *ARMS)):
            raise ValueError(f"{path.name}:{line}: expected answer indices 0 through 3")
        counts[task] += 1
        hit = {arm: row[arm] == row["gold"] for arm in ARMS}
        for arm in ARMS:
            correct[task][arm] += hit[arm]
        if not hit["Q"] and hit["F"]:
            scalar_fixes += 1
            shared_fixes += hit["P"]

    if any(n != 3200 for n in counts.values()):
        raise ValueError(f"{path.name}: expected 3,200 questions per task, got {counts}")

    def delta(left, right):
        return 100 * fmean((correct[t][left] - correct[t][right]) / counts[t] for t in TASKS)

    scalar = delta("F", "Q")
    residual = delta("PF", "P")
    if scalar == 0:
        raise ValueError("Absorption is undefined for zero gain of F over Q")
    interaction = residual - scalar
    return {
        "questions_by_task": counts,
        "accuracy_differences_pp": {
            "F_minus_Q": scalar,
            "P_minus_Q": delta("P", "Q"),
            "PF_minus_P": residual,
            "G_minus_Q": delta("G", "Q"),
        },
        "interaction_pp": interaction,
        "absorption_fraction": -interaction / scalar,
        "shared_F_and_P_fixes_of_Q_errors": shared_fixes,
        "all_F_fixes_of_Q_errors": scalar_fixes,
    }


def llama(path):
    conditions = ("all", "early", "late")
    changes = {name: [] for name in conditions}
    seen = set()
    for line, row in read_rows(path, ("doc_id", "native", *conditions)):
        doc = row["doc_id"]
        if not doc or doc in seen:
            raise ValueError(f"{path.name}:{line}: empty or duplicate document ID {doc!r}")
        seen.add(doc)
        values = {name: float(row[name]) for name in ("native", *conditions)}
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError(f"{path.name}:{line}: expected finite nonnegative NLL")
        for name in conditions:
            changes[name].append(values[name] - values["native"])

    if len(seen) != 64:
        raise ValueError(f"{path.name}: expected 64 paired documents, got {len(seen)}")
    avg = {name: fmean(changes[name]) for name in conditions}
    if avg["all"] == 0:
        raise ValueError("Early share is undefined for zero all-block loss change")
    return {
        "documents": len(seen),
        "mean_nll_change_nat_per_token": avg,
        "early_share": avg["early"] / avg["all"],
    }


if __name__ == "__main__":
    result = {
        "Ripple": ripple(DATA / "ripple-6400.csv"),
        "Llama": llama(DATA / "llama-documents.csv"),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
