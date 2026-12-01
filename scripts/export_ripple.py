"""Create the public per-question table from the two frozen prediction logs."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ARMS = ("Q", "F", "P", "PF", "G")
SOURCES = (
    (("Q", "F", "P"), "b2bbc90ace038a3b27135a4f593560dc3e409635ce46b39e456848ba296d888f"),
    (("PF", "G"), "692140b6f973aecbfc988855f7657730233bfca7a4c488ca88f9fd7b3bfe71e2"),
)


def extract(paths):
    items = {}
    for path, (arms, expected_hash) in zip(paths, SOURCES):
        seen = set()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                key = row["task"], row["id"]
                if key in seen:
                    raise ValueError(f"Duplicate item: {key}")
                seen.add(key)
                gold = row["gold_index"]
                item = items.setdefault(key, {"task": key[0], "item_id": key[1], "gold": gold})
                if item["gold"] != gold:
                    raise ValueError(f"Gold label differs: {key}")
                normalized = row["task"] == "hellaswag"
                for arm in arms:
                    record = row["scores"][arm]
                    losses = [sum(c["target_token_nll"]) / (c["char_length"] if normalized else 1)
                              for c in record["candidates"]]
                    answer = min(range(len(losses)), key=losses.__getitem__)
                    if len(losses) != 4 or (answer == gold) != record["acc_norm" if normalized else "acc"]:
                        raise ValueError(f"Scoring check failed: {key}, {arm}")
                    item[arm] = answer
        if len(seen) != 6400 or digest.hexdigest() != expected_hash:
            raise ValueError(f"Unexpected input: {path}")
    if Counter(task for task, _ in items) != {"mmlu": 3200, "hellaswag": 3200}:
        raise ValueError("Unexpected paired sample")
    writer = csv.DictWriter(sys.stdout, fieldnames=("task", "item_id", "gold", *ARMS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items[k] for k in sorted(items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_ladder_predictions", type=Path)
    parser.add_argument("repair_composition_predictions", type=Path)
    args = parser.parse_args()
    extract([args.task_ladder_predictions, args.repair_composition_predictions])
