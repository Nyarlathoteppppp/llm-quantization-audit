"""Prespecified two-contrast family on the 6,400 held-out questions (NumPy)."""
import json

import numpy as np

from reproduce import ARMS, DATA, TASKS, read_rows


def main():
    arms_by_task = {task: [] for task in TASKS}
    for _, row in read_rows(DATA / "ripple-6400.csv", ("task", "item_id", "gold", *ARMS)):
        hit = {arm: int(row[arm] == row["gold"]) for arm in ARMS}
        interaction = (hit["PF"] - hit["P"]) - (hit["F"] - hit["Q"])
        arms_by_task[row["task"]].append((row["item_id"], interaction, hit["G"] - hit["Q"]))
    rng = np.random.default_rng(2026111415)
    samples = np.zeros((10000, 2))
    for task in TASKS:
        rows = sorted(arms_by_task[task])
        values = np.array([r[1:] for r in rows], dtype=np.int8)
        n = len(rows)
        for start in range(0, 10000, 100):
            draw = rng.integers(0, n, size=(100, n), dtype=np.int32)
            samples[start:start + 100] += values[draw].mean(axis=1) * 100 / len(TASKS)
    bounds = np.quantile(samples, [0.0125, 0.9875], axis=0)
    print(json.dumps(dict(zip(("interaction_pp", "G_minus_Q_pp"), bounds.T.tolist())), indent=2))


if __name__ == "__main__":
    main()
