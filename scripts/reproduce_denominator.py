#!/usr/bin/env python3
"""Recompute the first-projection denominator exchange from paired document NLLs.

Q and P0 are the original and repaired projection. D substitutes only the
repaired denominator into Q; N restores the original denominator in P0.
"""

import csv
import json
import math
from pathlib import Path
from statistics import fmean


DATA = Path(__file__).resolve().parents[1] / "data" / "ripple-denominator.csv"


def reproduce(path):
    forward, reverse, full = [], [], []
    seen = set()
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = ("Q", "D", "N", "P0")
        if not {"doc_id", *fields}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected columns doc_id, Q, D, N, P0")
        for row in reader:
            doc = row["doc_id"]
            if not doc or doc in seen:
                raise ValueError(f"{path.name}:{reader.line_num}: empty or duplicate document ID")
            seen.add(doc)
            q, d, n, p0 = (float(row[arm]) for arm in fields)
            if any(not math.isfinite(v) or v < 0 for v in (q, d, n, p0)):
                raise ValueError(f"{path.name}:{reader.line_num}: expected finite nonnegative NLL")
            forward.append(d - q)
            reverse.append(n - p0)
            full.append(p0 - q)

    if len(seen) != 128:
        raise ValueError(f"Expected 128 paired documents; found {len(seen)}")
    full_change = fmean(full)
    if full_change == 0:
        raise ValueError("Reduction share is undefined when the whole projection gives zero change")
    return {
        "documents": len(seen),
        "mean_nll_change_nat_per_token": {
            "D_minus_Q": fmean(forward),
            "N_minus_P0": fmean(reverse),
            "P0_minus_Q": full_change,
        },
        "documents_with_lower_NLL_after_D": sum(x < 0 for x in forward),
        "documents_with_higher_NLL_after_N_relative_to_P0": sum(x > 0 for x in reverse),
        "fraction_of_P0_loss_reduction_obtained_by_D": fmean(forward) / full_change,
    }


if __name__ == "__main__":
    print(json.dumps(reproduce(DATA), indent=2, allow_nan=False))
