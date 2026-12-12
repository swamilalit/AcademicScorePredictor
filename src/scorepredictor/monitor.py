"""Feature drift between the training data and a new cohort (PSI per numeric feature).

    python -m scorepredictor.monitor new_cohort.csv

A new intake can differ from the training cohort (another school, a policy change on
absences). PSI > 0.25 on an important feature means the model should be re-validated
before its flags are trusted.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .data import NUMERIC, load, split


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature: compare category shares instead
        edges = np.unique(np.concatenate([reference, current]))
        edges = np.append(edges, edges[-1] + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-4, None)
    cur = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    scores = {
        c: round(psi(reference[c].to_numpy(float), current[c].to_numpy(float)), 4) for c in NUMERIC
    }
    worst = max(scores.values())
    return {
        "status": "stable" if worst < 0.1 else "investigate" if worst < 0.25 else "alert",
        "psi": dict(sorted(scores.items(), key=lambda kv: -kv[1])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("current", help="CSV of the new cohort (same columns as the UCI data)")
    args = ap.parse_args()
    train, _ = split(load())
    report = drift_report(train, pd.read_csv(args.current, sep=None, engine="python"))
    print(json.dumps(report, indent=2))
    raise SystemExit(2 if report["status"] == "alert" else 0)


if __name__ == "__main__":
    main()
