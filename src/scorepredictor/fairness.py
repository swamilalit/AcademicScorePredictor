"""Fairness audit: does the model miss struggling students more often in one group?

    python -m scorepredictor.fairness --stage mid     # writes reports/fairness_<stage>.json

`sex` is not a model input, but excluding a column doesn't guarantee equal treatment
(other features can act as proxies), so we measure error and at-risk recall per group.
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np

from .data import PASS_MARK, ROOT, TARGET, features, load, split


def audit(stage: str) -> dict:
    bundle = joblib.load(ROOT / "models" / f"{stage}.joblib")
    model, threshold = bundle["pipeline"], bundle["meta"]["threshold"]
    _, test = split(load())
    cats, nums = features(stage)
    test = test.assign(pred=model.predict(test[cats + nums]))
    out = {}
    for col in ("sex", "school", "address"):
        out[col] = {}
        for group, g in test.groupby(col):
            at_risk = g[TARGET] < PASS_MARK
            flagged = g["pred"] < threshold
            out[col][str(group)] = {
                "n": int(len(g)),
                "mae": round(float(np.mean(np.abs(g[TARGET] - g["pred"]))), 3),
                "at_risk_n": int(at_risk.sum()),
                "at_risk_recall": round(
                    float((flagged & at_risk).sum() / max(at_risk.sum(), 1)), 3
                ),
                "flag_rate": round(float(flagged.mean()), 3),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["start", "mid"], default="mid")
    args = ap.parse_args()
    result = audit(args.stage)
    (ROOT / "reports" / f"fairness_{args.stage}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
