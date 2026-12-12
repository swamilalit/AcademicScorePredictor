"""SHAP explanations: global drivers (for the report) and per-student reasons (for the API).

    python -m scorepredictor.explain --stage mid      # writes reports/shap_<stage>.png

A teacher acting on a flag needs to know *why*: "3 past failures, 14 absences" is
actionable, a bare score is not.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from .data import ROOT, TARGET, features, load, split

LABELS = {
    "failures": "past class failures",
    "absences": "absences",
    "G1": "first-period grade",
    "higher": "wants higher education",
    "studytime": "weekly study time",
    "schoolsup": "extra school support",
    "goout": "going out with friends",
    "Dalc": "workday alcohol use",
    "Walc": "weekend alcohol use",
    "Medu": "mother's education",
    "Fedu": "father's education",
    "age": "age",
    "subject": "course",
    "school": "school",
    "health": "health",
    "freetime": "free time",
    "famrel": "family relationship quality",
    "Mjob": "mother's job",
    "Fjob": "father's job",
    "activities": "extracurricular activities",
    "reason": "reason for choosing school",
    "paid": "paid extra classes",
    "traveltime": "travel time to school",
}


class Explainer:
    def __init__(self, pipeline):
        self.pre = pipeline.named_steps["pre"]
        self.explainer = shap.TreeExplainer(pipeline.named_steps["m"])
        self.names = list(self.pre.get_feature_names_out())

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.explainer.shap_values(self.pre.transform(X)))

    def reasons(self, X: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        out = []
        for (_, row_x), row in zip(X.iterrows(), self.shap_values(X), strict=True):
            idx = np.argsort(-np.abs(row))[:top]
            out.append(
                [
                    {
                        "feature": self._label(self.names[i], row_x),
                        "effect_on_grade": round(float(row[i]), 2),
                    }
                    for i in idx
                ]
            )
        return out

    @staticmethod
    def _label(name: str, row: pd.Series | None = None) -> str:
        if row is not None and name in row.index:  # numeric feature: show the student's value
            return f"{LABELS.get(name, name)} = {row[name]}"
        base, _, value = name.partition("_")
        label = LABELS.get(base, base)
        return f"{label} = {value}" if value else label


def global_importance(pipeline, X: pd.DataFrame) -> pd.Series:
    ex = Explainer(pipeline)
    vals = np.abs(ex.shap_values(X)).mean(axis=0)
    names = pd.Series(ex.names)
    # Fold one-hot columns back into their source feature.
    base = names.str.split("_").str[0]
    return pd.Series(vals).groupby(base.values).sum().sort_values(ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["start", "mid"], default="mid")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bundle = joblib.load(ROOT / "models" / f"{args.stage}.joblib")
    _, test = split(load())
    cats, nums = features(args.stage)
    imp = global_importance(bundle["pipeline"], test[cats + nums]).head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([LABELS.get(i, i) for i in imp.index], imp.values, color="#3b6ea5")
    ax.set_xlabel("mean |SHAP value| (grade points)")
    ax.set_title(f"What drives the predicted final grade ({args.stage} of term)")
    fig.tight_layout()
    out = Path(ROOT / "reports" / f"shap_{args.stage}.png")
    fig.savefig(out, dpi=150)
    print(imp[::-1].round(3).to_string())
    _ = TARGET


if __name__ == "__main__":
    main()
