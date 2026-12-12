import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scorepredictor import api
from scorepredictor.data import CATEGORICAL, NUMERIC, features, validate
from scorepredictor.monitor import drift_report, psi
from scorepredictor.train import candidates, pick_threshold, risk_metrics

CHOICES = {
    "school": ["GP", "MS"],
    "subject": ["math", "portuguese"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
}
RANGES = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 30),
}


def cohort(n=600, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.choice(CHOICES.get(c, ["yes", "no"]), n) for c in CATEGORICAL})
    for c, (lo, hi) in RANGES.items():
        df[c] = rng.integers(lo, hi + 1, n)
    df["G1"] = rng.integers(4, 19, n)
    df["G3"] = np.clip(
        df["G1"] - 2 * df["failures"] - df["absences"] // 10 + rng.normal(0, 1, n), 0, 20
    ).round()
    return df


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    df = cohort()
    out = tmp_path_factory.mktemp("models")
    for stage in ("start", "mid"):
        cats, nums = features(stage)
        pipe = candidates(stage)["LightGBM"].fit(df[cats + nums], df["G3"])
        meta = {
            "stage": stage,
            "model": "LightGBM (test)",
            "threshold": 10.5,
            "categorical": cats,
            "numeric": nums,
        }
        joblib.dump({"pipeline": pipe, "meta": meta}, out / f"{stage}.joblib")
    return out


def test_validate_catches_bad_rows():
    df = cohort()
    assert validate(df) == []
    bad = df.copy()
    bad.loc[0, "G3"] = 25
    assert "G3 outside 0-20" in validate(bad)
    assert validate(df.drop(columns=["absences"]))[0].startswith("missing columns")


def test_protected_attributes_are_not_features():
    for stage in ("start", "mid"):
        cats, nums = features(stage)
        assert "sex" not in cats + nums and "romantic" not in cats + nums
    assert "G1" not in features("start")[1] and "G1" in features("mid")[1]
    assert "G2" not in NUMERIC


def test_threshold_prefers_recall():
    y = np.array([5, 8, 9, 12, 14, 15, 16, 11])
    oof = np.array([9.5, 10.5, 10.8, 12.5, 14, 15, 16, 11.5])
    t = pick_threshold(y, oof)
    assert risk_metrics(y, oof, t)["at_risk_recall"] == 1.0


def test_psi_and_drift_report():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)) < 0.1
    assert psi(rng.normal(0, 1, 2000), rng.normal(2, 1, 2000)) > 0.25
    ref, cur = cohort(seed=1), cohort(seed=2)
    assert drift_report(ref, cur)["status"] == "stable"
    cur["absences"] = cur["absences"] + 25
    report = drift_report(ref, cur)
    assert report["status"] == "alert" and next(iter(report["psi"])) == "absences"


def test_api_routes_by_stage_and_explains(models_dir):
    api.app.dependency_overrides[api.get_models] = lambda: api.Models(models_dir)
    client = TestClient(api.app)
    student = cohort(1, seed=3).drop(columns=["G1", "G3"]).iloc[0].to_dict()
    student = {k: (v.item() if hasattr(v, "item") else v) for k, v in student.items()}

    r = client.post("/predict", json=student)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["stage"] == "start" and len(body["reasons"]) == 3

    r = client.post("/predict", json=student | {"G1": 6})
    assert r.json()["stage"] == "mid"
    assert client.post("/predict", json=student | {"absences": -1}).status_code == 422
    api.app.dependency_overrides.clear()
