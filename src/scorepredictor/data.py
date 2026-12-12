"""UCI Student Performance data (Cortez & Silva, 2008): 1,044 students in two Portuguese
secondary schools, Maths and Portuguese courses, final grade G3 on a 0-20 scale.

Two prediction points, because when you predict decides what you can use:
- "start": start of term. No grades yet; only background, habits and history.
- "mid":   after the first-period grade G1 is known.
G2 (second-period grade) is never used: it arrives too late to change anything.

Fairness by design: `sex` and `romantic` are not model inputs. `sex` is kept only to audit
error and at-risk recall per group (see fairness.py).
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
# Working directory for data/, models/, reports/ and mlflow.db. Defaults to where you run the
# commands (the repo root in development, /app in Docker); override with SCOREPREDICTOR_HOME.
ROOT = Path(os.environ.get("SCOREPREDICTOR_HOME", Path.cwd()))
RAW = ROOT / "data" / "raw"
SEED = 42
PASS_MARK = 10  # Portuguese system: below 10/20 is a fail
TARGET = "G3"

CATEGORICAL = [
    "school",
    "subject",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
]
NUMERIC = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]
EXCLUDED = ["sex", "romantic"]  # protected / private; audit only
STAGES = {"start": [], "mid": ["G1"]}


def features(stage: str) -> tuple[list[str], list[str]]:
    return CATEGORICAL, NUMERIC + STAGES[stage]


def download(raw_dir: Path = RAW) -> None:
    if (raw_dir / "student-por.csv").exists():
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL, timeout=60).read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("student.zip")))
    for name in ("student-mat.csv", "student-por.csv"):
        (raw_dir / name).write_bytes(inner.read(name))


def load(raw_dir: Path = RAW) -> pd.DataFrame:
    download(raw_dir)
    frames = []
    for subject, name in (("math", "student-mat.csv"), ("portuguese", "student-por.csv")):
        df = pd.read_csv(raw_dir / name, sep=";")
        df["subject"] = subject
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for col in ("G1", "G2", "G3"):
        df[col] = pd.to_numeric(df[col])
    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20, stratified on pass/fail so the test set has its share of at-risk students."""
    return train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=(df[TARGET] < PASS_MARK).astype(int)
    )


def validate(df: pd.DataFrame) -> list[str]:
    """Cheap data contract checks run before every training (and by the Airflow DAG)."""
    problems = []
    cats, nums = features("mid")
    missing = [c for c in cats + nums + [TARGET] if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df[cats + nums + [TARGET]].isna().any().any():
        problems.append("null values present")
    if not df[TARGET].between(0, 20).all():
        problems.append("G3 outside 0-20")
    if not df["absences"].between(0, 93).all():
        problems.append("absences outside 0-93")
    if len(df) < 500:
        problems.append(f"only {len(df)} rows")
    return problems
