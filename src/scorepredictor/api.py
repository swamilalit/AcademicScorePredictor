"""FastAPI service: predicted final grade, at-risk flag, and the top reasons.

    uvicorn scorepredictor.api:app --port 8000

If `G1` (first-period grade) is in the request the mid-term model is used, otherwise the
start-of-term model. Each model's flag threshold comes from its training run.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from .data import ROOT

app = FastAPI(title="AcademicScorePredictor", version="1.0.0")
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))

YesNo = Literal["yes", "no"]


class Student(BaseModel):
    school: Literal["GP", "MS"]
    subject: Literal["math", "portuguese"]
    age: int = Field(ge=15, le=22)
    address: Literal["U", "R"]
    famsize: Literal["LE3", "GT3"]
    Pstatus: Literal["T", "A"]
    Medu: int = Field(ge=0, le=4)
    Fedu: int = Field(ge=0, le=4)
    Mjob: Literal["teacher", "health", "services", "at_home", "other"]
    Fjob: Literal["teacher", "health", "services", "at_home", "other"]
    reason: Literal["home", "reputation", "course", "other"]
    guardian: Literal["mother", "father", "other"]
    traveltime: int = Field(ge=1, le=4)
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=4)
    schoolsup: YesNo
    famsup: YesNo
    paid: YesNo
    activities: YesNo
    nursery: YesNo
    higher: YesNo
    internet: YesNo
    famrel: int = Field(ge=1, le=5)
    freetime: int = Field(ge=1, le=5)
    goout: int = Field(ge=1, le=5)
    Dalc: int = Field(ge=1, le=5)
    Walc: int = Field(ge=1, le=5)
    health: int = Field(ge=1, le=5)
    absences: int = Field(ge=0, le=93)
    G1: int | None = Field(default=None, ge=0, le=20)


class Reason(BaseModel):
    feature: str
    effect_on_grade: float


class Prediction(BaseModel):
    predicted_grade: float
    at_risk: bool
    stage: Literal["start", "mid"]
    model_version: str
    reasons: list[Reason]


class Models:
    def __init__(self, models_dir: Path = MODELS_DIR):
        from .explain import Explainer

        self.bundles = {s: joblib.load(models_dir / f"{s}.joblib") for s in ("start", "mid")}
        self.explainers = {s: Explainer(b["pipeline"]) for s, b in self.bundles.items()}

    def predict(self, student: Student) -> Prediction:
        stage = "mid" if student.G1 is not None else "start"
        meta = self.bundles[stage]["meta"]
        X = pd.DataFrame([student.model_dump()])[meta["categorical"] + meta["numeric"]]
        grade = float(self.bundles[stage]["pipeline"].predict(X)[0])
        reasons = self.explainers[stage].reasons(X)[0]
        return Prediction(
            predicted_grade=round(grade, 2),
            at_risk=grade < meta["threshold"],
            stage=stage,
            model_version=meta["model"],
            reasons=[Reason(**r) for r in reasons],
        )


@lru_cache(maxsize=1)
def get_models() -> Models:
    return Models()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(student: Student, models: Models = Depends(get_models)) -> Prediction:
    return models.predict(student)
