# AcademicScorePredictor

**An early-warning system that flags students likely to fail, early enough for a teacher to step in, and says why.** Tuned XGBoost/LightGBM on 1,044 students, SHAP reasons for every prediction, a fairness audit, MLflow model registry with champion/challenger promotion, an Airflow retraining DAG, and a FastAPI service shipped as a Docker image.

[![CI](https://github.com/swamilalit/AcademicScorePredictor/actions/workflows/ci.yml/badge.svg)](https://github.com/swamilalit/AcademicScorePredictor/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-LightGBM-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## The problem

In the [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) data, 22% of students fail the course (final grade below 10/20). A prediction is only useful if it arrives while there is still time to act, so the design question is **when** to predict, not just how:

| Prediction point | What's known | Use |
|---|---|---|
| **Start of term** | Background, study habits, past failures, absences | Plan support before any test |
| **Mid-term** | All of the above + first-period grade (G1) | Target tutoring with high precision |

The second-period grade (G2) is never used: it predicts the final grade almost perfectly, but it arrives too late to change anything. A model that uses it looks far more accurate than one anyone could act on.

## Results

Held-out test set: 209 students (20%, stratified on pass/fail, seed 42). Model choice and the at-risk threshold are decided on 5-fold CV of the training set only. Details: [`reports/`](reports/).

| | Start of term | Mid-term (with G1) |
|---|---|---|
| Chosen model (best CV RMSE of 7) | LightGBM, Optuna-tuned | XGBoost, Optuna-tuned |
| Test RMSE (grade points, 0–20) | 3.06 | **1.96** |
| vs. predicting the mean (RMSE 3.95) | −22% | **−50%** |
| R² | 0.39 | 0.75 |
| **At-risk students caught (recall)** | 91% | 89% |
| Precision of a flag | 34% | **59%** |
| Share of class flagged | 58% | 34% |

At the start of term, catching 9 in 10 failing students means flagging more than half the class, which is useful for planning but too broad for one-to-one tutoring. Once G1 is in, the same recall needs a third of the class and a flag is right 3 times in 5. The flag threshold is chosen to maximise F2, because missing a struggling student costs more than an unneeded check-in.

<details>
<summary>All candidates (5-fold CV RMSE on the training set)</summary>

| Model | Start of term | Mid-term |
|---|---|---|
| Mean baseline | 3.85 | 3.85 |
| Ridge | 3.46 | 2.26 |
| Random forest | 3.22 | 2.07 |
| XGBoost | 3.18 | 2.11 |
| LightGBM | 3.20 | 2.08 |
| XGBoost, Optuna (40 trials) | 3.16 | **1.98** |
| LightGBM, Optuna (40 trials) | **3.16** | 2.00 |

Tuning buys ~1–5%. The bigger gain comes from framing (adding G1), not from the algorithm.
</details>

### Why a student is flagged

Every API response carries its top three SHAP reasons. A real test-set student who finished on 9/20:

```json
{"predicted_grade": 9.21, "at_risk": true, "stage": "mid", "model_version": "XGBoost (tuned)",
 "reasons": [{"feature": "first-period grade = 8", "effect_on_grade": -2.97},
             {"feature": "absences = 6",           "effect_on_grade":  0.78},
             {"feature": "course = math",          "effect_on_grade": -0.42}]}
```

The start-of-term model predicted 12.2 for the same student and did not flag them. That miss is the reason both stages exist.

<p align="center"><img src="reports/shap_mid.png" width="560" alt="SHAP feature importance, mid-term model"></p>

### Fairness audit

`sex` and `romantic` are deliberately **not** model inputs. Leaving a column out doesn't guarantee equal treatment, since other features can stand in for it, so [`fairness.py`](src/scorepredictor/fairness.py) measures outcomes per group on the test set:

| Mid-term model | Students | At risk | Caught (recall) | MAE |
|---|---|---|---|---|
| Female | 115 | 23 | 91% | 1.43 |
| Male | 94 | 23 | 87% | 1.31 |

With 23 at-risk students per group, one student moves recall by ~4 points, so this gap is within noise. The audit runs in the retraining DAG so a real gap would show up as data grows. Start-of-term and per-school numbers: `reports/fairness_*.json`.

## Architecture

```mermaid
flowchart LR
    subgraph Airflow["Airflow: retrain_student_grade (1 Feb, 1 Sep)"]
        V[Validate data<br/>schema + ranges] --> DR[Drift check<br/>PSI per feature]
        DR --> TS[Train start-of-term] & TM[Train mid-term]
        TS & TM --> AU[SHAP + fairness audit]
    end
    TS & TM -->|"CV: 5 models + Optuna<br/>test once"| ML[(MLflow registry)]
    ML -->|"promote to @champion<br/>only if test RMSE improves"| C[Champion models]
    C --> API[FastAPI /predict<br/>routes by stage, SHAP reasons]
    API --> D[Docker image<br/>→ Kubernetes]
```

| Practice | Where |
|---|---|
| Data contract checked before every training | `data.validate`, first DAG task |
| Leakage control: G2 excluded, threshold set on out-of-fold predictions, test set used once | `data.py`, `train.py` |
| Experiment tracking + model registry, champion/challenger promotion | `train.register` (MLflow, SQLite backend) |
| Explainability per prediction | `explain.py`, returned by the API |
| Fairness audit per release | `fairness.py`, DAG task |
| Drift monitoring on new cohorts | `monitor.py` (PSI; > 0.25 blocks blind retraining) |
| Input validation (ranges, categories) | Pydantic schema in `api.py` (bad input → 422) |
| Reproducible image: models trained in the build stage | `Dockerfile` (multi-stage, non-root) |
| CI: lint, tests, DAG compile, image build + live `/predict` smoke test, manifest validation, GHCR push | `.github/workflows/ci.yml` |

## Quickstart

```bash
git clone https://github.com/swamilalit/AcademicScorePredictor.git && cd AcademicScorePredictor
uv venv && uv pip install -e ".[train,serve,dev]"

python -m scorepredictor.train --stage start --trials 40   # downloads the UCI data on first run
python -m scorepredictor.train --stage mid   --trials 40
python -m scorepredictor.explain --stage mid               # reports/shap_mid.png
python -m scorepredictor.fairness --stage mid
mlflow ui --backend-store-uri sqlite:///mlflow.db          # runs, versions, @champion alias

uvicorn scorepredictor.api:app --port 8000
curl -s localhost:8000/predict -H 'content-type: application/json' -d @tests/sample_student.json
```

Docker / Kubernetes:

```bash
docker build -t student-grade .            # trains both models inside the build
docker run -p 8000:8000 student-grade
kubectl apply -f deploy/k8s/deployment.yaml
```

Airflow: copy `airflow/dags/retrain_student_grade.py` into your DAGs folder with this package installed in the worker image.

## Project layout

```
src/scorepredictor/
  data.py       download, features per stage, split, data contract
  train.py      CV model comparison, Optuna tuning, threshold, MLflow registry
  explain.py    SHAP global importance + per-student reasons
  fairness.py   per-group error and recall      monitor.py   PSI feature drift
  api.py        FastAPI service with Pydantic validation
airflow/dags/   termly retraining DAG
deploy/k8s/     Deployment (rolling, zero downtime) + Service
reports/        measured results, SHAP charts, fairness audits, test predictions
tests/          unit + API tests on a synthetic cohort (no download needed)
```

## Data

P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, 2008. UCI Machine Learning Repository, CC BY 4.0. Two Portuguese schools; Maths (395 students) and Portuguese (649) courses are combined with a `course` feature.

## Limitations

- 1,044 students from two schools in one country and one year; any new school should be checked with `monitor.py` and re-validated before its flags are trusted.
- 53 students (5%) have a final grade of 0 (they left the course). These are kept, because dropping out is exactly what the system should catch, but they make RMSE look worse than typical errors (mid-term model: median absolute error 0.99 vs MAE 1.38).
- A flag is a prompt for a conversation, not a decision about a student.

## License

MIT. Built by [Lalit Swami](https://swamilalit.github.io) · [LinkedIn](https://www.linkedin.com/in/lalit-swami/)
