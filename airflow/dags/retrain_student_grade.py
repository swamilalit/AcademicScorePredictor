"""Airflow DAG: retrain the grade models each term and promote only if they beat the champion.

    validate data -> check drift -> train start + mid (parallel) -> explain + fairness audit

`train` registers a new MLflow model version and moves the `champion` alias only when test
RMSE improves, so a bad retrain can never replace a good model in production. The API loads
whatever `champion` points at on its next restart.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.operators.bash import BashOperator

DEFAULT_ARGS = {"owner": "data-science", "retries": 1, "retry_delay": timedelta(minutes=10)}


@dag(
    dag_id="retrain_student_grade",
    schedule="0 6 1 2,9 *",  # 06:00 on 1 Feb and 1 Sep, after each term's grades are final
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["ml", "education", "retraining"],
)
def retrain_student_grade():
    @task
    def validate_data() -> int:
        from scorepredictor.data import load, validate

        df = load()
        if problems := validate(df):
            raise ValueError(f"data contract failed: {problems}")
        return len(df)

    @task
    def check_drift(n_rows: int) -> dict:
        from scorepredictor.data import load, split
        from scorepredictor.monitor import drift_report

        train, test = split(load())
        report = drift_report(train, test)
        if report["status"] == "alert":
            raise ValueError(f"feature drift too high to retrain blindly: {report['psi']}")
        return report

    train = {
        stage: BashOperator(
            task_id=f"train_{stage}",
            bash_command=f"python -m scorepredictor.train --stage {stage} --trials 40",
        )
        for stage in ("start", "mid")
    }
    audit = BashOperator(
        task_id="explain_and_audit",
        bash_command=(
            "python -m scorepredictor.explain --stage mid && "
            "python -m scorepredictor.fairness --stage mid && "
            "python -m scorepredictor.fairness --stage start"
        ),
    )

    drift = check_drift(validate_data())
    drift >> [train["start"], train["mid"]] >> audit


retrain_student_grade()
