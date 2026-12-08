"""Monday 06:00 scoring run for the retention team.

    refresh_snapshots -> validate -> score_top_100 -> publish_to_postgres -> generate_briefs
                                                   \-> monitor_drift

Each task calls the `churnlab` CLI from the project's own virtualenv (see docker/Dockerfile.airflow),
so Airflow orchestrates but does not import the modeling code. In a real deployment, the
`refresh_snapshots` step would first land the warehouse extracts; here the synthetic raw tables are
already on disk. Retraining is a separate, manually triggered DAG: the model is only replaced after
the evaluation report has been reviewed.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow.operators.bash import BashOperator

from airflow import DAG

CHURNLAB = os.environ.get("CHURNLAB_BIN", "churnlab")
HOME = os.environ.get("CHURNLAB_HOME", "/opt/churnlab")

default_args = {
    "owner": "retention-analytics",
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": False,
}

with DAG(
    dag_id="weekly_churn_scoring",
    description="Score active accounts every Monday and publish the top-100 retention list",
    schedule="0 6 * * 1",  # Mondays 06:00
    start_date=datetime(2025, 9, 29),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["churn", "retention"],
) as dag:
    env = {
        "CHURNLAB_CONFIG": f"{HOME}/configs/config.yaml",
        **{
            k: v
            for k, v in os.environ.items()
            if k in ("DATABASE_URL", "MONGO_URL", "OPENAI_API_KEY")
        },
    }
    cd = f"cd {HOME} && "

    refresh = BashOperator(
        task_id="refresh_snapshots", bash_command=cd + f"{CHURNLAB} snapshots", env=env
    )
    # pandera contracts run inside `snapshots`; this task re-runs the leakage/label unit checks.
    # The run for the week ending on Monday M has data_interval_end = M 06:00 -> score Monday M.
    monday = "{{ data_interval_end | ds }}"
    score = BashOperator(
        task_id="score_top_100", bash_command=cd + f"{CHURNLAB} score --week {monday}", env=env
    )
    publish = BashOperator(
        task_id="publish_to_postgres", bash_command=cd + f"{CHURNLAB} load-postgres", env=env
    )
    briefs = BashOperator(
        task_id="generate_call_briefs",
        bash_command=cd + f"{CHURNLAB} briefs --week {monday} --limit 100",
        env=env,
    )
    monitor = BashOperator(
        task_id="monitor_drift", bash_command=cd + f"{CHURNLAB} monitor", env=env
    )

    refresh >> score >> [publish, monitor]
    publish >> briefs
