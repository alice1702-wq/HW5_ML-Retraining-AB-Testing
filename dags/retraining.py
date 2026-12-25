"""Ежедневный DAG; запуск через conf={"scenario":"control"|"drift"}."""
import os
import json
from pathlib import Path
import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule

ROOT=Path(os.environ.get("HW5_ROOT",Path(__file__).resolve().parents[1]))
ML_PYTHON=os.environ.get("ML_PYTHON",str(ROOT/".venv/bin/python"))
REPORT=Path(os.environ.get("HW5_REPORT_DIR",ROOT/"reports"))
SCENARIO="{{ dag_run.conf.get('scenario', 'drift') if dag_run else 'drift' }}"

def select_branch(**context):
    scenario=(context["dag_run"].conf or {}).get("scenario","drift")
    if scenario not in ("control","drift"):
        raise ValueError("Invalid scenario")
    result=json.loads((REPORT/f"psi_{scenario}.json").read_text())
    return "retrain_automl" if result["retrain"] else "skip_retraining"

with DAG("titanic_retraining",start_date=pendulum.datetime(2025,1,1,tz="UTC"),
         schedule="@daily",catchup=False,max_active_runs=1,
         tags=["mlops","retraining"]) as dag:
    def cli(task, step, use_scenario=False):
        suffix=" --scenario \"$SCENARIO\"" if use_scenario else ""
        return BashOperator(task_id=task,bash_command=f'"{ML_PYTHON}" -m src.cli {step}{suffix}',
                            cwd=str(ROOT),env={"SCENARIO":SCENARIO},append_env=True)
    load_current=cli("load_current","prepare")
    schema=cli("validate_schema","schema",True)
    monitor=cli("monitor_drift","monitor",True)
    branch=BranchPythonOperator(task_id="choose_path",python_callable=select_branch)
    skip=EmptyOperator(task_id="skip_retraining")
    train=cli("retrain_automl","automl")
    val=cli("validate_candidate","evaluate")
    register=cli("register_candidate","register")
    finish=EmptyOperator(task_id="save_results",trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    load_current >> schema >> monitor >> branch
    branch >> skip >> finish
    branch >> train >> val >> register >> finish
