"""Реальный PyCaret: setup → compare_models → save_model."""
import json
import os
from pathlib import Path
import joblib
import pandas as pd
import mlflow
from .config import *
from .data import read_frame
from .models import configure, log_pipeline, local_quality, registry_quality
from mlflow.tracking import MlflowClient


def automl():
    # Новые размеченные записи объединяем с исходной обучающей частью.
    # Validation и AB не доступны AutoML.
    configure()
    from pycaret.classification import ClassificationExperiment
    training = pd.concat([read_frame(DATA_DIR/"train.csv"),read_frame(DATA_DIR/"drift.csv")])
    assert training[ID].is_unique
    frame = training[[*FEATURES,TARGET]].reset_index(drop=True)
    exp=ClassificationExperiment()
    exp.setup(data=frame,target=TARGET,session_id=SEED,train_size=.8,
              categorical_features=CAT,numeric_features=NUM,fold_strategy="stratifiedkfold",fold=3,
              log_experiment=True,experiment_name="Titanic-PyCaret",n_jobs=2,
              html=False,verbose=False,system_log=False)
    best = exp.compare_models(include=["lr","rf","gbc","catboost","lightgbm"],sort="F1",errors="raise",verbose=False)
    table=exp.pull().reset_index().rename(columns={"index":"model_id"})
    table.to_csv(REPORT_DIR/"automl_comparison.csv",index=False)
    best_name=type(best).__name__
    print(table.to_string(index=False),flush=True)
    # Финальное обучение на всех строках обучающей объединённой выборки.
    final=exp.finalize_model(best)
    exp.save_model(final,str(DATA_DIR/"model_b"),verbose=False)
    params = {k:str(v) for k,v in best.get_params().items()}
    (REPORT_DIR/"automl_best_params.json").write_text(json.dumps(params,indent=2),encoding="utf-8")
    ids=mlflow.search_runs(experiment_ids=[mlflow.get_experiment_by_name("Titanic-PyCaret").experiment_id])
    ids[["run_id","status"]].to_csv(REPORT_DIR/"automl_runs.csv",index=False)
    meta={"algorithm":best_name,"params":params,"training_n":len(frame),"experiment":"Titanic-PyCaret",
          "experiment_id":mlflow.get_experiment_by_name("Titanic-PyCaret").experiment_id}
    (REPORT_DIR/"automl.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(meta,indent=2),flush=True)


def evaluate():
    configure()
    val=read_frame(DATA_DIR/"validation.csv")
    candidate=joblib.load(DATA_DIR/"model_b.pkl")
    b=local_quality(candidate,val)
    a=registry_quality(mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/Production"),val)
    # Предварительный контроль: не более 0.10 F1 и 0.15 recall потери.
    passed=b["f1"] >= a["f1"]-.10 and b["recall"] >= a["recall"]-.15
    meta={"A":a,"B":b,"passed":passed,"max_f1_loss":.10,"max_recall_loss":.15}
    (REPORT_DIR/"candidate_validation.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(meta,indent=2))


def register():
    configure()
    check=json.loads((REPORT_DIR/"candidate_validation.json").read_text(encoding="utf-8"))
    meta=json.loads((REPORT_DIR/"automl.json").read_text(encoding="utf-8"))
    version,run_id=log_pipeline(DATA_DIR/"model_b.pkl","B-PyCaret-"+meta["algorithm"],check["B"],meta["params"])
    client=MlflowClient()
    stage="None"
    if check["passed"]:
        client.transition_model_version_stage(MODEL_NAME,version,"Staging",archive_existing_versions=True)
        stage="Staging"
    loaded=mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
    val=read_frame(DATA_DIR/"validation.csv")
    import numpy as np
    pipeline=joblib.load(DATA_DIR/"model_b.pkl")
    assert np.allclose(loaded.predict(val[FEATURES]).probability,pipeline.predict_proba(val[FEATURES])[:,1])
    result={"version":version,"run_id":run_id,"stage":stage,"registry_predictions_match":True}
    (REPORT_DIR/"model_b.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
