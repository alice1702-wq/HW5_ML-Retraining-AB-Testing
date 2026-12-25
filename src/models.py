"""MLflow registry и единый интерфейс моделей."""
import json
from pathlib import Path
import joblib
import mlflow
import mlflow.pyfunc
import pandas as pd
import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from catboost import CatBoostClassifier
from .config import *
from .data import normalize, read_frame
from .evaluation import quality


def configure():
    mlflow.set_tracking_uri(TRACKING_URI)


class ProbabilityModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.pipeline = joblib.load(context.artifacts["pipeline"])

    def predict(self, context, model_input, params=None):
        data = normalize(pd.DataFrame(model_input))[FEATURES]
        p = self.pipeline.predict_proba(data)[:,1]
        return pd.DataFrame({"prediction": (p >= .5).astype(int), "probability":p})


def local_quality(model, frame):
    proba = model.predict_proba(frame[FEATURES])[:,1]
    return quality(frame[TARGET], (proba >= .5).astype(int), proba)


def registry_quality(model, frame):
    p = model.predict(frame[FEATURES])
    return quality(frame[TARGET],p.prediction,p.probability)


def log_pipeline(path, name, metrics, params):
    import mlflow
    configure()
    mlflow.set_experiment("Titanic-registry")
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k:v for k,v in metrics.items() if isinstance(v,(int,float))})
        mlflow.log_dict(metrics, "validation_metrics.json")
        mlflow.pyfunc.log_model("model", python_model=ProbabilityModel(),
                              artifacts={"pipeline":str(path)},
                              pip_requirements=["mlflow==2.16.2","pycaret==3.3.2","scikit-learn==1.4.2",
                                                "catboost==1.2.8","numpy==1.26.4","pandas==2.1.4",
                                                "joblib==1.3.2","lightgbm==4.5.0"])
        uri = f"runs:/{run.info.run_id}/model"
        result = mlflow.register_model(uri,MODEL_NAME)
        return result.version, run.info.run_id


def baseline():
    configure()
    train = read_frame(DATA_DIR / "train.csv")
    val = read_frame(DATA_DIR / "validation.csv")
    preprocessor = ColumnTransformer([("num",SimpleImputer(strategy="median"),NUM),
                                      ("cat",OneHotEncoder(handle_unknown="ignore"),CAT)])
    clf = CatBoostClassifier(iterations=350,depth=4,learning_rate=.05,random_seed=SEED,
                            verbose=False,thread_count=2,allow_writing_files=False)
    pipe = Pipeline([("preprocess",preprocessor),("model",clf)])
    pipe.fit(train[FEATURES],train[TARGET])
    metrics = local_quality(pipe,val)
    path = DATA_DIR / "model_a.pkl"
    joblib.dump(pipe,path)
    version, run_id = log_pipeline(path,"A-CatBoost",metrics,
                                   {"algorithm":"CatBoost","iterations":350,"depth":4,
                                    "learning_rate":.05,"seed":SEED})
    client = MlflowClient()
    client.transition_model_version_stage(MODEL_NAME,version,"Production",archive_existing_versions=True)
    loaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
    assert np.allclose(loaded.predict(val[FEATURES]).probability,pipe.predict_proba(val[FEATURES])[:,1])
    out = {"version":version,"run_id":run_id,"validation":metrics,"stage":"Production","registry_predictions_match":True}
    (REPORT_DIR/"model_a.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))
