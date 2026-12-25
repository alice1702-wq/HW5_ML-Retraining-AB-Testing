"""Flask-router: стабильный hashing, динамический трафик, SQLite-журнал."""
import hashlib
import hmac
import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
import threading
import pandas as pd
import mlflow
from flask import Flask,request,jsonify
from mlflow.tracking import MlflowClient
from src.config import *
from src.data import normalize
from src.evaluation import quality

def assignment(user_id,a_share,experiment):
    token=f"{experiment}:{user_id}".encode()
    bucket=int.from_bytes(hashlib.sha256(token).digest()[:8],"big") / 2**64
    return "A" if bucket < a_share else "B"

def create_app(models=None,versions=None,db_path=None):
    app=Flask(__name__)
    if models is None:
        mlflow.set_tracking_uri(TRACKING_URI)
        client=MlflowClient()
        versions={g:client.get_latest_versions(MODEL_NAME,stages=[stage])[0].version
                  for g,stage in [("A","Production"),("B","Staging")]}
        models={g:mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{v}") for g,v in versions.items()}
    path=Path(db_path or os.environ.get("AB_DB_PATH",str(DATA_DIR/"ab.sqlite")))
    path.parent.mkdir(parents=True,exist_ok=True)
    def conn():
        c=sqlite3.connect(path,timeout=30)
        c.row_factory=sqlite3.Row
        return c
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS requests (
            request_id TEXT PRIMARY KEY, experiment TEXT NOT NULL, user_id TEXT NOT NULL,
            experiment_group TEXT NOT NULL, version TEXT NOT NULL, features TEXT NOT NULL,
            prediction INTEGER, probability REAL, latency_ms REAL NOT NULL, status INTEGER NOT NULL,
            actual INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS traffic (
            id INTEGER PRIMARY KEY CHECK(id=1), a_share REAL NOT NULL, experiment TEXT NOT NULL
        );
        INSERT OR IGNORE INTO traffic VALUES(1,0.5,'main');
        """)
    lock=threading.Lock()
    token=os.environ.get("TRAFFIC_TOKEN","")
    def settings():
        with conn() as c:
            r=c.execute("SELECT a_share, experiment FROM traffic WHERE id=1").fetchone()
            return r["a_share"],r["experiment"]

    @app.get("/health")
    def health():
        return jsonify({"status":"ok","versions":versions})

    @app.get("/traffic")
    def get_traffic():
        a,exp=settings()
        return jsonify({"A":a,"B":1-a,"experiment":exp})

    @app.put("/traffic")
    def put_traffic():
        if not token or not hmac.compare_digest(request.headers.get("X-Admin-Token",""),token):
            return jsonify(error="Unauthorized"),401
        b=request.get_json(silent=True) or {}
        try:
            a=float(b["A"]); exp=str(b["experiment"])
            if not 0 <= a <= 1 or not exp or len(exp)>80: raise ValueError()
        except (KeyError,ValueError,TypeError):
            return jsonify(error="A must be in [0,1] and experiment nonempty"),400
        with conn() as c:
            c.execute("UPDATE traffic SET a_share=?,experiment=? WHERE id=1",(a,exp))
        return get_traffic()

    @app.post("/predict")
    def predict():
        start=time.perf_counter()
        b=request.get_json(silent=True) or {}
        try:
            user_id=str(b["user_id"])
            f=b["features"]
            if not user_id or not isinstance(f,dict) or set(f)!=set(FEATURES):
                raise ValueError()
        except (ValueError,KeyError,TypeError):
            return jsonify(error="Expected user_id + all seven features"),400
        share,exp=settings()
        group=assignment(user_id,share,exp)
        rid=str(uuid.uuid4())
        pred=prob=None
        status=200
        try:
            inp=normalize(pd.DataFrame([f]))[FEATURES]
            if inp.iloc[0].pclass not in ("1","2","3") or inp.iloc[0].sex not in ("male","female"):
                raise ValueError("Invalid categorical data")
            with lock:
                out=models[group].predict(inp)
            pred=int(out.iloc[0].prediction)
            prob=float(out.iloc[0].probability)
        except Exception as e:
            app.logger.exception("Prediction failed")
            status=500
        latency=(time.perf_counter()-start)*1000
        with conn() as c:
            c.execute("""INSERT INTO requests
                (request_id,experiment,user_id,experiment_group,version,features,prediction,probability,latency_ms,status)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (rid,exp,user_id,group,str(versions[group]),json.dumps(f),pred,prob,latency,status))
        data={"request_id":rid,"group":group,"model_version":str(versions[group]),"experiment":exp,
              "prediction":pred,"probability":prob,"latency_ms":latency}
        return jsonify(data),status

    @app.post("/feedback")
    def feedback():
        body=request.get_json(silent=True) or {}
        rid=body.get("request_id")
        if body.get("actual") not in (0,1) or not rid:
            return jsonify(error="Invalid feedback"),400
        with conn() as c:
            row=c.execute("SELECT actual FROM requests WHERE request_id=? AND status=200",(rid,)).fetchone()
            if row is None:return jsonify(error="Unknown request"),404
            if row["actual"] is not None and row["actual"] != body["actual"]:
                return jsonify(error="Conflicting feedback"),409
            c.execute("UPDATE requests SET actual=? WHERE request_id=?",(body["actual"],rid))
        return jsonify(status="recorded")

    @app.get("/metrics")
    def metrics():
        exp=request.args.get("experiment",settings()[1])
        result={}
        with conn() as c:
            for g in ("A","B"):
                df=pd.read_sql_query("SELECT * FROM requests WHERE experiment=? AND experiment_group=?",c,params=[exp,g])
                valid=df[df.status.eq(200)&df.actual.notna()]
                result[g]={"requests":len(df),"error_rate":float(df.status.ne(200).mean()) if len(df) else 0,
                           "mean_latency_ms":float(df.latency_ms.mean()) if len(df) else None,
                           "with_feedback":len(valid)}
                if len(valid):
                    result[g].update(quality(valid.actual,valid.prediction,valid.probability))
        return jsonify({"experiment":exp,"groups":result})

    return app

if __name__=="__main__":
    create_app().run(host=os.getenv("FLASK_HOST","127.0.0.1"),port=int(os.getenv("FLASK_PORT","8000")),threaded=True)
