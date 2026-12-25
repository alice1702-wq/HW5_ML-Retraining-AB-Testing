"""Реальные HTTP-запросы к запущенному Flask. Основной эксперимент только один раз."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from src.config import *
from src.data import read_frame
from src.evaluation import compare_groups,decide

BASE=os.getenv("AB_URL","http://127.0.0.1:8000")
TOKEN=os.environ["TRAFFIC_TOKEN"]
session=requests.Session()

def request(method,path,**kwargs):
    r=session.request(method,BASE+path,timeout=60,**kwargs)
    r.raise_for_status()
    return r.json()

def traffic(a,experiment):
    return request("PUT","/traffic",json={"A":a,"experiment":experiment},headers={"X-Admin-Token":TOKEN})

def predict(user,features):
    # requests.JSON запрещает NaN; превращаем отсутствующие числа в null.
    payload={k:(None if pd.isna(v) else v.item() if hasattr(v,"item") else v) for k,v in features.items()}
    r=session.post(BASE+"/predict",json={"user_id":user,"features":payload},timeout=60)
    data=r.json(); data["status"]=r.status_code
    return data

def main():
    report=REPORT_DIR
    data=read_frame(DATA_DIR/"ab.csv")
    if (report/"ab_results.json").exists():
        raise SystemExit("Основной эксперимент уже проведён. Для нового независимого цикла используйте чистые данные и Registry.")
    health=request("GET","/health")
    print("Registry models:",health,flush=True)
    example=read_frame(DATA_DIR/"validation.csv").iloc[0][FEATURES].to_dict()
    # Отдельная демонстрация трафика; не участвует в статистике main.
    demos={}
    for share,name in ((.5,"demo_50"),(.7,"demo_70")):
        print("Traffic config:",traffic(share,name),flush=True)
        counts={"A":0,"B":0}
        for i in range(100):
            out=predict(f"demo-{i}",example)
            if out["status"]==200: counts[out["group"]]+=1
        demos[name]={"target_A":share,"counts":counts}
        print(name,counts,flush=True)
    main_cfg=traffic(.5,"main")
    prior=request("GET","/metrics?experiment=main")
    if sum(g["requests"] for g in prior["groups"].values()):
        raise RuntimeError("Журнал main не пуст; повтор запрещён")
    records=[]
    for _,row in data.iterrows():
        out=predict(str(row[ID]),row[FEATURES].to_dict())
        out["actual"]=int(row[TARGET])
        if out["status"]==200:
            request("POST","/feedback",json={"request_id":out["request_id"],"actual":out["actual"]})
        records.append(out)
    df=pd.DataFrame(records)
    assert df.request_id.is_unique
    df.to_csv(report/"ab_requests.csv",index=False)
    metrics=request("GET","/metrics?experiment=main")["groups"]
    a=df[(df.group=="A")&(df.status==200)].copy()
    b=df[(df.group=="B")&(df.status==200)].copy()
    stats=compare_groups(a,b)
    n_a=int((df.group=="A").sum())
    n_b=len(df)-n_a
    stats["sample_ratio_binomial_p"]=float(binomtest(n_a,n_a+n_b,p=.5).pvalue)
    stats["requested_n"]=len(data)
    decision,criteria=decide(metrics["A"],metrics["B"],stats)
    if stats["sample_ratio_binomial_p"] < .05:
        decision="KEEP"; criteria["sample_ratio_ok"]=False
    else: criteria["sample_ratio_ok"]=True
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(TRACKING_URI)
    client=MlflowClient()
    if decision=="PROMOTE":
        client.transition_model_version_stage(MODEL_NAME,health["versions"]["B"],"Production",archive_existing_versions=True)
    # После A/B запросы поступают только в выбранную версию; main неизменен.
    post_cfg=traffic(0.0 if decision=="PROMOTE" else 1.0,"post_decision")
    registry={str(v.version):v.current_stage for v in client.search_model_versions(f"name='{MODEL_NAME}'")}
    result={"traffic_demo":demos,"main_config":main_cfg,"metrics":metrics,"statistics":stats,
            "decision":decision,"post_decision_traffic":post_cfg,"criteria":criteria,"registry_stages_after":registry,"versions":health["versions"]}
    (report/"ab_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)
    # Отдельный MLflow run отчёта, а не переиспользование run модели.
    mlflow.set_experiment("Titanic-AB")
    with mlflow.start_run(run_name="independent-http-ab"):
        mlflow.log_params({"decision":decision,"group_A_fraction":.5,"N":len(data)})
        for g in ("A","B"):
            mlflow.log_metrics({g+"_"+k:v for k,v in metrics[g].items() if isinstance(v,(int,float))})
        mlflow.log_artifact(str(report/"ab_results.json"))
    from scripts.plots import generate
    generate(result)

if __name__=="__main__":
    main()
