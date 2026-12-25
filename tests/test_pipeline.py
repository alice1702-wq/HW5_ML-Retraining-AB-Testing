import numpy as np
import pandas as pd
import pytest
from src.config import FEATURES
from src.data import split_data,current_batches
from src.drift import psi_from_counts,retrain_required
from src.evaluation import quality,decide
from api.app import assignment,create_app


def test_splits_disjoint():
    frame=pd.DataFrame({"passengerid":range(100),"survived":[0,1]*50,"pclass":["3"]*100})
    parts=split_data(frame)
    assert sum(map(len,parts.values()))==100
    ids=[set(p.passengerid) for p in parts.values()]
    assert all(not a&b for i,a in enumerate(ids) for b in ids[i+1:])

def test_psi_and_strict_threshold():
    assert psi_from_counts([5,5],[5,5])==0
    assert psi_from_counts([5,5],[10,0])>0.2
    assert not retrain_required(.2)
    assert retrain_required(.20001)

def test_routing():
    assert assignment("42",.5,"main")==assignment("42",.5,"main")
    for p in (.5,.7):
        a=sum(assignment(str(i),p,"sample")=="A" for i in range(5000))/5000
        assert abs(a-p)<.025
    assert all(assignment(str(i),0,"x")=="B" for i in range(100))

def test_metrics_promotion():
    q=quality([0,1,1,0],[0,1,0,1],[.1,.8,.2,.9])
    assert q["f1"]==.5 and q["accuracy"]==.5
    a={"f1":.7,"recall":.8,"n":100};b={"f1":.73,"recall":.8,"error_rate":0,"n":100}
    assert decide(a,b,{"f1_delta_ci95":[-.05,.1]})[0]=="KEEP"
    assert decide(a,b,{"f1_delta_ci95":[.01,.1]})[0]=="PROMOTE"

class Dummy:
    def predict(self,frame):
        return pd.DataFrame({"prediction":[1]*len(frame),"probability":[.8]*len(frame)})

def test_api(tmp_path,monkeypatch):
    monkeypatch.setenv("TRAFFIC_TOKEN","test")
    app=create_app({"A":Dummy(),"B":Dummy()},{"A":"1","B":"2"},tmp_path/"test.sqlite")
    c=app.test_client()
    assert c.get("/health").json["status"]=="ok"
    assert c.put("/traffic",json={"A":.7,"experiment":"test"}).status_code==401
    assert c.put("/traffic",json={"A":.7,"experiment":"test"},headers={"X-Admin-Token":"test"}).status_code==200
    f=dict(pclass="3",sex="female",age=22,sibsp=0,parch=0,fare=12,embarked="S")
    out=c.post("/predict",json={"user_id":"1","features":f}).json
    assert out["prediction"]==1
    assert c.post("/feedback",json={"request_id":out["request_id"],"actual":1}).status_code==200
    assert c.post("/feedback",json={"request_id":out["request_id"],"actual":0}).status_code==409
    assert sum(g["with_feedback"] for g in c.get("/metrics").json["groups"].values())==1
