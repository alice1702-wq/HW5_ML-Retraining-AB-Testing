"""Команды отдельных шагов, вызываемые Airflow."""
import argparse
import json
from .config import *
from .data import prepare, read_frame, validate_schema
from .drift import calculate_psi,retrain_required


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["prepare","baseline","schema","monitor","automl","evaluate","register"])
    parser.add_argument("--scenario",choices=["control","drift"],default="control")
    args=parser.parse_args()
    if args.step=="prepare": prepare()
    elif args.step=="baseline":
        from .models import baseline
        baseline()
    elif args.step=="schema":
        validate_schema(read_frame(DATA_DIR/f"{args.scenario}.csv"))
        print("Схема проверена:",args.scenario)
    elif args.step=="monitor":
        psi=calculate_psi(read_frame(DATA_DIR/"train.csv"),read_frame(DATA_DIR/f"{args.scenario}.csv"))
        data={"scenario":args.scenario,"psi":psi,"max_psi":max(psi.values()),
              "threshold":DRIFT_THRESHOLD,"retrain":retrain_required(max(psi.values()))}
        (REPORT_DIR/f"psi_{args.scenario}.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
        print(json.dumps(data,indent=2))
    else:
        from . import automl
        getattr(automl,args.step)()
if __name__=="__main__":
    main()
