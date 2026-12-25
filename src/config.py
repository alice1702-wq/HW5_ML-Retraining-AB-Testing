"""Общие настройки воспроизводимого эксперимента."""
import os
from pathlib import Path

SEED = 42
DRIFT_THRESHOLD = 0.2
MODEL_NAME = "titanic-survival"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
DATA_DIR = Path(os.getenv("HW5_DATA_DIR", "data")).resolve()
REPORT_DIR = Path(os.getenv("HW5_REPORT_DIR", "reports")).resolve()
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
CAT = ["pclass", "sex", "embarked"]
NUM = [c for c in FEATURES if c not in CAT]
TARGET = "survived"
ID = "passengerid"
