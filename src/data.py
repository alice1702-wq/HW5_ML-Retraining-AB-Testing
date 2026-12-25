"""Titanic: фиксированный источник; независимые части набора."""
from io import BytesIO
import hashlib
import json
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from .config import *

URL = "https://raw.githubusercontent.com/gradio-app/hub-titanic/b2159830d88e2e36daa5e2792f3382293e51b3b6/train.csv"
SOURCE_SHA256 = "7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f"
COLUMNS = [ID, TARGET, *FEATURES]


def read_frame(path):
    frame = pd.read_csv(path)
    return normalize(frame)


def normalize(frame):
    result = frame.copy()
    for col in CAT:
        # pclass may arrive as a string or integer from HTTP.
        if col == "pclass":
            result[col] = pd.to_numeric(result[col], errors="coerce").astype("Int64").astype("string")
        result[col] = result[col].astype("string").fillna("Unknown").astype(str)
    for col in NUM:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype(float)
    return result


def load_source():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "source.csv"
    if not path.exists():
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    binary = path.read_bytes()
    if hashlib.sha256(binary).hexdigest() != SOURCE_SHA256:
        raise ValueError("Исходный CSV не соответствует зафиксированной версии")
    frame = pd.read_csv(BytesIO(binary))
    frame.columns = frame.columns.str.lower()
    frame = normalize(frame[COLUMNS])
    assert len(frame) == 891 and frame[ID].is_unique
    return frame


def split_data(frame):
    train, rest = train_test_split(frame, train_size=0.35, random_state=SEED, stratify=frame[TARGET])
    new, rest = train_test_split(rest, train_size=0.30/0.65, random_state=SEED, stratify=rest[TARGET])
    val, ab = train_test_split(rest, train_size=0.15/0.35, random_state=SEED, stratify=rest[TARGET])
    parts = dict(train=train, new=new, validation=val, ab=ab)
    ids = [set(x[ID]) for x in parts.values()]
    assert all(not (a & b) for i,a in enumerate(ids) for b in ids[i+1:])
    assert set.union(*ids) == set(frame[ID])
    return parts


def current_batches(pool):
    # Контроль и сдвиг — альтернативные сценарии, не два независимых теста.
    # Дрейф возникает из отбора действительных пассажиров 3-го класса.
    control = pool.sample(n=150, random_state=SEED)
    third = pool[pool.pclass.eq("3")]
    other = pool[~pool.pclass.eq("3")]
    drift = pd.concat([third.sample(n=min(120, len(third)), random_state=SEED),
                       other.sample(n=30, random_state=SEED)]).sample(frac=1, random_state=SEED)
    return dict(control=control, drift=drift)


def prepare():
    frame = load_source()
    parts = split_data(frame)
    batches = current_batches(parts["new"])
    for name, part in {**parts, **batches}.items():
        part.to_csv(DATA_DIR / f"{name}.csv", index=False)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    info = {"seed": SEED, "source_sha256": SOURCE_SHA256,
            "splits": {name: {"n": len(p), "survived_rate": float(p[TARGET].mean()),
                               "third_class_rate": float(p.pclass.eq("3").mean())}
                        for name,p in {**parts, **batches}.items()},
            "split_ids_disjoint": True}
    (REPORT_DIR / "data_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def validate_schema(frame):
    if list(frame.columns) != COLUMNS:
        raise ValueError("Некорректная схема")
    if not frame[ID].is_unique or not set(frame[TARGET]).issubset({0,1}):
        raise ValueError("Идентификаторы или метки некорректны")
    if not set(frame.pclass).issubset({"1","2","3"}):
        raise ValueError("Некорректный класс билета")
    if not set(frame.sex).issubset({"male","female"}):
        raise ValueError("Некорректный пол")
    if not set(frame.embarked).issubset({"C","Q","S","Unknown"}):
        raise ValueError("Некорректный порт")
    for col in NUM:
        if (frame[col].dropna() < 0).any():
            raise ValueError(f"{col}: отрицательные значения")
