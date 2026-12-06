import pickle
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Titanic Fare API")

MODEL_PATH = Path(__file__).with_name("model.pkl")

with open(MODEL_PATH, "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
median_age = artifact["median_age"]
columns = artifact["columns"]


class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: Literal["female", "male"]
    Age: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(passenger: Passenger):
    data = pd.DataFrame([{
        "pclass": passenger.Pclass,
        "sex": passenger.Sex,
        "age": median_age if passenger.Age is None else passenger.Age,
        "sibsp": passenger.SibSp,
        "parch": passenger.Parch
    }])

    X = pd.get_dummies(data, columns=["sex"])
    X = X.reindex(columns=columns, fill_value=0)
    X = X.astype(float)

    fare = float(model.predict(X)[0])

    return {
        "model_version": "v3.0",
        "variant": "titanic_fare",
        "fare_estimate": round(fare, 2)
    }
