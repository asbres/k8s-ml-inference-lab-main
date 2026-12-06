import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).resolve().parent

data = pd.read_csv(BASE_DIR / "titanic.csv")
data.columns = data.columns.str.lower()

features = ["pclass", "sex", "age", "sibsp", "parch"]

data = data.dropna(subset=["fare"]).copy()

median_age = float(data["age"].median())
data["age"] = data["age"].fillna(median_age)

X = pd.get_dummies(
    data[features],
    columns=["sex"]
).astype(float)

y = data["fare"]

model = LinearRegression()
model.fit(X, y)

artifact = {
    "model": model,
    "median_age": median_age,
    "columns": list(X.columns)
}

with open(BASE_DIR / "model.pkl", "wb") as f:
    pickle.dump(artifact, f)

print("Model trained successfully")
print("Samples:", len(data))
print("Saved: model.pkl")