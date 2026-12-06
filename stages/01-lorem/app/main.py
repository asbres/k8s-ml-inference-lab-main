
from fastapi import FastAPI
import lorem

MODEL_VERSION = "v1.0"

app = FastAPI(
    title="ML Inference API",
    version=MODEL_VERSION
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/infer")
def infer():
    return {
        "model_version": MODEL_VERSION,
        "result": lorem.sentence()
    }
