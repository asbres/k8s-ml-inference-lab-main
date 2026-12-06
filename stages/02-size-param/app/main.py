from fastapi import FastAPI, HTTPException
import lorem

app = FastAPI(title="ML Inference API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/infer")
def infer(size: str = "sentence"):
    if size == "sentence":
        result = lorem.sentence()
    elif size == "paragraph":
        result = lorem.paragraph()
    elif size == "text":
        result = lorem.text()
    else:
        raise HTTPException(
            status_code=400,
            detail="Invalid size"
        )

    return {
        "model_version": "v2.0",
        "result": result
    }
