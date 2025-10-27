from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import os
from typing import Any

app = FastAPI(title="Crime Prediction API")

# CORS middleware - allows frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model path (relative to api/ directory)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "crime_model.pkl")

# Load model at startup
model: Any = None

@app.on_event("startup")
def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found at {MODEL_PATH}")
        model = None
        return

    try:
        model = joblib.load(MODEL_PATH)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        model = None

@app.get("/")
def read_root():
    return {
        "message": "Crime Prediction API",
        "status": "active",
        "model_loaded": model is not None
    }

@app.post("/predict")
async def predict(request: Request):
    # If python-multipart is not installed, raise a clear runtime error (server can still start).
    try:
        import multipart  # noqa: F401
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Form data requires 'python-multipart'. Install with: pip install python-multipart"
        )

    form = await request.form()
    file = form.get("file")
    if file is None:
        raise HTTPException(status_code=400, detail="No file uploaded. Use form key 'file'.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    df = None
    last_exception = None
    for enc in ("utf-8", "latin-1"):
        try:
            import io, pandas as pd
            df = pd.read_csv(io.StringIO(content.decode(enc)))
            break
        except Exception as e:
            last_exception = e

    if df is None:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV file: {last_exception}")

    if "incident_description" not in df.columns:
        raise HTTPException(status_code=400, detail="Missing required column: 'incident_description'")

    texts = df["incident_description"].astype(str).tolist()

    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Check server logs.")

    try:
        preds = model.predict(texts)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    df["predicted_event"] = preds
    records = df[["incident_description", "predicted_event"]].to_dict(orient="records")

    return {"predictions": records, "count": len(records)}