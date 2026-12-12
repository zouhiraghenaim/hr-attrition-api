import json
import os
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
METADATA_PATH = ARTIFACTS / "metadata.json"

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise RuntimeError("Missing artifacts/model.joblib or artifacts/metadata.json")

METADATA = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
FEATURES = METADATA["feature_columns"]
THRESHOLD = float(METADATA.get("decision_threshold", 0.5))
METRICS = METADATA.get("test_metrics", {})
BEST_PARAMS = METADATA.get("best_params", {})

# The model was serialized with scikit-learn 1.6.1. Keep the runtime pinned
# to that version; loading across scikit-learn versions is not guaranteed.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    MODEL = joblib.load(MODEL_PATH)

app = FastAPI(
    title="HR Attrition Prediction API",
    version="1.0.0",
    description="Inference API for the trained IBM HR Analytics Decision Tree pipeline."
)
# Restrict this list to the Netlify production URL before a public production launch.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://hr-attrition-eloued.netlify.app",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

class PredictionRequest(BaseModel):
    employee: dict[str, Any]


def _tree_estimator_and_transformer(model):
    """Return the fitted final tree and transform input with preceding steps."""
    if hasattr(model, "steps") and len(model.steps) >= 2:
        transformer = model[:-1]
        estimator = model.steps[-1][1]
        return estimator, transformer
    if hasattr(model, "tree_"):
        return model, None
    raise TypeError("The saved estimator is not a supported Decision Tree or Pipeline.")


def _decision_path(model, row: pd.DataFrame) -> list[dict[str, Any]]:
    estimator, transformer = _tree_estimator_and_transformer(model)
    if transformer is not None:
        transformed = transformer.transform(row)
        try:
            names = list(transformer.get_feature_names_out())
        except Exception:
            names = [f"transformed_feature_{i}" for i in range(transformed.shape[1])]
    else:
        transformed = row
        names = list(row.columns)

    node_indicator = estimator.decision_path(transformed)
    leaf_id = int(estimator.apply(transformed)[0])
    node_ids = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]
    result = []
    tree = estimator.tree_
    for node_id in node_ids:
        if node_id == leaf_id:
            continue
        feature_idx = int(tree.feature[node_id])
        if feature_idx < 0:
            continue
        feature_name = names[feature_idx] if feature_idx < len(names) else f"feature_{feature_idx}"
        threshold = float(tree.threshold[node_id])
        value = float(transformed[0, feature_idx])
        go_left = value <= threshold
        result.append({
            "step": len(result) + 1,
            "feature": feature_name,
            "observed_value": value,
            "operator": "<=" if go_left else ">",
            "split_threshold": threshold,
            "branch": "left" if go_left else "right",
        })
    return result


@app.get("/")
def root():
    return {"service": "HR Attrition Prediction API", "status": "ok", "docs": "/docs"}

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_type": type(MODEL).__name__,
        "feature_count": len(FEATURES),
        "threshold": THRESHOLD,
        "sklearn_version_expected": METADATA.get("sklearn_version"),
    }

@app.get("/api/metadata")
def metadata():
    return {
        "target_name": METADATA.get("target_name", "Attrition"),
        "positive_label": METADATA.get("positive_label", "Yes"),
        "negative_label": METADATA.get("negative_label", "No"),
        "decision_threshold": THRESHOLD,
        "feature_columns": FEATURES,
        "best_params": BEST_PARAMS,
        "test_metrics": METRICS,
        "dataset_filename": METADATA.get("dataset_filename"),
        "sklearn_version": METADATA.get("sklearn_version"),
    }

@app.post("/api/predict")
def predict(request: PredictionRequest):
    incoming = request.employee
    missing = [name for name in FEATURES if name not in incoming or incoming[name] is None]
    if missing:
        raise HTTPException(status_code=422, detail={"message": "Missing required employee features", "missing": missing})

    # Preserve the exact feature order and names used during model training.
    row = pd.DataFrame([{name: incoming[name] for name in FEATURES}], columns=FEATURES)
    try:
        probabilities = MODEL.predict_proba(row)[0]
        classes = list(MODEL.classes_)
        positive_label = METADATA.get("positive_label", "Yes")
        positive_idx = classes.index(positive_label) if positive_label in classes else len(classes) - 1
        probability_yes = float(probabilities[positive_idx])
        predicted = positive_label if probability_yes >= THRESHOLD else METADATA.get("negative_label", "No")
        path = _decision_path(MODEL, row)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {type(exc).__name__}: {exc}")

    return {
        "prediction": predicted,
        "probability_attrition_yes": probability_yes,
        "decision_threshold": THRESHOLD,
        "decision_path": path,
        "test_metrics": METRICS,
        "best_params": BEST_PARAMS,
        "model_source": "trained model.joblib",
        "warning": "Educational benchmark only. Do not use this score to make employment decisions about individuals.",
    }
