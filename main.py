import json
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
    raise RuntimeError(
        "Missing deployment artifacts. Run the final export cell in Colab, "
        "then place artifacts/model.joblib and artifacts/metadata.json beside main.py."
    )

METADATA = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
FEATURES = METADATA["feature_columns"]
THRESHOLD = float(METADATA["decision_threshold"])
METRICS = METADATA.get("test_metrics", {})
BEST_PARAMS = METADATA.get("best_params", {})
POSITIVE_LABEL = METADATA.get("positive_label", "Yes")
NEGATIVE_LABEL = METADATA.get("negative_label", "No")
POSITIVE_CLASS_VALUE = METADATA.get("positive_class_value", 1)

# Keep this version aligned with the scikit-learn version recorded by Colab.
# If the Colab export reports another version, update requirements.txt accordingly.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    MODEL = joblib.load(MODEL_PATH)

app = FastAPI(
    title="HR Attrition Prediction API",
    version="1.1.0",
    description="API serving the fitted IBM HR Analytics Decision Tree pipeline."
)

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


def _positive_class_index(classes) -> int:
    """Find numeric class 1 (Yes) from this notebook's target encoding."""
    classes = list(classes)
    for index, value in enumerate(classes):
        try:
            if value == POSITIVE_CLASS_VALUE:
                return index
        except Exception:
            pass
    # Compatibility with a model trained on string labels instead of 0/1.
    for index, value in enumerate(classes):
        if str(value).strip().lower() == str(POSITIVE_LABEL).strip().lower():
            return index
    raise ValueError(
        f"Positive class {POSITIVE_CLASS_VALUE!r}/{POSITIVE_LABEL!r} not found in model classes {classes!r}."
    )


def _tree_estimator_and_transformer(model):
    if hasattr(model, "steps") and len(model.steps) >= 2:
        return model.steps[-1][1], model[:-1]
    if hasattr(model, "tree_"):
        return model, None
    raise TypeError("Saved estimator is not a supported Decision Tree or Pipeline.")


def _decision_path(model, row: pd.DataFrame) -> list[dict[str, Any]]:
    estimator, transformer = _tree_estimator_and_transformer(model)
    transformed = transformer.transform(row) if transformer is not None else row
    if transformer is not None:
        try:
            names = list(transformer.get_feature_names_out())
        except Exception:
            names = [f"transformed_feature_{i}" for i in range(transformed.shape[1])]
    else:
        names = list(row.columns)

    node_indicator = estimator.decision_path(transformed)
    leaf_id = int(estimator.apply(transformed)[0])
    node_ids = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]
    tree = estimator.tree_
    result = []
    for node_id in node_ids:
        if node_id == leaf_id:
            continue
        feature_idx = int(tree.feature[node_id])
        if feature_idx < 0:
            continue
        feature_name = names[feature_idx] if feature_idx < len(names) else f"feature_{feature_idx}"
        split = float(tree.threshold[node_id])
        observed = float(transformed[0, feature_idx])
        left = observed <= split
        result.append({
            "step": len(result) + 1,
            "feature": feature_name,
            "observed_value": observed,
            "operator": "<=" if left else ">",
            "split_threshold": split,
            "branch": "left" if left else "right",
        })
    return result


def _model_summary() -> dict[str, Any]:
    estimator, _ = _tree_estimator_and_transformer(MODEL)
    return {
        "model_depth": int(estimator.get_depth()),
        "model_leaf_count": int(estimator.get_n_leaves()),
        "model_node_count": int(estimator.tree_.node_count),
        "criterion": BEST_PARAMS.get("tree__criterion"),
        "max_depth_parameter": BEST_PARAMS.get("tree__max_depth"),
    }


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
        "decision_threshold": THRESHOLD,
        "positive_class_value": POSITIVE_CLASS_VALUE,
        "sklearn_version_expected": METADATA.get("sklearn_version"),
        **_model_summary(),
    }


@app.get("/api/metadata")
def metadata():
    return {
        "target_name": METADATA.get("target_name", "Attrition"),
        "positive_label": POSITIVE_LABEL,
        "negative_label": NEGATIVE_LABEL,
        "positive_class_value": POSITIVE_CLASS_VALUE,
        "decision_threshold": THRESHOLD,
        "threshold_selection": METADATA.get("threshold_selection"),
        "feature_columns": FEATURES,
        "best_params": BEST_PARAMS,
        "best_cv_average_precision": METADATA.get("best_cv_average_precision"),
        "test_metrics": METRICS,
        "dataset_filename": METADATA.get("dataset_filename"),
        "sklearn_version": METADATA.get("sklearn_version"),
        **_model_summary(),
    }


@app.post("/api/predict")
def predict(request: PredictionRequest):
    incoming = request.employee
    missing = [name for name in FEATURES if name not in incoming or incoming[name] is None]
    if missing:
        raise HTTPException(status_code=422, detail={
            "message": "Missing required employee features",
            "missing": missing,
        })

    row = pd.DataFrame([{name: incoming[name] for name in FEATURES}], columns=FEATURES)
    try:
        probabilities = MODEL.predict_proba(row)[0]
        positive_idx = _positive_class_index(MODEL.classes_)
        probability_yes = float(probabilities[positive_idx])
        predicted = POSITIVE_LABEL if probability_yes >= THRESHOLD else NEGATIVE_LABEL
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
        "model_summary": _model_summary(),
        "model_source": "Colab-exported model.joblib",
        "warning": "Educational benchmark only. Do not use this score to make employment decisions about individuals.",
    }
