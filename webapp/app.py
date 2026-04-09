"""
FastAPI web app: Hybrid QML, Classical CNN prediction, and training statistics.
Run from project root: uvicorn webapp.app:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates
from PIL import Image
from torchvision import transforms

# Project root (parent of webapp/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Checkpoints (paths relative to project root; same as your requested files)
HYBRID_CKPT = PROJECT_ROOT / "outputs" / "20260409_083513" / "hybrid_quantum_classifier_epoch1_acc0.9643.pth"
CLASSICAL_CKPT = PROJECT_ROOT / "outputs" / "20260401_002049" / "classical_cnn_baseline_epoch1_acc0.9446.pth"

HYBRID_HISTORY = PROJECT_ROOT / "outputs" / "20260409_083513" / "hybrid_quantum_classifier_history.json"
CLASSICAL_HISTORY = PROJECT_ROOT / "outputs" / "20260401_002049" / "classical_cnn_baseline_history.json"

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

from model import ClassicalCNN, HybridQuantumClassifier  # noqa: E402

app = FastAPI(title="Brain Tumor QML Lab", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

_transform = transforms.Compose(
    [
        transforms.Resize((64, 64)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
)

_hybrid_model: HybridQuantumClassifier | None = None
_classical_model: ClassicalCNN | None = None
_device_hybrid = torch.device("cpu")
_device_classical = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_eval_cache: dict[str, dict[str, Any] | None] = {"hybrid": None, "classical": None}


def _parse_acc_from_checkpoint_name(name: str) -> float | None:
    m = re.search(r"_acc(?P<acc>[0-9]+(?:\.[0-9]+)?)\.pth$", name)
    if not m:
        return None
    try:
        return float(m.group("acc"))
    except ValueError:
        return None


def _evaluate_checkpoint(
    kind: str,
    ckpt_path: Path,
    dataset_path: Path,
    batch_size: int = 16,
) -> dict[str, Any] | None:
    """
    Compute evaluation metrics (confusion matrix, report-like metrics) for the *loaded checkpoint*.
    Cached per process to avoid repeated expensive evaluation.
    """
    if _eval_cache.get(kind) is not None:
        return _eval_cache[kind]

    if not dataset_path.is_dir():
        _eval_cache[kind] = None
        return None

    try:
        from sklearn.metrics import (  # type: ignore
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
    except Exception:
        _eval_cache[kind] = None
        return None

    try:
        from dataset import get_data_loaders  # type: ignore
    except Exception:
        _eval_cache[kind] = None
        return None

    try:
        _, test_loader, _ = get_data_loaders(str(dataset_path), batch_size=batch_size, image_size=64)

        if kind == "hybrid":
            model = _load_hybrid()
            device = _device_hybrid
        else:
            model = _load_classical()
            device = _device_classical

        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        y_prob: list[float] = []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                logits = model(images)
                probs = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy().tolist()
                preds = torch.argmax(logits, dim=1).detach().cpu().numpy().tolist()

                y_true.extend([int(x) for x in labels])
                y_pred.extend([int(x) for x in preds])
                y_prob.extend([float(x) for x in probs])

        cm = confusion_matrix(y_true, y_pred).tolist()
        report_dict = classification_report(
            y_true,
            y_pred,
            target_names=["No Tumor", "Pituitary Tumor"],
            output_dict=True,
            zero_division=0,
        )

        out = {
            "dataset_path": str(dataset_path),
            "checkpoint": str(ckpt_path),
            "metrics": {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else None,
                "confusion_matrix": cm,
            },
            "classification_report": report_dict,
        }

        _eval_cache[kind] = out
        return out
    except Exception:
        _eval_cache[kind] = None
        return None


def _load_hybrid() -> HybridQuantumClassifier:
    global _hybrid_model
    if _hybrid_model is None:
        if not HYBRID_CKPT.is_file():
            raise FileNotFoundError(f"Hybrid checkpoint not found: {HYBRID_CKPT}")
        m = HybridQuantumClassifier(n_features=8, n_quantum_layers=2)
        m.load_state_dict(torch.load(HYBRID_CKPT, map_location=_device_hybrid))
        m.to(_device_hybrid)
        m.eval()
        _hybrid_model = m
    return _hybrid_model


def _load_classical() -> ClassicalCNN:
    global _classical_model
    if _classical_model is None:
        if not CLASSICAL_CKPT.is_file():
            raise FileNotFoundError(f"Classical checkpoint not found: {CLASSICAL_CKPT}")
        m = ClassicalCNN()
        m.load_state_dict(torch.load(CLASSICAL_CKPT, map_location=_device_classical))
        m.to(_device_classical)
        m.eval()
        _classical_model = m
    return _classical_model


def _image_to_tensor(image_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    t = _transform(img).unsqueeze(0)
    return t


def _predict_logits(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = x.to(device)
    with torch.no_grad():
        return model(x)


@app.on_event("startup")
def startup_load_models() -> None:
    try:
        _load_hybrid()
        _load_classical()
    except FileNotFoundError as e:
        # Allow server to start; pages will show error on predict
        print(f"[webapp] Model load warning: {e}")


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> Any:
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "title": "Brain Tumor Detection — QML Lab",
            "active": "home",
        },
    )


@app.get("/hybrid", response_class=HTMLResponse)
def page_hybrid(request: Request) -> Any:
    return templates.TemplateResponse(
        request,
        "hybrid.html",
        {
            "title": "Hybrid QML Prediction",
            "ckpt_name": HYBRID_CKPT.name,
            "active": "hybrid",
        },
    )


@app.get("/classical", response_class=HTMLResponse)
def page_classical(request: Request) -> Any:
    return templates.TemplateResponse(
        request,
        "classical.html",
        {
            "title": "Classical CNN Prediction",
            "ckpt_name": CLASSICAL_CKPT.name,
            "active": "classical",
        },
    )


@app.get("/stats", response_class=HTMLResponse)
def page_stats(request: Request) -> Any:
    return templates.TemplateResponse(
        request,
        "stats.html",
        {
            "title": "Accuracy & Statistics",
            "active": "stats",
        },
    )


@app.post("/api/predict/hybrid")
async def api_predict_hybrid(file: UploadFile = File(...)) -> JSONResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file (PNG, JPG, JPEG).")
    try:
        data = await file.read()
        x = _image_to_tensor(data)
        model = _load_hybrid()
        logits = _predict_logits(model, x, _device_hybrid)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        pred = int(probs.argmax())
        return JSONResponse(
            {
                "ok": True,
                "model": "hybrid_qml",
                "checkpoint": str(HYBRID_CKPT),
                "predicted_class": pred,
                "predicted_label": "No Tumor" if pred == 0 else "Pituitary Tumor",
                "confidence": float(probs[pred]),
                "no_tumor_prob": float(probs[0]),
                "tumor_prob": float(probs[1]),
            }
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e!s}") from e


@app.post("/api/predict/classical")
async def api_predict_classical(file: UploadFile = File(...)) -> JSONResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file (PNG, JPG, JPEG).")
    try:
        data = await file.read()
        x = _image_to_tensor(data)
        model = _load_classical()
        logits = _predict_logits(model, x, _device_classical)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        pred = int(probs.argmax())
        return JSONResponse(
            {
                "ok": True,
                "model": "classical_cnn",
                "checkpoint": str(CLASSICAL_CKPT),
                "predicted_class": pred,
                "predicted_label": "No Tumor" if pred == 0 else "Pituitary Tumor",
                "confidence": float(probs[pred]),
                "no_tumor_prob": float(probs[0]),
                "tumor_prob": float(probs[1]),
                "device": str(_device_classical),
            }
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e!s}") from e


def _read_history(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/stats")
def api_stats() -> JSONResponse:
    h_hybrid = _read_history(HYBRID_HISTORY)
    h_classical = _read_history(CLASSICAL_HISTORY)
    dataset_dir = PROJECT_ROOT / "brain_tumour"
    used_hybrid_acc = _parse_acc_from_checkpoint_name(HYBRID_CKPT.name)
    used_classical_acc = _parse_acc_from_checkpoint_name(CLASSICAL_CKPT.name)

    def summarize(h: dict[str, Any] | None, name: str, history_path: Path) -> dict[str, Any]:
        if not h:
            return {"name": name, "available": False, "history_path": str(history_path)}
        epochs = len(h.get("train_loss", []))
        return {
            "name": name,
            "available": True,
            "history_path": str(history_path),
            "best_accuracy": h.get("best_accuracy"),
            "best_epoch": h.get("best_epoch"),
            "epochs_recorded": epochs,
            "final_train_acc": h.get("train_acc", [])[-1] if h.get("train_acc") else None,
            "final_test_acc": h.get("test_acc", [])[-1] if h.get("test_acc") else None,
            "train_loss": h.get("train_loss", []),
            "test_loss": h.get("test_loss", []),
            "train_acc": h.get("train_acc", []),
            "test_acc": h.get("test_acc", []),
        }

    hybrid_summary = summarize(h_hybrid, "Hybrid QML", HYBRID_HISTORY)
    classical_summary = summarize(h_classical, "Classical CNN", CLASSICAL_HISTORY)

    if hybrid_summary.get("available"):
        hybrid_summary["used_accuracy"] = used_hybrid_acc
        hybrid_summary["evaluation"] = _evaluate_checkpoint("hybrid", HYBRID_CKPT, dataset_dir)
    if classical_summary.get("available"):
        classical_summary["used_accuracy"] = used_classical_acc
        classical_summary["evaluation"] = _evaluate_checkpoint("classical", CLASSICAL_CKPT, dataset_dir)

    return JSONResponse(
        {
            "checkpoints": {
                "hybrid": str(HYBRID_CKPT),
                "classical": str(CLASSICAL_CKPT),
            },
            "hybrid": hybrid_summary,
            "classical": classical_summary,
        }
    )
