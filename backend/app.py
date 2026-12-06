from functools import lru_cache
import os
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
import torch

from .flame import FitQualityError, FlameModel, QualityLimits, fit


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("FLAME_MODEL_PATH", Path(__file__).with_name("models") / "flame-2023-open.npz"))
DEFAULT_LIMITS = QualityLimits()
QUALITY_LIMITS = QualityLimits(
    overall=float(os.environ.get("FLAME_MAX_RMS", DEFAULT_LIMITS.overall)),
    nose=float(os.environ.get("FLAME_MAX_NOSE_RMS", DEFAULT_LIMITS.nose)),
    view=float(os.environ.get("FLAME_MAX_VIEW_RMS", DEFAULT_LIMITS.view)),
    view_nose=float(os.environ.get("FLAME_MAX_VIEW_NOSE_RMS", DEFAULT_LIMITS.view_nose)),
)
torch.set_num_threads(max(1, int(os.environ.get("FLAME_CPU_THREADS", "2"))))
slots = BoundedSemaphore(2)
app = FastAPI(title="3Stack FLAME")

Coordinate = Annotated[float, Field(ge=-1.0, le=2.0, allow_inf_nan=False)]
Rotation = Annotated[float, Field(ge=-1.01, le=1.01, allow_inf_nan=False)]


class View(BaseModel):
    width: Annotated[int, Field(ge=120, le=4096)]
    height: Annotated[int, Field(ge=120, le=4096)]
    landmarks: Annotated[list[tuple[Coordinate, Coordinate]], Field(min_length=468, max_length=468)]
    rotation: tuple[Rotation, Rotation, Rotation, Rotation]

    @field_validator("rotation")
    @classmethod
    def unit_rotation(cls, value):
        if not 0.96 <= sum(part * part for part in value) <= 1.04:
            raise ValueError("Rotation must be a unit quaternion.")
        return value


class FitRequest(BaseModel):
    views: Annotated[list[View], Field(min_length=3, max_length=5)]


@lru_cache(maxsize=1)
def get_model():
    try:
        return FlameModel.load(MODEL_PATH)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        raise HTTPException(503, "FLAME 2023 Open model paketi hazırlanmalı.") from error


@app.get("/api/reconstruction/flame/health")
def health():
    get_model()
    return {"status": "ready", "optimizer": "pytorch"}


@app.post("/api/reconstruction/flame/fit")
def fit_flame(data: FitRequest, x_flame_nose_review: Annotated[str | None, Header()] = None):
    model = get_model()
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "Model servisi meşgul. Biraz sonra tekrar deneyin.")
    try:
        return fit(model, data.views, limits=QUALITY_LIMITS, allow_nose_review=x_flame_nose_review == "1")
    except FitQualityError as error:
        raise HTTPException(422, {"code": error.code, "message": str(error), "quality": error.quality}) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    finally:
        slots.release()


dist = ROOT / "frontend" / "dist"
if (dist / "index.html").is_file():
    @app.get("/reconstruction")
    @app.get("/simulation")
    @app.get("/comparison")
    def frontend_route():
        return FileResponse(dist / "index.html")

    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
