"""FastAPI application for the Interactive 3D Human Anatomy Explorer."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from data.anatomy_db import STRUCTURES, SYSTEMS, get_full_catalog
from data.quiz_bank import QUIZ_BANK, query_quiz
from generate_models import generate_all_models

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = ASSETS_DIR / "models"

mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/gltf+json", ".gltf")
mimetypes.add_type("application/javascript", ".js")

app = FastAPI(
    title="Interactive 3D Human Anatomy Explorer",
    version="2.0.0",
    description="WebGL 3D Human Anatomy Laboratory API, Encyclopedia & 500-Question Lab Quiz",
)


@app.on_event("startup")
def ensure_models_exist() -> None:
    expected = [
        "body_shell",
        "skeletal",
        "muscular",
        "nervous",
        "cardiovascular",
        "respiratory",
        "digestive",
        "urinary",
        "reproductive",
        "endocrine",
        "lymphatic_sensory",
    ]
    missing = [name for name in expected if not (MODELS_DIR / f"{name}.glb").exists()]
    if missing:
        generate_all_models(MODELS_DIR)


@app.get("/")
def read_root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict:
    glb_files = sorted(p.name for p in MODELS_DIR.glob("*.glb")) if MODELS_DIR.exists() else []
    return {
        "status": "ok",
        "modelsCount": len(glb_files),
        "systemsCount": len(SYSTEMS),
        "structuresCount": len(STRUCTURES),
        "quizBankSize": len(QUIZ_BANK),
    }


@app.get("/api/anatomy")
def get_anatomy() -> dict:
    return get_full_catalog()


@app.get("/api/search")
def search_anatomy(q: str = Query("", min_length=0)) -> dict:
    term = q.strip().lower()
    if not term:
        return {"results": list(STRUCTURES.values())}
    matches = []
    for item in STRUCTURES.values():
        haystack = " ".join(
            [
                item["name"],
                item["latinName"],
                item["region"],
                item["systemId"],
                item["description"],
                item["function"],
                " ".join(item.get("detailedFunctions", [])),
                item.get("microAnatomy", ""),
            ]
        ).lower()
        if term in haystack:
            matches.append(item)
    return {"results": matches}


@app.get("/api/quiz")
def get_quiz(
    count: int = Query(10, ge=1, le=500),
    system: str = Query("all"),
    difficulty: str = Query("all"),
    mode: str = Query("random"),
    offset: int = Query(0, ge=0, le=500),
) -> dict:
    return query_quiz(count=count, system_id=system, difficulty=difficulty, offset=offset, mode=mode)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
