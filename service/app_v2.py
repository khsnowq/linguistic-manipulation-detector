
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from service.inference_v2 import (
    analyze_dialogue,
    DEPLOYMENT,
    DEVICE
)


BASE = Path(__file__).resolve().parent
STATIC = BASE / "static"

logging.basicConfig(
    filename="service_v2.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    encoding="utf-8"
)

app = FastAPI(
    title="Linguistic Manipulation Detector",
    description=(
        "Binary classification, manipulation "
        "techniques and contextual evidence detection."
    ),
    version="2.0"
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC),
    name="static"
)


class AnalysisRequest(BaseModel):

    dialogue: str = Field(
        min_length=3,
        max_length=30000
    )


@app.get("/health")
def health():

    required = [
        DEPLOYMENT / "shared_frozen_encoder"
                   / "model.safetensors",

        DEPLOYMENT / "binary"
                   / "fusion_model.joblib",

        DEPLOYMENT / "techniques"
                   / "head.pt",

        DEPLOYMENT / "evidence"
                   / "model.safetensors"
    ]

    required += [
        DEPLOYMENT / "binary"
        / f"head_fold_{i}.pt"
        for i in range(5)
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]

    return {
        "status": (
            "files_available"
            if not missing
            else "missing_files"
        ),
        "version": "2.0",
        "device": str(DEVICE),
        "components": {
            "binary": "E9",
            "techniques": "E10d",
            "evidence": "E8b"
        },
        "missing_files": missing
    }


@app.post("/analyze")
def analyze(request: AnalysisRequest):

    try:

        result = analyze_dialogue(
            request.dialogue
        )

        logging.info(
            "Analysis completed: turns=%d, time=%.0f ms",
            result["summary"]["n_turns"],
            result["inference_ms"]
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        logging.exception("Inference failed")

        raise HTTPException(
            status_code=500,
            detail=(
                "Model inference failed. "
                "See service_v2.log."
            )
        ) from error


@app.get("/")
def index():

    return FileResponse(
        STATIC / "index.html"
    )
