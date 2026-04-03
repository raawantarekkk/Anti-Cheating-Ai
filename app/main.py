"""
Anti-Cheating AI Microservice — FastAPI entry point.
Run with: uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import io
import os
import time
import logging
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.ai.anti_cheating_ai import AntiCheatingAI
from app.models import (
    AnalyzeResponse,
    AnalysisDetails,
    HeadPose,
    HealthResponse,
    RootResponse,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global AI instance (loaded once at startup)
# ---------------------------------------------------------------------------
ai_instance: AntiCheatingAI | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, release resources on shutdown."""
    global ai_instance
    logger.info("=== Application Startup Initiated ===")
    logger.info("Loading AI models (this may take a few seconds)...")
    try:
        t0 = time.perf_counter()
        ai_instance = AntiCheatingAI()
        elapsed = time.perf_counter() - t0
        logger.info(f"=== AI models loaded successfully in {elapsed:.2f} seconds ===")
    except Exception as exc:
        logger.error(f"Failed to load AI models: {exc}")
        raise RuntimeError(f"Model initialization failed: {exc}") from exc
    yield
    # --- Shutdown ---
    if ai_instance:
        logger.info("=== Application Shutdown Initiated ===")
        ai_instance.close()
        logger.info("AI models released.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Anti-Cheating AI Microservice",
    description=(
        "AI service that detects cheating behavior in exam video frames. "
        "Detects multiple faces, suspicious head pose, abnormal eye gaze, "
        "and phone presence."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_model=RootResponse, tags=["meta"])
def root():
    """Service info and status."""
    return RootResponse(
        service="Anti-Cheating AI Microservice",
        version="1.0.0",
        status="running",
        endpoints={
            "health":  "GET  /health",
            "analyze": "POST /analyze",
            "docs":    "GET  /docs",
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    """Health check — used by Railway / Render / load balancers."""
    if ai_instance is None:
        raise HTTPException(status_code=503, detail="AI models not loaded yet")
    return HealthResponse(status="ok")


@app.post("/analyze", response_model=AnalyzeResponse, tags=["inference"])
async def analyze(file: UploadFile = File(...)):
    """
    Analyze an image frame for cheating behavior.

    - **file**: image file (JPEG, PNG, WebP, BMP, etc.)

    Returns a JSON object with:
    - `cheating` (bool): whether cheating was detected
    - `reason` (str | null): cause if cheating detected
    - `details`: face count, head pose, gaze direction, phone detection
    - `processing_time_ms`: inference time in milliseconds
    """
    if ai_instance is None:
        raise HTTPException(status_code=503, detail="AI models not loaded")

    # --- Validate content type ---
    allowed = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif"}
    if file.content_type and file.content_type not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {file.content_type}. "
                   f"Accepted: {', '.join(sorted(allowed))}",
        )

    # --- Read & decode image ---
    try:
        raw_bytes = await file.read()
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        np_arr = np.frombuffer(raw_bytes, np.uint8)
        frame  = await run_in_threadpool(cv2.imdecode, np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(
                status_code=400,
                detail="Could not decode image. Ensure the file is a valid image.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Image decode error: {exc}")
        raise HTTPException(status_code=400, detail=f"Image read failed: {exc}")

    # --- Run AI ---
    try:
        t_start = time.perf_counter()
        result  = await run_in_threadpool(ai_instance.analyze, frame)
        t_ms    = round((time.perf_counter() - t_start) * 1000, 2)
    except Exception as exc:
        logger.error(f"AI inference error: {exc}")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    # --- Build response ---
    details = result.get("details", {})
    hp_raw  = details.get("head_pose")
    head_pose_obj = HeadPose(**hp_raw) if hp_raw else None

    return AnalyzeResponse(
        cheating=result["cheating"],
        reason=result.get("reason"),
        details=AnalysisDetails(
            face_count=details.get("face_count", 0),
            head_pose=head_pose_obj,
            gaze_direction=details.get("gaze_direction"),
            phone_detected=details.get("phone_detected", False),
        ),
        processing_time_ms=t_ms,
    )


# ---------------------------------------------------------------------------
# Allow direct execution for quick local testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
