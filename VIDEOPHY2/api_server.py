#!/usr/bin/env python
"""
VideoPhy-2 AutoEval — FastAPI REST Service
============================================
Startup:
  cd /opt/videophy/VIDEOPHY2
  uvicorn api_server:app --host 0.0.0.0 --port 8080

Endpoints:
  POST /api/v1/evaluate/sa      — Semantic Adherence only
  POST /api/v1/evaluate/pc      — Physical Commonsense only
  POST /api/v1/evaluate/rule    — Physical Rule only
  POST /api/v1/evaluate/all     — SA + PC + joint (recommended)
  GET  /api/v1/health           — Health check
"""

import os
import sys
import tempfile
import time
import uuid
import logging
from contextlib import asynccontextmanager
from typing import List, Optional

import pandas as pd
import torch
import aiohttp
import aiofiles
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Import eval_runner functions
from eval_runner import load_model, run_inference, compute_joint_summary, parse_score

# ── Logging ───────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("videophy")

# ── Config (override via env vars) ─────────────────────────────────
CHECKPOINT_PATH = os.environ.get("VIDEOPHY_CHECKPOINT", os.path.join(os.path.dirname(__file__), "..", "videophy_2_auto"))
LORA_CKPT = os.environ.get("VIDEOPHY_LORA", None)
NUM_FRAMES = int(os.environ.get("VIDEOPHY_NUM_FRAMES", "32"))
VIDEO_DOWNLOAD_DIR = os.environ.get("VIDEOPHY_DOWNLOAD_DIR", tempfile.gettempdir())

# ── Pydantic models ────────────────────────────────────────────────

class VideoItem(BaseModel):
    video_path: Optional[str] = Field(None, description="Local video file path")
    video_url: Optional[str] = Field(None, description="Remote video URL (will be downloaded)")
    caption: Optional[str] = Field(None, description="Text description (required for SA/all)")
    rule: Optional[str] = Field(None, description="Physical rule text (required for rule)")

class EvaluateRequest(BaseModel):
    videos: List[VideoItem] = Field(..., min_length=1, max_length=100,
                                     description="List of videos to evaluate (max 100 per request)")

class VideoResult(BaseModel):
    video_path: Optional[str] = None
    video_url: Optional[str] = None
    caption: Optional[str] = None
    rule: Optional[str] = None
    sa_score: Optional[int] = None
    pc_score: Optional[int] = None
    rule_score: Optional[int] = None
    joint_pass: Optional[bool] = None

class Summary(BaseModel):
    total: int
    joint_pass_rate: Optional[float] = None

class EvaluateResponse(BaseModel):
    results: List[VideoResult]
    summary: Summary
    elapsed_seconds: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    checkpoint: str
    gpu_available: bool
    gpu_name: Optional[str] = None

# ── Global model handle ────────────────────────────────────────────
_model = None
_processor = None
_tokenizer = None


def get_model():
    """Lazy-load model on first request (or preload at startup)."""
    global _model, _processor, _tokenizer
    if _model is None:
        if not os.path.isdir(CHECKPOINT_PATH):
            raise RuntimeError(
                f"Checkpoint not found: {CHECKPOINT_PATH}\n"
                f"Set VIDEOPHY_CHECKPOINT env var or download model:\n"
                f"  git clone https://huggingface.co/videophysics/videophy_2_auto"
            )
        logger.info(f"Loading model from {CHECKPOINT_PATH} ...")
        t0 = time.time()
        _model, _processor, _tokenizer = load_model(CHECKPOINT_PATH, LORA_CKPT)
        logger.info(f"Model loaded in {time.time() - t0:.1f}s")
    return _model, _processor, _tokenizer


async def download_video(url: str) -> str:
    """Download video from URL to temp dir, return local path."""
    os.makedirs(VIDEO_DOWNLOAD_DIR, exist_ok=True)
    ext = os.path.splitext(url.split("?")[0])[1] or ".mp4"
    local_path = os.path.join(VIDEO_DOWNLOAD_DIR, f"{uuid.uuid4().hex}{ext}")

    async with aiohttp.ClientSession() as session:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=120)) as resp:
            if resp.status != 200:
                raise HTTPException(status_code=400, detail=f"Failed to download video: HTTP {resp.status}")
            async with aiofiles.open(local_path, "wb") as f:
                async for chunk in resp.content.iter_chunked(1024 * 1024):
                    await f.write(chunk)
    return local_path


def resolve_video_path(item: VideoItem) -> str:
    """Resolve video path — local file or download from URL."""
    if item.video_path:
        if not os.path.isfile(item.video_path):
            raise HTTPException(status_code=400, detail=f"Video not found: {item.video_path}")
        return item.video_path
    if item.video_url:
        import asyncio
        return asyncio.run(download_video(item.video_url))
    raise HTTPException(status_code=400, detail="Either video_path or video_url is required")


def build_video_df(videos: List[VideoItem]) -> pd.DataFrame:
    """Convert request items to DataFrame for batch inference,
    resolving video URLs to local paths."""
    records = []
    for item in videos:
        path = resolve_video_path(item)
        records.append({
            "videopath": path,
            "caption": item.caption or "",
            "rule": item.rule or "",
        })
    return pd.DataFrame(records)


# ── FastAPI app ────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload model at startup."""
    logger.info("Preloading model ...")
    try:
        get_model()
        logger.info("Model ready.")
    except Exception as e:
        logger.error(f"Model preload failed: {e}")
    yield

app = FastAPI(
    title="VideoPhy-2 AutoEval",
    description="Automatic video quality evaluation — Semantic Adherence & Physical Commonsense",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health", response_model=HealthResponse)
def health_check():
    """Service health + GPU status."""
    gpu_ok = torch.cuda.is_available()
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        checkpoint=CHECKPOINT_PATH,
        gpu_available=gpu_ok,
        gpu_name=torch.cuda.get_device_name(0) if gpu_ok else None,
    )


@app.post("/api/v1/evaluate/sa", response_model=EvaluateResponse)
def evaluate_sa(req: EvaluateRequest):
    """Evaluate Semantic Adherence only (1-5 scale)."""
    return _run_task(req, task="sa")


@app.post("/api/v1/evaluate/pc", response_model=EvaluateResponse)
def evaluate_pc(req: EvaluateRequest):
    """Evaluate Physical Commonsense only (1-5 scale)."""
    return _run_task(req, task="pc")


@app.post("/api/v1/evaluate/rule", response_model=EvaluateResponse)
def evaluate_rule(req: EvaluateRequest):
    """Evaluate Physical Rule only (0/1/2)."""
    return _run_task(req, task="rule")


@app.post("/api/v1/evaluate/all", response_model=EvaluateResponse)
def evaluate_all(req: EvaluateRequest):
    """Evaluate SA + PC + joint. The recommended endpoint."""
    t0 = time.time()

    # Validate
    for i, v in enumerate(req.videos):
        if not v.caption:
            raise HTTPException(status_code=400, detail=f"Video[{i}] missing 'caption'")

    model, processor, tokenizer = get_model()
    df = build_video_df(req.videos)

    # SA
    logger.info(f"Running SA on {len(df)} videos ...")
    df_sa = run_inference(model, processor, tokenizer, df.copy(), task="sa", num_frames=NUM_FRAMES)

    # PC
    logger.info(f"Running PC on {len(df)} videos ...")
    df_pc = run_inference(model, processor, tokenizer, df.copy(), task="pc", num_frames=NUM_FRAMES)

    # Joint
    merged = compute_joint_summary(df_sa, df_pc)
    joint_rate = merged["joint_pass"].mean() * 100 if len(merged) > 0 else 0

    # Build response
    results = []
    for i, row in merged.iterrows():
        results.append(VideoResult(
            video_path=req.videos[i].video_path,
            video_url=req.videos[i].video_url,
            caption=req.videos[i].caption,
            sa_score=int(row["sa_score"]),
            pc_score=int(row["pc_score"]),
            joint_pass=bool(row["joint_pass"]),
        ))

    elapsed = time.time() - t0
    logger.info(f"All done in {elapsed:.1f}s, joint_pass_rate={joint_rate:.1f}%")

    return EvaluateResponse(
        results=results,
        summary=Summary(total=len(results), joint_pass_rate=round(joint_rate, 1)),
        elapsed_seconds=round(elapsed, 1),
    )


def _run_task(req: EvaluateRequest, task: str) -> EvaluateResponse:
    """Shared handler for single-task endpoints."""
    t0 = time.time()

    if task == "sa":
        for i, v in enumerate(req.videos):
            if not v.caption:
                raise HTTPException(status_code=400, detail=f"Video[{i}] missing 'caption'")
    if task == "rule":
        for i, v in enumerate(req.videos):
            if not v.rule:
                raise HTTPException(status_code=400, detail=f"Video[{i}] missing 'rule'")

    model, processor, tokenizer = get_model()
    df = build_video_df(req.videos)

    logger.info(f"Running {task.upper()} on {len(df)} videos ...")
    df_out = run_inference(model, processor, tokenizer, df, task=task, num_frames=NUM_FRAMES)

    results = []
    for i, row in df_out.iterrows():
        r = VideoResult(
            video_path=req.videos[i].video_path,
            video_url=req.videos[i].video_url,
            caption=req.videos[i].caption,
            rule=req.videos[i].rule,
        )
        if task == "sa":
            r.sa_score = int(row["score"])
        elif task == "pc":
            r.pc_score = int(row["score"])
        else:
            r.rule_score = int(row["score"])
        results.append(r)

    elapsed = time.time() - t0
    logger.info(f"{task.upper()} done in {elapsed:.1f}s")

    return EvaluateResponse(
        results=results,
        summary=Summary(total=len(results)),
        elapsed_seconds=round(elapsed, 1),
    )


# ── CLI entry ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run("api_server:app", host="0.0.0.0", port=port, workers=1)
