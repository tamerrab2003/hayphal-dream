"""
FastAPI REST server for Hyphal-Dream.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uuid
import asyncio
from pathlib import Path

from .. import HyphalDream
from ..types import GenerationConfig

app = FastAPI(title="Hyphal-Dream API", version="4.0")

# Global dream instance (lazy loaded)
dream_instance: Optional[HyphalDream] = None

def get_dream() -> HyphalDream:
    global dream_instance
    if dream_instance is None:
        dream_instance = HyphalDream()
    return dream_instance


class GenerateRequest(BaseModel):
    prompt: str
    model: str = "wan_t2v_1.3b"
    num_frames: int = 81
    height: int = 480
    width: int = 480
    guidance_scale: float = 5.0
    num_inference_steps: int = 50
    seed: Optional[int] = None
    quantization: Optional[str] = None
    output_format: str = "mp4"


class GenerateResponse(BaseModel):
    job_id: str
    status: str
    output_url: Optional[str] = None
    message: str


class StatusResponse(BaseModel):
    model_loaded: bool
    model_name: str
    memory_palace_size: int
    device: str
    quantization: Optional[str]


# In-memory job store (use Redis in production)
jobs: Dict[str, Dict[str, Any]] = {}


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "queued", "prompt": request.prompt}

    # Start generation in background
    background_tasks.add_task(_generate_video, job_id, request)

    return GenerateResponse(
        job_id=job_id,
        status="queued",
        message="Generation started. Check /status/{job_id} for progress."
    )


async def _generate_video(job_id: str, request: GenerateRequest):
    jobs[job_id]["status"] = "processing"

    try:
        dream = get_dream()

        # Update model if different
        if dream.config.model_name != request.model:
            dream = HyphalDream(
                model_name=request.model,
                quantization=request.quantization,
            )

        output_path = f"/tmp/hyphal_dream_{job_id}.{request.output_format}"

        frames = dream.generate(
            prompt=request.prompt,
            num_frames=request.num_frames,
            height=request.height,
            width=request.width,
            guidance_scale=request.guidance_scale,
            num_inference_steps=request.num_inference_steps,
            seed=request.seed,
            output_path=output_path,
        )

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["output_path"] = output_path
        jobs[job_id]["frames"] = len(frames)

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)


@app.get("/status/{job_id}")
async def get_job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    return {
        "job_id": job_id,
        "status": job["status"],
        "output_url": f"/download/{job_id}" if job.get("output_path") else None,
        "details": job,
    }


@app.get("/system/status", response_model=StatusResponse)
async def system_status():
    dream = get_dream()
    status = dream.get_status()
    return StatusResponse(**status)


@app.get("/models")
async def list_models():
    from ..model_loader.core import ModelLoader
    return {
        "models": list(ModelLoader.MODEL_CONFIGS.keys()),
        "configs": ModelLoader.MODEL_CONFIGS,
    }


@app.post("/train")
async def train_memory_palace(video_dir: str, output_dir: str = "data/indexes"):
    from ..training.pipeline import TrainingPipeline

    pipeline = TrainingPipeline(video_dir=video_dir, output_dir=output_dir)
    count = pipeline.process_videos()

    return {
        "fragments_processed": count,
        "output_dir": output_dir,
    }


def start_server(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run(app, host=host, port=port)
