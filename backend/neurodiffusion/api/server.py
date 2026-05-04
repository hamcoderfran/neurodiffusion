from __future__ import annotations
import os, uuid, threading
from typing import Dict, List, Optional, Any
import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image
import io

from neurodiffusion.models.registry import create_brain_model, available_models
from neurodiffusion.optim.optimizer import DiffusionBrainOptimizer, OptConfig
from neurodiffusion.utils.images import b64_to_pil

class Settings(BaseModel):
    model_kind: str = Field(default_factory=lambda: os.getenv("BRAIN_MODEL", "tribev2"))
    cache_folder: str = Field(default_factory=lambda: os.getenv("CACHE_DIR", "./cache"))
    sd_model: str = Field(default_factory=lambda: os.getenv("SD_MODEL", "runwayml/stable-diffusion-v1-5"))
    load_sd: bool = Field(default_factory=lambda: os.getenv("LOAD_SD", "1") != "0")
    allow_simulated: bool = Field(default_factory=lambda: os.getenv("ALLOW_SIMULATED", "1") == "1")

app = FastAPI(title="NeuroDiffusion Studio", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
settings = Settings()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
JOBS: Dict[str, Dict[str, Any]] = {}

print(f"[server] device={DEVICE} model={settings.model_kind}")
try:
    brain = create_brain_model(settings.model_kind, DEVICE, cache_folder=settings.cache_folder)
except Exception as e:
    if settings.allow_simulated:
        print(f"[server] failed to load {settings.model_kind}: {e}\n[server] falling back to simulated model")
        brain = create_brain_model("simulated", DEVICE, cache_folder=settings.cache_folder)
    else:
        raise
optimizer = DiffusionBrainOptimizer(brain, DEVICE, sd_model=settings.sd_model, load_sd=settings.load_sd)

class OptimizeReq(BaseModel):
    image_b64: Optional[str] = None
    prompt: Optional[str] = None
    target_rois: List[str] = []
    suppress_rois: List[str] = []
    mode: str = "pixel"
    steps: int = 80
    lr: float = 0.02
    seed: int = 42
    verify_every: int = 20
    lambdas: Dict[str, float] = {}
    guards: Dict[str, bool] = {}

@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE, "settings": settings.model_dump(), "brain": brain.health(), "cuda": torch.cuda.is_available()}

@app.get("/models")
def models():
    return available_models()

@app.get("/rois")
def rois():
    return brain.list_rois()

@app.post("/score")
async def score(file: UploadFile = File(...), rois: str = Form(""), suppress: str = Form("")):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB").resize((512,512))
    out = brain.score_image(img, [r.strip() for r in rois.split(",") if r.strip()], [r.strip() for r in suppress.split(",") if r.strip()])
    return out.__dict__

@app.post("/score_b64")
def score_b64(image_b64: str, target_rois: List[str] = [], suppress_rois: List[str] = []):
    img = b64_to_pil(image_b64)
    return brain.score_image(img, target_rois, suppress_rois).__dict__

def _run_job(jid: str, cfg: OptConfig):
    try:
        JOBS[jid]["status"] = "running"
        def cb(step, total, metrics, image_b64):
            JOBS[jid].update(progress=step/total, metrics=metrics, preview=image_b64)
        JOBS[jid]["result"] = optimizer.run(cfg, callback=cb)
        JOBS[jid]["status"] = "done"
        JOBS[jid]["progress"] = 1.0
    except Exception as e:
        JOBS[jid]["status"] = "error"
        JOBS[jid]["error"] = repr(e)

@app.post("/optimize")
def optimize(req: OptimizeReq):
    cfg = OptConfig(**req.model_dump(exclude_none=True))
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"status": "queued", "progress": 0.0}
    threading.Thread(target=_run_job, args=(jid, cfg), daemon=True).start()
    return {"job_id": jid}

@app.get("/status/{jid}")
def status(jid: str):
    return JOBS.get(jid, {"status": "missing", "error": "unknown job"})

@app.post("/shutdown_job/{jid}")
def shutdown_job(jid: str):
    # cooperative cancellation can be added; current optimizer runs per thread until done.
    JOBS.setdefault(jid, {})["cancel_requested"] = True
    return {"ok": True, "note": "cancel flag set; long GPU call may finish current step first"}


def main():
    import uvicorn
    uvicorn.run("neurodiffusion.api.server:app", host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")), reload=False)

if __name__ == "__main__":
    main()
