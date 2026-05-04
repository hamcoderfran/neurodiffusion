# NeuroDiffusion Studio

Full-stack fMRI-guided image diffusion optimization platform.

**Default scientific path:** `TRIBE v2 -> predicted cortical activation -> image optimization`.

**Important:** outputs are predicted, model-based fMRI activation estimates. They are not measured neural data.

## What is included

```text
neurodiffusion-studio/
  frontend/index.html                  Browser UI
  backend/neurodiffusion/api/server.py FastAPI app
  backend/neurodiffusion/models/       Brain-model adapter layer
  backend/neurodiffusion/optim/        Image optimization loop
  configs/                             Local/server env presets
  scripts/                             One-command local runners
  docker/                              GPU Docker deployment
```

## Model adapters

Built in:

- `tribev2`: real Meta/Facebook TRIBE v2 scorer. Requires HF access, accepted gated licenses, CUDA, ffmpeg.
- `simulated`: fast fallback for UI/debug only.

Model notes for future adapters:

- **MindEye / MindEye2**: fMRI-to-image reconstruction via CLIP/diffusion priors. Useful if you want to start from fMRI recordings, not just optimize images for predicted responses.
- **BrainCLIP**: maps fMRI into CLIP space. Useful as semantic ensemble prior if you have checkpoints.
- **Algonauts/TRIBE training code**: useful for training/evaluating custom video fMRI encoders.
- **BrainACTIV-like objective**: this project implements the same general class of target-region image manipulation, but uses TRIBE v2 by default.

## Fast local smoke test, no GPU model

```bash
cd neurodiffusion-studio
bash scripts/run_local_simulated.sh
```

Open:

```text
frontend/index.html
```

Set API URL to:

```text
http://localhost:8000
```

## Real TRIBE v2 local run

Prerequisites:

- NVIDIA GPU, ideally 24 GB VRAM or more
- CUDA-compatible driver
- Python 3.10/3.11
- `ffmpeg`
- Hugging Face token
- Access to `facebook/tribev2` and required gated dependencies such as LLaMA

```bash
cd neurodiffusion-studio
bash scripts/run_local_tribe.sh
```

Then open `frontend/index.html`.

## Manual install

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch==2.3.0 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e '.[tribe,clip]'
huggingface-cli login
BRAIN_MODEL=tribev2 LOAD_SD=1 neurodiffusion-server
```

## Server / GPU box deployment

```bash
cd docker
docker compose up --build
```

Make sure the server has NVIDIA Container Toolkit installed and your Hugging Face cache/token is mounted.

## API

```bash
curl http://localhost:8000/health
curl http://localhost:8000/models
curl http://localhost:8000/rois
```

Start optimization:

```bash
curl -X POST http://localhost:8000/optimize \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a face in soft light","target_rois":["FFC","VVC"],"suppress_rois":["V1"],"steps":40}'
```

Poll:

```bash
curl http://localhost:8000/status/<job_id>
```

## Verification checklist for real TRIBE

1. `/health` should report `brain.name = tribev2`, `source = TRIBE_V2_REAL`, and a large `tribe_param_count`.
2. `nvidia-smi` should show Python using GPU memory during startup and optimization.
3. Optimization logs should show periodic `gt_pipeline_score` from `TRIBE_V2_REAL_PIPELINE`.
4. If HF auth/license is missing, real mode should fail instead of falling back when `ALLOW_SIMULATED=0`.

## Safety / scientific constraints

Keep the regularizers on. Directly maximizing a high-dimensional neural surrogate can find adversarial image directions. Use the diffusion prior, perceptual loss, TV/realism penalties, augmentation consistency, and periodic pipeline verification.

