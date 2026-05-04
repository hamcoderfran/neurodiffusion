from __future__ import annotations
from typing import Dict, Any

MODEL_NOTES = {
    "tribev2": "Default real encoder: Meta/Facebook TRIBE v2, predicts fMRI responses to video/audio/text stimuli.",
    "simulated": "Fast local fallback for UI testing only; never use for scientific claims.",
    "mindeye2": "Optional future adapter for fMRI-to-image decoding/reconstruction; not a direct image-to-fMRI scorer unless wrapped with a trained encoder.",
    "brainclip": "Optional CLIP-space fMRI decoder; useful as an ensemble semantic prior if you provide checkpoint/config.",
    "algonauts2025": "Optional training/evaluation codebase for video fMRI encoding models; can be added as custom adapter.",
}

def create_brain_model(kind: str, device: str, cache_folder: str = "./cache", **kwargs):
    kind = (kind or "tribev2").lower()
    if kind == "tribev2":
        from .tribe import TribeV2BrainModel
        return TribeV2BrainModel(device=device, cache_folder=cache_folder, **kwargs)
    if kind == "simulated":
        from .simulated import SimulatedBrainModel
        return SimulatedBrainModel(device=device if device.startswith("cuda") else "cpu")
    raise ValueError(f"Model adapter '{kind}' is not installed. Available built-ins: tribev2, simulated. Notes: {MODEL_NOTES}")

def available_models() -> Dict[str, Any]:
    return MODEL_NOTES
