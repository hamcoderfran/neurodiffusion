from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .base import BrainModelAdapter, BrainScore

ROI_LIST = [
    "V1","V2","V3","V4","V8","LO1","LO2","LO3","FFC","PIT","VVC",
    "MT","MST","V3A","FST","PSL","STSv","STSd","STGa","TPOJ1","A1","PBelt","IPS1","7AL","PPA","OPA","RSC","EBA"
]
ROI_GROUP = {**{r:"visual" for r in ["V1","V2","V3","V4","V8","LO1","LO2","LO3"]},
             **{r:"faces" for r in ["FFC","PIT","VVC"]},
             **{r:"motion" for r in ["MT","MST","V3A","FST"]},
             **{r:"language" for r in ["PSL","STSv","STSd","STGa","TPOJ1"]},
             **{r:"places" for r in ["PPA","OPA","RSC"]}, "EBA":"body", "A1":"audio", "PBelt":"audio", "IPS1":"attention", "7AL":"attention"}

class SimulatedBrainModel(BrainModelAdapter):
    """Fast CPU/GPU-safe fallback. Useful for UI development only; not scientific."""
    name = "simulated"
    source = "SIMULATED_NOT_NEURAL_DATA"

    def __init__(self, device: str = "cpu", n_vertices: int = 20484):
        self.device = device
        self.n_vertices = n_vertices
        rng = np.random.default_rng(42)
        self.atlas = {r: rng.choice(n_vertices, size=256, replace=False).tolist() for r in ROI_LIST}
        self._weights = torch.randn(len(ROI_LIST), 8, device=device) * 0.2
        self._weights.requires_grad_(False)

    def list_rois(self) -> List[str]:
        return ROI_LIST

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        # differentiable handcrafted image descriptors: color, contrast, edge, symmetry
        x_small = F.interpolate(x, size=(128,128), mode="bilinear", align_corners=False)
        mean = x_small.mean(dim=(2,3))
        gray = x_small.mean(1, keepdim=True)
        dx = (gray[:,:,:,1:] - gray[:,:,:,:-1]).abs().mean(dim=(1,2,3), keepdim=True)
        dy = (gray[:,:,1:,:] - gray[:,:,:-1,:]).abs().mean(dim=(1,2,3), keepdim=True)
        contrast = gray.std(dim=(2,3)).view(-1,1)
        sym = 1 - (x_small - torch.flip(x_small, [-1])).abs().mean(dim=(1,2,3), keepdim=True)
        sat = (x_small.max(1).values - x_small.min(1).values).mean(dim=(1,2), keepdim=True)
        bright = gray.mean(dim=(2,3)).view(-1,1)
        return torch.cat([mean, dx.view(-1,1), dy.view(-1,1), contrast, sym.view(-1,1), sat.view(-1,1), bright], dim=1)

    def _roi_preds(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = self._features(x)
        scores = torch.sigmoid(f @ self._weights.T + 0.1)
        return {r: scores[:, i].mean() for i, r in enumerate(ROI_LIST)}

    def score_image(self, image: Image.Image, target_rois: List[str], suppress_rois: Optional[List[str]] = None) -> BrainScore:
        from neurodiffusion.utils.images import pil_to_tensor
        x = pil_to_tensor(image, self.device)
        acts_t = self._roi_preds(x)
        acts = {k: float(v.detach().cpu()) for k, v in acts_t.items()}
        suppress_rois = suppress_rois or []
        target = float(np.mean([acts[r] for r in target_rois])) if target_rois else 0.0
        sup = float(np.mean([acts[r] for r in suppress_rois])) if suppress_rois else 0.0
        return BrainScore(score=target-0.3*sup, target=target, suppress=sup, roi_activations=acts, source=self.source, n_vertices=self.n_vertices)

    def differentiable_score(self, image_bchw: torch.Tensor, target_rois: List[str], suppress_rois: Optional[List[str]] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        acts = self._roi_preds(image_bchw)
        target = torch.stack([acts[r] for r in target_rois]).mean() if target_rois else torch.zeros((), device=image_bchw.device)
        sup = torch.stack([acts[r] for r in suppress_rois]).mean() if suppress_rois else torch.zeros((), device=image_bchw.device)
        preds = torch.zeros(image_bchw.shape[0], self.n_vertices, device=image_bchw.device)
        for r, idx in self.atlas.items():
            preds[:, torch.tensor(idx, device=image_bchw.device)] = acts[r]
        return target, sup, preds
