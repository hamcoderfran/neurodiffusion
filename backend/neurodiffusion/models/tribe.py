from __future__ import annotations
import json, tempfile, subprocess, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from .base import BrainModelAdapter, BrainScore

DEFAULT_ROIS = ["V1","V2","V3","V4","V8","LO1","LO2","LO3","FFC","PIT","VVC","MT","MST","V3A","FST","PPA","OPA","RSC","A1","PBelt","IPS1","7AL"]

class TribeV2BrainModel(BrainModelAdapter, nn.Module):
    """TRIBE v2 adapter. The pipeline path is authoritative; differentiable path is best-effort because TRIBE APIs may change."""
    name = "tribev2"
    source = "TRIBE_V2_REAL"

    def __init__(self, device: str = "cuda", cache_folder: str = "./cache", n_video_frames: int = 4, fp16: bool = True):
        nn.Module.__init__(self)
        self.device = device
        self.cache_folder = cache_folder
        self.n_frames = n_video_frames
        print("[tribe] loading facebook/tribev2", flush=True)
        t0 = time.time()
        from tribev2.demo_utils import TribeModel
        self.tribe = TribeModel.from_pretrained("facebook/tribev2", cache_folder=cache_folder)
        self.tribe_nn = self.tribe.model.to(device).eval()
        if fp16 and device.startswith("cuda"):
            try: self.tribe_nn.half()
            except Exception: pass
        for p in self.tribe_nn.parameters(): p.requires_grad_(False)
        self.n_params = sum(p.numel() for p in self.tribe_nn.parameters())
        self.atlas = self._load_atlas()
        self.video_extractor = self._locate_video_extractor()
        self.video_extractor.eval()
        for p in self.video_extractor.parameters(): p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
        print(f"[tribe] loaded in {time.time()-t0:.1f}s params={self.n_params:,} rois={len(self.atlas)}", flush=True)

    def _load_atlas(self) -> Dict[str, List[int]]:
        cache_path = Path(self.cache_folder) / "hcp_mmp1_fsa5.json"
        if cache_path.exists():
            return json.load(open(cache_path))
        try:
            from tribev2.utils_fmri import get_roi_indices
            idx = get_roi_indices(atlas="HCP-MMP1", mesh="fsaverage5")
            out = {k: list(map(int, v)) for k, v in idx.items()}
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            json.dump(out, open(cache_path, "w"))
            return out
        except Exception as e:
            # Stable fallback to keep app booting; user can replace with exact atlas JSON.
            rng = np.random.default_rng(123)
            n_vertices = 20484
            print(f"[tribe] warning: exact atlas unavailable ({e}); using deterministic ROI placeholders")
            return {r: rng.choice(n_vertices, size=256, replace=False).tolist() for r in DEFAULT_ROIS}

    def _locate_video_extractor(self):
        if hasattr(self.tribe, "feature_extractors"):
            fx = self.tribe.feature_extractors
            if isinstance(fx, dict) and "video" in fx: return fx["video"].to(self.device)
        for name, m in getattr(self.tribe, "named_modules", lambda: [])():
            if "vjepa" in name.lower() or "video" in name.lower(): return m.to(self.device)
        raise RuntimeError("Could not locate TRIBE video extractor. Inspect tribe.feature_extractors or tribev2 model API.")

    def list_rois(self) -> List[str]: return list(self.atlas.keys())

    @torch.no_grad()
    def score_image(self, image: Image.Image, target_rois: List[str], suppress_rois: Optional[List[str]] = None) -> BrainScore:
        suppress_rois = suppress_rois or []
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "frame.png"; mp4 = Path(td) / "stim.mp4"
            image.convert("RGB").resize((512,512)).save(png)
            subprocess.run(["ffmpeg","-y","-loop","1","-t","1","-i",str(png),"-vf","scale=512:512","-pix_fmt","yuv420p",str(mp4)], check=True, capture_output=True)
            df = self.tribe.get_events_dataframe(video_path=mp4)
            preds, _ = self.tribe.predict(events=df)
        acts = {r: float(preds[:, np.asarray(ix, dtype=int)].mean()) for r, ix in self.atlas.items()}
        tgt = float(np.mean([acts[r] for r in target_rois])) if target_rois else 0.0
        sup = float(np.mean([acts[r] for r in suppress_rois])) if suppress_rois else 0.0
        return BrainScore(score=tgt-0.3*sup, target=tgt, suppress=sup, roi_activations=acts, source="TRIBE_V2_REAL_PIPELINE", n_vertices=int(preds.shape[1]), extra={"n_timesteps": int(preds.shape[0])})

    def _video_features(self, image_bchw: torch.Tensor) -> torch.Tensor:
        dtype = next(self.video_extractor.parameters(), image_bchw).dtype if hasattr(self.video_extractor, "parameters") else image_bchw.dtype
        x = F.interpolate(image_bchw, size=(224,224), mode="bilinear", align_corners=False)
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        video = x.unsqueeze(1).expand(-1, self.n_frames, -1, -1, -1).contiguous().to(dtype=dtype)
        feats = self.video_extractor(video)
        if isinstance(feats, dict): feats = next(iter(feats.values()))
        if isinstance(feats, (tuple, list)): feats = feats[0]
        if feats.dim() == 4: feats = feats.mean(dim=2)
        return feats

    def _zero_dim(self, name: str, fallback: int = 1024) -> int:
        for attr in [f"{name}_dim", f"d_{name}", f"{name}_feature_dim"]:
            if hasattr(self.tribe_nn, attr): return int(getattr(self.tribe_nn, attr))
        return fallback

    def forward_fmri(self, image_bchw: torch.Tensor) -> torch.Tensor:
        v_feats = self._video_features(image_bchw)
        B, T, _ = v_feats.shape
        z_audio = torch.zeros(B, T, self._zero_dim("audio"), device=v_feats.device, dtype=v_feats.dtype)
        z_text = torch.zeros(B, T, self._zero_dim("text"), device=v_feats.device, dtype=v_feats.dtype)
        modal = {"video": v_feats, "audio": z_audio, "text": z_text}
        try:
            preds = self.tribe_nn(modal)
        except TypeError:
            preds = self.tribe_nn(video=v_feats, audio=z_audio, text=z_text)
        if isinstance(preds, dict): preds = preds.get("preds") or preds.get("fmri") or next(iter(preds.values()))
        if isinstance(preds, (tuple, list)): preds = preds[0]
        if preds.dim() == 3: preds = preds.mean(dim=1)
        return preds.float()

    def differentiable_score(self, image_bchw: torch.Tensor, target_rois: List[str], suppress_rois: Optional[List[str]] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        preds = self.forward_fmri(image_bchw)
        dev = preds.device
        tgt = torch.stack([preds[:, torch.as_tensor(self.atlas[r], dtype=torch.long, device=dev)].mean() for r in target_rois]).mean() if target_rois else torch.zeros((), device=dev)
        sup = torch.stack([preds[:, torch.as_tensor(self.atlas[r], dtype=torch.long, device=dev)].mean() for r in suppress_rois]).mean() if suppress_rois else torch.zeros((), device=dev)
        return tgt, sup, preds

    def health(self) -> Dict[str, Any]:
        return {"name": self.name, "source": self.source, "n_rois": len(self.atlas), "tribe_param_count": self.n_params, "device": self.device}
