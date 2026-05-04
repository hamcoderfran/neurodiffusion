from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from neurodiffusion.utils.images import b64_to_pil, pil_to_b64, pil_to_tensor, tensor_to_pil

@dataclass
class OptConfig:
    image_b64: Optional[str] = None
    prompt: Optional[str] = None
    target_rois: List[str] = field(default_factory=list)
    suppress_rois: List[str] = field(default_factory=list)
    mode: str = "pixel"          # pixel | latent_stub
    steps: int = 80
    lr: float = 0.02
    seed: int = 42
    verify_every: int = 20
    height: int = 512
    width: int = 512
    lambdas: Dict[str, float] = field(default_factory=lambda: {
        "brain":1.0,"suppress":0.3,"diffusion":0.35,"lpips":0.35,"tv":0.08,"realism":0.15,"range":0.05
    })
    guards: Dict[str, bool] = field(default_factory=lambda: {
        "dyn_penalty": True, "early_stop": True, "aug": True, "pipeline_verify": True
    })

class DiffusionBrainOptimizer:
    def __init__(self, brain_model, device: str = "cuda", sd_model: str = "runwayml/stable-diffusion-v1-5", load_sd: bool = True):
        self.brain = brain_model
        self.device = device
        self.sd_model = sd_model
        self.sd = None
        self.lpips = None
        if load_sd:
            self.load_diffusion()

    def load_diffusion(self):
        print(f"[opt] loading diffusion prior: {self.sd_model}")
        from diffusers import StableDiffusionPipeline
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.sd = StableDiffusionPipeline.from_pretrained(self.sd_model, torch_dtype=dtype, safety_checker=None).to(self.device)
        self.sd.set_progress_bar_config(disable=True)
        try:
            import lpips
            self.lpips = lpips.LPIPS(net="alex").to(self.device).eval()
            for p in self.lpips.parameters(): p.requires_grad_(False)
        except Exception as e:
            print(f"[opt] LPIPS unavailable; using L1 perceptual fallback: {e}")

    def _init_image(self, cfg: OptConfig) -> torch.Tensor:
        torch.manual_seed(cfg.seed)
        if cfg.image_b64:
            pil = b64_to_pil(cfg.image_b64, cfg.width)
        elif cfg.prompt and self.sd is not None:
            with torch.no_grad():
                pil = self.sd(cfg.prompt, num_inference_steps=30, guidance_scale=7.5).images[0].resize((cfg.width, cfg.height))
        else:
            arr = (np.random.default_rng(cfg.seed).random((cfg.height, cfg.width, 3)) * 255).astype(np.uint8)
            pil = Image.fromarray(arr)
        return pil_to_tensor(pil, self.device)

    def _tv(self, x):
        return (x[...,1:,:]-x[...,:-1,:]).abs().mean() + (x[...,:,1:]-x[...,:,:-1]).abs().mean()

    def _realism(self, x):
        k = torch.tensor([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=x.dtype, device=x.device).view(1,1,3,3).expand(3,1,3,3)
        return F.conv2d(x, k, padding=1, groups=3).abs().mean()

    def _diffusion_prior(self, x):
        if self.sd is None:
            return torch.zeros((), device=x.device)
        dtype = next(self.sd.vae.parameters()).dtype
        xin = (x * 2 - 1).to(dtype)
        with torch.autocast(device_type="cuda", enabled=self.device.startswith("cuda")):
            z = self.sd.vae.encode(xin).latent_dist.sample() * self.sd.vae.config.scaling_factor
            rec = (self.sd.vae.decode(z / self.sd.vae.config.scaling_factor).sample / 2 + 0.5).clamp(0,1).float()
        return F.mse_loss(rec, x.float())

    def _perceptual(self, x, x0):
        if self.lpips is not None:
            return self.lpips(x*2-1, x0*2-1).mean()
        return F.l1_loss(x, x0)

    def _aug_target(self, x, cfg: OptConfig):
        vals = []
        for i in range(2):
            xa = (x + torch.randn_like(x)*0.01).clamp(0,1)
            if i == 1: xa = torch.flip(xa, [-1])
            vals.append(self.brain.differentiable_score(xa, cfg.target_rois, cfg.suppress_rois)[0])
        return torch.stack(vals).mean()

    def run(self, cfg: OptConfig, callback: Optional[Callable[[int,int,Dict[str,Any],str],None]] = None):
        if not cfg.target_rois:
            cfg.target_rois = ["V1"]
        x = self._init_image(cfg).detach().clone().requires_grad_(True)
        x0 = x.detach().clone()
        opt = torch.optim.Adam([x], lr=cfg.lr)
        L = {**OptConfig().lambdas, **(cfg.lambdas or {})}
        history = []
        best = {"score": -1e9, "image": tensor_to_pil(x), "step": 0}
        init_gt = self.brain.score_image(tensor_to_pil(x), cfg.target_rois, cfg.suppress_rois)
        print(f"[opt] initial pipeline score={init_gt.score:.4f} source={init_gt.source}")

        for step in range(1, cfg.steps+1):
            opt.zero_grad(set_to_none=True)
            tgt = self._aug_target(x, cfg) if cfg.guards.get("aug", True) else self.brain.differentiable_score(x, cfg.target_rois, cfg.suppress_rois)[0]
            _, sup, _ = self.brain.differentiable_score(x, cfg.target_rois, cfg.suppress_rois)
            l_brain = -tgt
            l_supp = sup
            l_diff = self._diffusion_prior(x)
            l_perc = self._perceptual(x, x0)
            l_tv = self._tv(x)
            l_real = self._realism(x)
            l_range = (F.relu(-x) + F.relu(x-1)).mean()
            loss = L["brain"]*l_brain + L["suppress"]*l_supp + L["diffusion"]*l_diff + L["lpips"]*l_perc + L["tv"]*l_tv + L["realism"]*l_real + L["range"]*l_range
            loss.backward()
            torch.nn.utils.clip_grad_norm_([x], 1.0)
            opt.step()
            with torch.no_grad(): x.clamp_(0,1)
            coherence = float(max(0.0, 1.0 - (float(l_perc.detach()) + float(l_real.detach()))/3.0))
            metrics = {"step":step,"total_steps":cfg.steps,"loss":float(loss.detach()),"brain":float(tgt.detach()),"suppress":float(sup.detach()),"diffusion":float(l_diff.detach()),"perceptual":float(l_perc.detach()),"tv":float(l_tv.detach()),"realism":float(l_real.detach()),"coherence":coherence,"source":"BRAIN_MODEL_DIFFERENTIABLE"}
            if cfg.guards.get("dyn_penalty", True) and coherence < 0.5:
                L["lpips"] *= 1.03; L["realism"] *= 1.03; L["tv"] *= 1.02
            if cfg.guards.get("pipeline_verify", True) and (step % max(1, cfg.verify_every) == 0 or step == cfg.steps):
                gt = self.brain.score_image(tensor_to_pil(x), cfg.target_rois, cfg.suppress_rois)
                metrics.update({"gt_pipeline_score":gt.score,"gt_source":gt.source})
                print(f"[opt] step={step} diff={float(tgt.detach()):.4f} gt={gt.score:.4f} source={gt.source}")
                if gt.score > best["score"]:
                    best = {"score": gt.score, "image": tensor_to_pil(x), "step": step}
            history.append(metrics)
            if callback and (step == 1 or step % 5 == 0 or step == cfg.steps):
                callback(step, cfg.steps, metrics, pil_to_b64(tensor_to_pil(x)))
            if cfg.guards.get("early_stop", True) and coherence < 0.20:
                print(f"[opt] early stop step={step} coherence={coherence:.3f}")
                break
        final_img = best["image"] if best["step"] > 0 else tensor_to_pil(x)
        final_gt = self.brain.score_image(final_img, cfg.target_rois, cfg.suppress_rois)
        return {"image_b64": pil_to_b64(final_img), "history": history, "initial_gt_score": init_gt.score, "final_gt_score": final_gt.score, "best_step": best["step"], "final_metrics": history[-1] if history else {}, "model_source": final_gt.source, "warning": "Predicted model-based fMRI activation, not measured neural data."}
