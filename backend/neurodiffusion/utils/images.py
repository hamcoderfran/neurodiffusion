from __future__ import annotations
import base64, io
import numpy as np
import torch
from PIL import Image


def b64_to_pil(image_b64: str, size: int = 512) -> Image.Image:
    if image_b64.startswith("data:image"):
        image_b64 = image_b64.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB").resize((size, size))


def pil_to_b64(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def pil_to_tensor(image: Image.Image, device: str = "cuda") -> torch.Tensor:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    arr = (x[0].detach().clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)
