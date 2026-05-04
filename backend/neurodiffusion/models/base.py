from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import torch
from PIL import Image

@dataclass
class BrainScore:
    score: float
    target: float
    suppress: float
    roi_activations: Dict[str, float]
    source: str
    n_vertices: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

class BrainModelAdapter(ABC):
    name: str = "base"
    source: str = "BASE"

    @abstractmethod
    def list_rois(self) -> List[str]: ...

    @abstractmethod
    def score_image(self, image: Image.Image, target_rois: List[str], suppress_rois: Optional[List[str]] = None) -> BrainScore: ...

    @abstractmethod
    def differentiable_score(self, image_bchw: torch.Tensor, target_rois: List[str], suppress_rois: Optional[List[str]] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def health(self) -> Dict[str, Any]:
        return {"name": self.name, "source": self.source, "n_rois": len(self.list_rois())}
