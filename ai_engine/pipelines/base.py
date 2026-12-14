"""Abstract base interface for all 3D reconstruction pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from ai_engine.schemas import InferenceResult, PreprocessResult


class BasePipeline(ABC):
    """Unified contract for single-image 3D reconstruction methods."""

    name: str = "base"
    paradigm: str = "unknown"
    requires_gpu: bool = False

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or self._detect_device()
        self._loaded = False

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @abstractmethod
    def load(self) -> float:
        """Load model weights into memory and return load time in seconds."""

    @abstractmethod
    def run(self, preprocess: PreprocessResult, output_dir: str | Path) -> InferenceResult:
        """Execute 3D reconstruction on preprocessed inputs and persist artifacts."""

    def unload(self) -> None:
        """Release model references and free device memory if applicable."""
        self._loaded = False
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
