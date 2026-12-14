"""Multi-View Diffusion (Zero123++ / InstantMesh) adapter placeholder for Phase 2 (Colab GPU)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ai_engine.pipelines.base import BasePipeline
from ai_engine.schemas import InferenceResult, PreprocessResult


class Zero123Pipeline(BasePipeline):
    """Placeholder interface for Zero123++ + InstantMesh (CUDA GPU 12-16GB+ VRAM required)."""

    name = "zero123_instantmesh"
    paradigm = "Multi-View Diffusion -> 3D Mesh (Closed Mesh)"
    requires_gpu = True

    def __init__(
        self,
        model_id: str = "sudo-ai/zero123plus-v1.2 + TencentARC/InstantMesh",
        device: Optional[str] = None,
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id

    def load(self) -> float:
        raise RuntimeError(
            "Zero123++ (+ InstantMesh) en az 12-16 GB CUDA VRAM gerektirir ve "
            "Aşama 2 kapsamında Google Colab GPU ortamında aktive edilecektir."
        )

    def run(self, preprocess: PreprocessResult, output_dir: str | Path) -> InferenceResult:
        return InferenceResult(
            pipeline_name=self.name,
            model_id=self.model_id,
            paradigm=self.paradigm,
            status="skipped",
            hyperparameters={"model_id": self.model_id, "requires_gpu": True},
            error_message=(
                "Zero123++ (+ InstantMesh) CUDA GPU (12-16GB+ VRAM) gerektirir; "
                "yerel CPU ortamında atlandı (Aşama 2 - Google Colab T4/L4 hedefi)."
            ),
        )
