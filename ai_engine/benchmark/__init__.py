"""Academic 3D Reconstruction Benchmark Suite (Stage 3)."""

from ai_engine.benchmark.dataset import GSODatasetManager, create_synthetic_benchmark_dataset
from ai_engine.benchmark.geometry_metrics import evaluate_geometry
from ai_engine.benchmark.visual_metrics import VisualEvaluator

__all__ = [
    "GSODatasetManager",
    "create_synthetic_benchmark_dataset",
    "evaluate_geometry",
    "VisualEvaluator",
]
