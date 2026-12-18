"""Environment-driven configuration for the FastAPI 3D reconstruction backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class BackendSettings:
    """Centralized settings with sensible defaults for both local CPU and Colab GPU."""

    storage_dir: Path = field(default_factory=lambda: Path(os.environ.get("BACKEND_STORAGE_DIR", "outputs/api_storage")))
    db_path: Path = field(default_factory=lambda: Path(os.environ.get("BACKEND_DB_PATH", "outputs/api_storage/jobs.db")))
    benchmark_json_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("BENCHMARK_JSON_PATH", "docs/benchmark_stage3/benchmark_results.json")
        )
    )
    model_cache_dir: Path = field(default_factory=lambda: Path(os.environ.get("MODEL_CACHE_DIR", ".model_cache")))
    tsr_repo_dir: Optional[str] = field(default_factory=lambda: os.environ.get("TRIPOSR_DIR"))
    instantmesh_repo_dir: Optional[str] = field(default_factory=lambda: os.environ.get("INSTANTMESH_DIR"))
    hunyuan3d_repo_dir: Optional[str] = field(default_factory=lambda: os.environ.get("HUNYUAN3D_DIR"))
    remote_gpu_url: Optional[str] = field(default_factory=lambda: os.environ.get("REMOTE_GPU_URL") or None)
    max_upload_mb: int = field(default_factory=lambda: int(os.environ.get("MAX_UPLOAD_MB", "15")))
    cors_origins: List[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.environ.get("CORS_ORIGINS", "*").split(",")
            if o.strip()
        ]
    )

    def ensure_dirs(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
