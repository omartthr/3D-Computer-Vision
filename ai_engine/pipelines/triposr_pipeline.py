"""Feed-Forward Single-Image 3D Mesh Reconstruction adapter for TripoSR."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
import numpy as np
import psutil
import torch
import trimesh
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai_engine.metrics import file_size_mb, track_resources
from ai_engine.pipelines.base import BasePipeline
from ai_engine.schemas import GeometryStats, InferenceResult, PreprocessResult, SystemMetrics


class TripoSRPipeline(BasePipeline):
    """Adapter for stabilityai/TripoSR (Feed-Forward LRM-based 3D Mesh generator)."""

    name = "triposr"
    paradigm = "Feed-Forward 3D Generation (Closed Mesh)"
    requires_gpu = False  # Runs on CPU technically, but requires >=6GB free RAM & is slow on CPU

    def __init__(
        self,
        model_id: str = "stabilityai/TripoSR",
        device: Optional[str] = None,
        mc_resolution: Optional[int] = None,
        chunk_size: Optional[int] = None,
        min_cpu_free_ram_gb: float = 3.5,
        allow_low_ram: bool = False,
        export_preview: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.mc_resolution = mc_resolution if mc_resolution is not None else (256 if self.device == "cuda" else 128)
        self.chunk_size = chunk_size if chunk_size is not None else (8192 if self.device == "cuda" else 2048)
        self.min_cpu_free_ram_gb = min_cpu_free_ram_gb
        self.allow_low_ram = allow_low_ram
        self.export_preview = export_preview
        self._model = None

    @staticmethod
    def check_readiness(device: Optional[str] = None) -> Dict[str, Any]:
        """Inspect local environment readiness for running TripoSR."""
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        vm = psutil.virtual_memory()
        has_tsr = importlib.util.find_spec("tsr") is not None
        has_torchmcubes = importlib.util.find_spec("torchmcubes") is not None
        has_skimage = importlib.util.find_spec("skimage") is not None
        has_mcubes = importlib.util.find_spec("mcubes") is not None

        return {
            "device": dev,
            "cuda_available": bool(torch.cuda.is_available()),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
            "has_tsr_package": has_tsr,
            "has_torchmcubes": has_torchmcubes,
            "has_skimage_fallback": has_skimage,
            "has_pymcubes_fallback": has_mcubes,
            "ready_for_inference": bool(has_tsr and (has_torchmcubes or has_skimage or has_mcubes)),
        }

    def load(self) -> float:
        if self._loaded and self._model is not None:
            return 0.0

        readiness = self.check_readiness(self.device)
        if not readiness["has_tsr_package"]:
            raise RuntimeError(
                "TripoSR ('tsr' paketi) bu ortamda kurulu değil. "
                "Kurulum için: TripoSR deposunu klonlayıp kurun veya Aşama 2 Colab GPU ortamında çalıştırın."
            )
        if not (readiness["has_torchmcubes"] or readiness["has_skimage_fallback"] or readiness["has_pymcubes_fallback"]):
            raise RuntimeError(
                "Marching Cubes kütüphanesi bulunamadı (torchmcubes / scikit-image / PyMCubes gerekli)."
            )
        if self.device == "cpu" and not self.allow_low_ram:
            avail_gb = readiness["ram_available_gb"]
            if avail_gb < self.min_cpu_free_ram_gb:
                raise MemoryError(
                    f"CPU modunda TripoSR için yeterli boş RAM yok "
                    f"(Mevcut boş: {avail_gb:.2f} GB, minimum önerilen: {self.min_cpu_free_ram_gb:.2f} GB). "
                    "OOM riskini önlemek için Colab GPU (T4 16GB+) ortamında çalıştırın veya --allow-low-ram kullanın."
                )

        t0 = time.perf_counter()
        from tsr.system import TSR

        self._model = TSR.from_pretrained(
            self.model_id,
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        self._model.renderer.set_chunk_size(self.chunk_size)
        self._model.to(self.device)
        self._loaded = True
        return time.perf_counter() - t0

    def unload(self) -> None:
        self._model = None
        super().unload()

    @staticmethod
    def _save_mesh_multiview(mesh: trimesh.Trimesh, out_path: Path, max_points: int = 25000) -> None:
        """Sample surface points with vertex colors and render 4 canonical views."""
        pts = np.asarray(mesh.vertices)
        if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
            cols = np.asarray(mesh.visual.vertex_colors)[:, :3] / 255.0
        else:
            cols = np.full((len(pts), 3), 0.65)

        if len(pts) > max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(pts), size=max_points, replace=False)
            pts = pts[idx]
            cols = cols[idx]

        x, y, z = pts[:, 0], -pts[:, 2], pts[:, 1]
        views = [
            ("Ön Görünüm (0°)", 10, -90),
            ("Çapraz Yan (45°)", 15, -45),
            ("Üst Görünüm (90°)", 85, -90),
            ("Arka Görünüm (180° — Tam 3B)", 10, 90),
        ]
        fig = plt.figure(figsize=(10, 8), dpi=150)
        limit = 0.55
        for i, (title, elev, azim) in enumerate(views, start=1):
            ax = fig.add_subplot(2, 2, i, projection="3d")
            ax.scatter(x, y, z, c=cols, s=1.2, linewidths=0, depthshade=False)
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_zlim(-limit, limit)
            ax.set_title(title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    def run(self, preprocess: PreprocessResult, output_dir: str | Path) -> InferenceResult:
        out_dir = Path(output_dir) / self.name
        out_dir.mkdir(parents=True, exist_ok=True)

        hyperparams = {
            "model_id": self.model_id,
            "mc_resolution": self.mc_resolution,
            "chunk_size": self.chunk_size,
            "device": self.device,
        }

        try:
            with track_resources() as mon:
                load_sec = self.load()

                img = Image.open(preprocess.rgb_on_bg_path).convert("RGB")
                t_inf0 = time.perf_counter()
                with torch.no_grad():
                    scene_codes = self._model([img], device=self.device)
                    meshes = self._model.extract_mesh(
                        scene_codes,
                        has_vertex_color=True,
                        resolution=self.mc_resolution,
                    )
                inference_sec = time.perf_counter() - t_inf0

                t_post0 = time.perf_counter()
                mesh: trimesh.Trimesh = meshes[0]

                # Normalize to unit bounding box [-0.5, 0.5]
                bounds = mesh.bounds
                center = (bounds[0] + bounds[1]) / 2.0
                mesh.apply_translation(-center)
                max_extent = float(np.max(mesh.extents))
                if max_extent > 1e-6:
                    mesh.apply_scale(1.0 / max_extent)

                glb_path = out_dir / "mesh.glb"
                obj_path = out_dir / "mesh.obj"
                preview_path = out_dir / "multiview_preview.png"

                mesh.export(str(glb_path))
                mesh.export(str(obj_path))
                if self.export_preview:
                    self._save_mesh_multiview(mesh, preview_path)
                post_sec = time.perf_counter() - t_post0

            output_files = {
                "mesh_glb": str(glb_path),
                "mesh_obj": str(obj_path),
            }
            if self.export_preview:
                output_files["multiview_preview_png"] = str(preview_path)

            return InferenceResult(
                pipeline_name=self.name,
                model_id=self.model_id,
                paradigm=self.paradigm,
                status="success",
                output_files=output_files,
                system_metrics=SystemMetrics(
                    device=self.device,
                    model_load_sec=round(load_sec, 4),
                    inference_sec=round(inference_sec, 4),
                    postprocess_sec=round(post_sec, 4),
                    total_sec=round(mon.elapsed_sec, 4),
                    peak_ram_mb=round(mon.peak_ram_mb, 2),
                    ram_delta_mb=round(mon.ram_delta_mb, 2),
                    peak_vram_mb=round(mon.peak_vram_mb, 2) if mon.peak_vram_mb is not None else None,
                ),
                geometry_stats=GeometryStats(
                    output_type="mesh",
                    num_vertices=int(len(mesh.vertices)),
                    num_faces=int(len(mesh.faces)),
                    is_watertight=bool(mesh.is_watertight),
                    bbox_extents=[round(float(v), 4) for v in mesh.extents],
                    primary_file_size_mb=file_size_mb(glb_path),
                ),
                hyperparameters=hyperparams,
            )

        except Exception as exc:
            return InferenceResult(
                pipeline_name=self.name,
                model_id=self.model_id,
                paradigm=self.paradigm,
                status="failed",
                hyperparameters=hyperparams,
                error_message=f"{type(exc).__name__}: {exc}",
            )
