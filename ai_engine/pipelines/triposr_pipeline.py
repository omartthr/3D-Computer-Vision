"""Feed-Forward Single-Image 3D Mesh Reconstruction adapter for TripoSR.

Includes an automatic scikit-image Marching Cubes shim when `torchmcubes`
cannot be compiled on a given CUDA/PyTorch combination, ensuring reliable
execution on Google Colab T4 GPUs as well as local machines.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
import time
import types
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


def _ensure_tsr_on_path(repo_dir: Optional[str | Path] = None) -> Optional[Path]:
    """Add TripoSR repository directory to sys.path if present in common locations."""
    candidates = []
    if repo_dir:
        candidates.append(Path(repo_dir))
    env_dir = os.environ.get("TRIPOSR_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            Path("third_party/TripoSR"),
            Path("/content/TripoSR"),
            Path.home() / "TripoSR",
        ]
    )
    for cand in candidates:
        if (cand / "tsr").is_dir():
            resolved = str(cand.resolve())
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
            return cand.resolve()
    return None


def _has_module(name: str) -> bool:
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except ValueError:
        return name in sys.modules


def _install_torchmcubes_shim_if_needed() -> str:
    """Register a scikit-image backed `torchmcubes` module if native torchmcubes is missing."""
    if _has_module("torchmcubes"):
        return "skimage_shim" if getattr(sys.modules.get("torchmcubes"), "_is_skimage_shim", False) else "torchmcubes"

    if not _has_module("skimage"):
        raise RuntimeError(
            "Marching Cubes kütüphanesi bulunamadı (torchmcubes veya scikit-image gerekli)."
        )

    from skimage.measure import marching_cubes as sk_marching_cubes

    shim = types.ModuleType("torchmcubes")
    shim.__spec__ = importlib.machinery.ModuleSpec("torchmcubes", loader=None)
    shim._is_skimage_shim = True  # type: ignore[attr-defined]

    def marching_cubes(vol: torch.Tensor, thresh: float):
        vol_np = vol.detach().float().cpu().numpy()
        verts, faces, _, _ = sk_marching_cubes(vol_np, level=float(thresh))
        # torchmcubes returns (x, y, z) = (axis 2, axis 1, axis 0), opposite of skimage's (axis 0, 1, 2)
        verts = np.ascontiguousarray(verts[:, ::-1], dtype=np.float32)
        faces = np.ascontiguousarray(faces[:, ::-1], dtype=np.int64)
        return torch.from_numpy(verts), torch.from_numpy(faces)

    shim.marching_cubes = marching_cubes  # type: ignore[attr-defined]
    sys.modules["torchmcubes"] = shim
    return "skimage_shim"


def remap_vit_state_dict_for_transformers_v5(
    state_dict: Dict[str, Any],
    target_keys: set[str],
) -> Dict[str, Any]:
    """Remap legacy transformers v4 ViT keys (encoder.layer.*) to v5 (layers.*) when needed."""
    replacements = [
        (".encoder.layer.", ".layers."),
        (".attention.attention.query.", ".attention.q_proj."),
        (".attention.attention.key.", ".attention.k_proj."),
        (".attention.attention.value.", ".attention.v_proj."),
        (".attention.output.dense.", ".attention.o_proj."),
        (".intermediate.dense.", ".mlp.fc1."),
        (".output.dense.", ".mlp.fc2."),
    ]
    remapped: Dict[str, Any] = {}
    for k, v in state_dict.items():
        if k in target_keys:
            remapped[k] = v
            continue
        new_k = k
        for old_sub, new_sub in replacements:
            if old_sub in new_k:
                new_k = new_k.replace(old_sub, new_sub)
        remapped[new_k if new_k in target_keys else k] = v
    return remapped


class TripoSRPipeline(BasePipeline):
    """Adapter for stabilityai/TripoSR (Feed-Forward LRM-based 3D Mesh generator)."""

    name = "triposr"
    paradigm = "Feed-Forward 3D Generation (Closed Mesh)"
    requires_gpu = False

    def __init__(
        self,
        model_id: str = "stabilityai/TripoSR",
        device: Optional[str] = None,
        mc_resolution: Optional[int] = None,
        chunk_size: Optional[int] = None,
        tsr_repo_dir: Optional[str | Path] = None,
        min_cpu_free_ram_gb: float = 3.5,
        allow_low_ram: bool = False,
        export_preview: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.mc_resolution = mc_resolution if mc_resolution is not None else (320 if self.device == "cuda" else 128)
        self.chunk_size = chunk_size if chunk_size is not None else (8192 if self.device == "cuda" else 2048)
        self.tsr_repo_dir = tsr_repo_dir
        self.min_cpu_free_ram_gb = min_cpu_free_ram_gb
        self.allow_low_ram = allow_low_ram
        self.export_preview = export_preview
        self._model = None
        self._mc_backend: str = "unknown"

    @classmethod
    def check_readiness(
        cls,
        device: Optional[str] = None,
        tsr_repo_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Inspect environment readiness for running TripoSR."""
        found_repo = _ensure_tsr_on_path(tsr_repo_dir)
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        vm = psutil.virtual_memory()
        has_tsr = _has_module("tsr")
        has_torchmcubes = _has_module("torchmcubes")
        has_skimage = _has_module("skimage")
        has_mcubes = _has_module("mcubes")

        return {
            "device": dev,
            "cuda_available": bool(torch.cuda.is_available()),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
            "tsr_repo_dir": str(found_repo) if found_repo else None,
            "has_tsr_package": has_tsr,
            "has_torchmcubes": has_torchmcubes,
            "has_skimage_fallback": has_skimage,
            "has_pymcubes_fallback": has_mcubes,
            "ready_for_inference": bool(has_tsr and (has_torchmcubes or has_skimage or has_mcubes)),
        }

    def load(self) -> float:
        if self._loaded and self._model is not None:
            return 0.0

        readiness = self.check_readiness(self.device, self.tsr_repo_dir)
        if not readiness["has_tsr_package"]:
            raise RuntimeError(
                "TripoSR ('tsr' paketi) bu ortamda kurulu değil. "
                "Kurulum için: TripoSR deposunu third_party/TripoSR veya /content/TripoSR altına klonlayın "
                "ya da Aşama 2 Colab GPU notebook'unu çalıştırın."
            )
        if self.device == "cpu" and not self.allow_low_ram:
            avail_gb = readiness["ram_available_gb"]
            if avail_gb < self.min_cpu_free_ram_gb:
                raise MemoryError(
                    f"CPU modunda TripoSR için yeterli boş RAM yok "
                    f"(Mevcut boş: {avail_gb:.2f} GB, minimum önerilen: {self.min_cpu_free_ram_gb:.2f} GB). "
                    "OOM riskini önlemek için Colab GPU (T4 16GB+) ortamında çalıştırın veya --allow-low-ram kullanın."
                )

        self._mc_backend = _install_torchmcubes_shim_if_needed()

        t0 = time.perf_counter()
        from huggingface_hub import hf_hub_download
        from omegaconf import OmegaConf
        from tsr.system import TSR

        try:
            self._model = TSR.from_pretrained(
                self.model_id,
                config_name="config.yaml",
                weight_name="model.ckpt",
            )
        except RuntimeError as exc:
            if "Missing key(s) in state_dict" not in str(exc):
                raise
            # Compatibility bridge for transformers v5 ViT key naming (layers.* / q_proj / mlp.fc1)
            cfg_path = hf_hub_download(repo_id=self.model_id, filename="config.yaml")
            ckpt_path = hf_hub_download(repo_id=self.model_id, filename="model.ckpt")
            cfg = OmegaConf.load(cfg_path)
            OmegaConf.resolve(cfg)
            model = TSR(cfg)
            raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            fixed_sd = remap_vit_state_dict_for_transformers_v5(raw_sd, set(model.state_dict().keys()))
            model.load_state_dict(fixed_sd, strict=True)
            self._model = model

        self._model.renderer.set_chunk_size(self.chunk_size)
        self._model.to(self.device)
        self._loaded = True
        return time.perf_counter() - t0

    def unload(self) -> None:
        self._model = None
        super().unload()

    @staticmethod
    def _save_mesh_multiview(mesh: trimesh.Trimesh, out_path: Path, max_points: int = 30000) -> None:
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
            ax.scatter(x, y, z, c=cols, s=1.4, linewidths=0, depthshade=False)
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

        hyperparams: Dict[str, Any] = {
            "model_id": self.model_id,
            "mc_resolution": self.mc_resolution,
            "chunk_size": self.chunk_size,
            "device": self.device,
        }

        try:
            with track_resources() as mon:
                load_sec = self.load()
                hyperparams["marching_cubes_backend"] = self._mc_backend

                img = Image.open(preprocess.rgb_on_bg_path).convert("RGB")
                t_inf0 = time.perf_counter()
                with torch.no_grad():
                    scene_codes = self._model([img], device=self.device)
                    try:
                        meshes = self._model.extract_mesh(
                            scene_codes,
                            has_vertex_color=True,
                            resolution=self.mc_resolution,
                        )
                    except TypeError:
                        # Older TripoSR signatures without has_vertex_color kwarg
                        meshes = self._model.extract_mesh(scene_codes, resolution=self.mc_resolution)
                if self.device == "cuda":
                    torch.cuda.synchronize()
                inference_sec = time.perf_counter() - t_inf0

                t_post0 = time.perf_counter()
                mesh: trimesh.Trimesh = meshes[0]

                # Convert TripoSR native Z-up (+X front) -> canonical OpenGL/Three.js Y-up (+Z front)
                rot_z_to_y = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0])
                rot_face_z = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [0.0, 1.0, 0.0])
                mesh.apply_transform(rot_face_z @ rot_z_to_y)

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
