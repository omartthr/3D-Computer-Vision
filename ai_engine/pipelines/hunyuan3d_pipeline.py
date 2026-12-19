"""3D Native Flow-Matching DiT + PBR Texture Paint adapter for Tencent Hunyuan3D-2.

Represents the 4th architectural paradigm in the project's cross-generational
comparison:
  1. Monocular Depth -> 2.5D Point Cloud (Depth Anything V2)
  2. Feed-Forward LRM 3D Mesh (TripoSR, 2024)
  3. Multi-View Diffusion -> FlexiCubes Mesh (Zero123++ + InstantMesh, 2024)
  4. 3D Native Flow-Matching DiT + Multi-View PBR Paint (Hunyuan3D-2, 2025+)

Designed with strict sequential VRAM hygiene: Shape DiT is explicitly unloaded
and CUDA cache cleared before loading the PBR Paint model, with an automatic
graceful fallback to the high-resolution untextured shape mesh if custom CUDA
rasterizers are missing or VRAM is constrained (e.g., 15 GB T4).
"""

from __future__ import annotations

import gc
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
import numpy as np
import torch
import trimesh
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai_engine.metrics import file_size_mb, track_resources
from ai_engine.pipelines.base import BasePipeline
from ai_engine.schemas import GeometryStats, InferenceResult, PreprocessResult, SystemMetrics


def _has_module(name: str) -> bool:
    """Safe module availability check resilient to synthetic/namespace modules."""
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ModuleNotFoundError):
        return False


def _ensure_hunyuan3d_on_path(repo_dir: Optional[str | Path] = None) -> Optional[Path]:
    """Add Hunyuan3D-2 repository root to sys.path if present in common locations."""
    candidates = []
    if repo_dir:
        candidates.append(Path(repo_dir))
    env_dir = os.environ.get("HUNYUAN3D_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            Path("third_party/Hunyuan3D-2"),
            Path("/content/Hunyuan3D-2"),
            Path.home() / "Hunyuan3D-2",
        ]
    )
    for cand in candidates:
        if cand and (cand / "hy3dgen").is_dir():
            resolved = str(cand.resolve())
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
            return cand.resolve()
    return None


def patch_hunyuan3d_multiview_utils(repo_dir: str | Path) -> bool:
    """Patch Hunyuan3D-2 multiview_utils.py to pass trust_remote_code=True for modern diffusers."""
    target = Path(repo_dir) / "hy3dgen" / "texgen" / "utils" / "multiview_utils.py"
    if not target.is_file():
        return False
    text = target.read_text(encoding="utf-8", errors="replace")
    if "trust_remote_code=True" in text:
        return False
    if "custom_pipeline=custom_pipeline_path" not in text:
        return False
    patched = text.replace(
        "custom_pipeline=custom_pipeline_path",
        "custom_pipeline=custom_pipeline_path, trust_remote_code=True",
    )
    target.write_text(patched, encoding="utf-8")
    return True


def _normalize_mesh_preserve_visual(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Center and scale mesh into unit cube [-0.5, 0.5] without disturbing UV maps or PBR materials."""
    bounds = mesh.bounds
    if bounds is not None and len(bounds) == 2:
        center = (bounds[0] + bounds[1]) * 0.5
        extents = bounds[1] - bounds[0]
        max_extent = float(np.max(extents))
        if max_extent > 1e-6:
            verts = (np.asarray(mesh.vertices, dtype=np.float64) - center) / max_extent
            mesh.vertices = verts
    return mesh


def _render_mesh_preview(mesh: trimesh.Trimesh, preview_path: Path, title: str) -> None:
    """Render a 4-angle preview PNG for comparison grids."""
    verts = np.asarray(mesh.vertices)
    colors = None
    if getattr(mesh, "visual", None) is not None:
        try:
            vc = mesh.visual.to_color().vertex_colors
            if vc is not None and len(vc) == len(verts):
                colors = np.asarray(vc[:, :3], dtype=np.float32) / 255.0
        except Exception:
            colors = None

    if len(verts) > 45_000:
        idx = np.linspace(0, len(verts) - 1, 45_000, dtype=int)
        verts = verts[idx]
        if colors is not None:
            colors = colors[idx]

    c_arg = colors if colors is not None else "#475569"
    views = [
        ("Ön Görünüm (0°)", 12, -90),
        ("Çapraz Yan (45°)", 18, -45),
        ("Üst Görünüm (90°)", 85, -90),
        ("Arka Görünüm (180° — Tam 3B)", 15, 90),
    ]
    fig = plt.figure(figsize=(10, 8), dpi=150)
    for i, (vtitle, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.scatter(verts[:, 0], verts[:, 2], verts[:, 1], c=c_arg, s=0.6, linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(vtitle, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        try:
            ax.set_box_aspect([1, 1, 1])
        except Exception:
            pass
    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(preview_path, bbox_inches="tight")
    plt.close(fig)


class Hunyuan3DPipeline(BasePipeline):
    """Tencent Hunyuan3D-2 (3D Native DiT Flow Matching + Multi-View PBR Paint)."""

    name = "hunyuan3d"
    paradigm = "3D Native Flow-Matching DiT + PBR Paint (Closed Mesh)"

    VARIANT_MAP = {
        "v2": ("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0"),
        "v2mini": ("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini"),
    }

    def __init__(
        self,
        device: Optional[str] = None,
        hunyuan3d_dir: Optional[str | Path] = None,
        variant: str = "v2",
        num_inference_steps: int = 30,
        octree_resolution: Optional[int] = None,
        enable_texture: bool = True,
        max_faces_for_paint: int = 40_000,
        seed: int = 42,
        export_preview: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.hunyuan3d_dir = hunyuan3d_dir
        self.variant = variant if variant in self.VARIANT_MAP else "v2"
        self.model_id, self.shape_subfolder = self.VARIANT_MAP[self.variant]
        self.paint_model_id = "tencent/Hunyuan3D-2"
        self.num_inference_steps = max(5, min(60, int(num_inference_steps)))
        self.octree_resolution = octree_resolution
        self.enable_texture = bool(enable_texture)
        self.max_faces_for_paint = max(10_000, min(100_000, int(max_faces_for_paint)))
        self.seed = int(seed)
        self.export_preview = bool(export_preview)

    @classmethod
    def check_readiness(cls, hunyuan3d_dir: Optional[str | Path] = None) -> Dict[str, Any]:
        """Inspect whether Hunyuan3D-2 repository, CUDA GPU, and PBR rasterizers are available."""
        repo = _ensure_hunyuan3d_on_path(hunyuan3d_dir)
        has_hy3dgen = _has_module("hy3dgen") or (repo is not None)
        has_cuda = bool(torch.cuda.is_available())
        has_custom_rasterizer = _has_module("custom_rasterizer")
        vram_gb = 0.0
        if has_cuda:
            try:
                vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            except Exception:
                vram_gb = 0.0

        return {
            "hy3dgen_available": has_hy3dgen,
            "hunyuan3d_repo_dir": str(repo) if repo else None,
            "cuda_available": has_cuda,
            "gpu_vram_gb": vram_gb,
            "custom_rasterizer_available": has_custom_rasterizer,
            "ready_for_inference": has_hy3dgen and has_cuda,
            "ready_for_texture_paint": has_hy3dgen and has_cuda and has_custom_rasterizer,
        }

    def load(self) -> None:
        # Shape and Paint pipelines are loaded and unloaded strictly sequentially inside run()
        # so total VRAM stays safely within L4 (22.5 GB) and T4 (15 GB) budgets.
        pass

    def unload(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _resolve_octree_resolution(self) -> int:
        if self.octree_resolution is not None:
            return max(128, min(384, int(self.octree_resolution)))
        if torch.cuda.is_available():
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if vram_gb >= 20.0:
                    return 384
            except Exception:
                pass
        return 256

    def run(self, preprocess: PreprocessResult, output_dir: str | Path) -> InferenceResult:
        out_dir = Path(output_dir) / self.name
        out_dir.mkdir(parents=True, exist_ok=True)
        readiness = self.check_readiness(self.hunyuan3d_dir)
        eff_octree = self._resolve_octree_resolution()

        hyperparams: Dict[str, Any] = {
            "variant": self.variant,
            "model_id": self.model_id,
            "shape_subfolder": self.shape_subfolder,
            "num_inference_steps": self.num_inference_steps,
            "octree_resolution": eff_octree,
            "enable_texture": self.enable_texture,
            "max_faces_for_paint": self.max_faces_for_paint,
            "seed": self.seed,
            "readiness": readiness,
        }

        if not readiness["cuda_available"]:
            return InferenceResult(
                pipeline_name=self.name,
                model_id=self.model_id,
                paradigm=self.paradigm,
                status="skipped",
                hyperparameters=hyperparams,
                error_message=(
                    "Hunyuan3D-2 CUDA GPU gerektirir (önerilen: Colab Pro L4 22.5 GB veya A100 40 GB; "
                    "T4 15 GB üzerinde hafif mod desteklenir). Yerel CPU ortamında güvenli biçimde atlandı."
                ),
            )

        if not readiness["hy3dgen_available"]:
            return InferenceResult(
                pipeline_name=self.name,
                model_id=self.model_id,
                paradigm=self.paradigm,
                status="skipped",
                hyperparameters=hyperparams,
                error_message=(
                    "Hunyuan3D-2 (hy3dgen) paketi bulunamadı. Colab'da "
                    "`git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git /content/Hunyuan3D-2` "
                    "ile kurun ve HUNYUAN3D_DIR=/content/Hunyuan3D-2 ayarlayın."
                ),
            )

        try:
            with track_resources() as mon:
                # --- Stage 1: Load & run 3D Native DiT Shape Generator ---
                t_load0 = time.perf_counter()
                from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

                try:
                    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                        self.model_id,
                        subfolder=self.shape_subfolder,
                    )
                except TypeError:
                    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(self.model_id)
                load_sec = time.perf_counter() - t_load0

                t_inf0 = time.perf_counter()
                rgba_img = Image.open(preprocess.rgba_path).convert("RGBA")
                gen = torch.Generator(device="cuda").manual_seed(self.seed)
                with torch.no_grad():
                    try:
                        shape_out = shape_pipe(
                            image=rgba_img,
                            num_inference_steps=self.num_inference_steps,
                            octree_resolution=eff_octree,
                            generator=gen,
                            output_type="trimesh",
                        )
                    except TypeError:
                        # Compatibility fallback if a repo version omits generator/output_type
                        shape_out = shape_pipe(
                            image=rgba_img,
                            num_inference_steps=self.num_inference_steps,
                            octree_resolution=eff_octree,
                        )
                mesh = shape_out[0] if isinstance(shape_out, (list, tuple)) else shape_out

                # Free Shape DiT VRAM immediately before optional face reduction & PBR painting
                del shape_pipe
                gc.collect()
                torch.cuda.empty_cache()

                # Clean floaters / degenerate faces and keep triangle budget paint-friendly
                try:
                    from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

                    mesh = FloaterRemover()(mesh)
                    mesh = DegenerateFaceRemover()(mesh)
                    if self.enable_texture and len(mesh.faces) > self.max_faces_for_paint:
                        mesh = FaceReducer()(mesh, max_facenum=self.max_faces_for_paint)
                except Exception:
                    pass

                # --- Stage 2: Multi-View PBR Texture Painting (with safe shape-only fallback) ---
                texture_status = "disabled"
                if self.enable_texture:
                    try:
                        repo_root = readiness.get("hunyuan3d_repo_dir")
                        if repo_root:
                            patch_hunyuan3d_multiview_utils(repo_root)
                        t_pload0 = time.perf_counter()
                        from hy3dgen.texgen import Hunyuan3DPaintPipeline

                        paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(self.paint_model_id)
                        load_sec += time.perf_counter() - t_pload0

                        with torch.no_grad():
                            painted = paint_pipe(mesh, image=rgba_img)
                        mesh = painted
                        texture_status = "pbr_painted"

                        del paint_pipe
                        gc.collect()
                        torch.cuda.empty_cache()
                    except Exception as tex_exc:
                        texture_status = "fallback_shape_only"
                        hyperparams["texture_fallback_reason"] = f"{type(tex_exc).__name__}: {tex_exc}"
                        gc.collect()
                        torch.cuda.empty_cache()

                hyperparams["texture_status"] = texture_status
                inference_sec = time.perf_counter() - t_inf0

                # --- Stage 3: Normalize & Export standardized GLB + OBJ + preview ---
                t_post0 = time.perf_counter()
                if isinstance(mesh, trimesh.Scene):
                    mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
                mesh = _normalize_mesh_preserve_visual(mesh)

                glb_path = out_dir / "mesh.glb"
                obj_path = out_dir / "mesh.obj"
                mesh.export(str(glb_path))
                mesh.export(str(obj_path))

                preview_path = out_dir / "preview.png"
                if self.export_preview:
                    _render_mesh_preview(
                        mesh,
                        preview_path,
                        f"Hunyuan3D-2 ({self.variant}, {texture_status}) — {len(mesh.vertices):,}V / {len(mesh.faces):,}F",
                    )
                post_sec = time.perf_counter() - t_post0

            output_files: Dict[str, str] = {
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
            self.unload()
            return InferenceResult(
                pipeline_name=self.name,
                model_id=self.model_id,
                paradigm=self.paradigm,
                status="failed",
                hyperparameters=hyperparams,
                error_message=f"{type(exc).__name__}: {exc}",
            )
