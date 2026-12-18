"""Multi-View Diffusion (Zero123++ v1.2 + InstantMesh) 3D Reconstruction pipeline.

Supports two execution modes on CUDA GPU (12-16GB+ VRAM, e.g. Google Colab T4/L4):
1. `instantmesh` (default): Runs TencentARC/InstantMesh (`run.py --no_rembg`) which
   generates 6 consistent multi-view images via Zero123++ v1.2 and reconstructs a
   closed, textured/vertex-colored 3D mesh via FlexiCubes LRM, then standardizes
   the output into unit-normalized `.glb` and `.obj` plus 4-view preview.
2. `multiview_only`: Runs `sudo-ai/zero123plus-v1.2` via HuggingFace `diffusers`
   directly to produce the 6-view consistent grid (useful when InstantMesh is not
   installed or for standalone multi-view inspection).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import threading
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


def _find_instantmesh_repo(repo_dir: Optional[str | Path] = None) -> Optional[Path]:
    """Locate TencentARC/InstantMesh checkout in explicit or standard Colab paths."""
    candidates = []
    if repo_dir:
        candidates.append(Path(repo_dir))
    env_dir = os.environ.get("INSTANTMESH_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            Path("third_party/InstantMesh"),
            Path("/content/InstantMesh"),
            Path.home() / "InstantMesh",
        ]
    )
    for cand in candidates:
        if (cand / "run.py").is_file() and (cand / "configs").is_dir():
            return cand.resolve()
    return None


def _query_nvidia_smi_vram_mb() -> Optional[float]:
    """Query current GPU memory usage in MB via nvidia-smi (captures subprocess VRAM)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        vals = [float(line.strip()) for line in out.strip().splitlines() if line.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


class _SubprocessVRAMMonitor:
    """Polls nvidia-smi while an external GPU subprocess (InstantMesh run.py) executes."""

    def __init__(self, poll_sec: float = 0.25) -> None:
        self._poll_sec = poll_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_vram_mb: Optional[float] = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = _query_nvidia_smi_vram_mb()
            if v is not None and (self.peak_vram_mb is None or v > self.peak_vram_mb):
                self.peak_vram_mb = v
            time.sleep(self._poll_sec)

    def __enter__(self) -> "_SubprocessVRAMMonitor":
        self.peak_vram_mb = _query_nvidia_smi_vram_mb()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def patch_instantmesh_run_py(run_py_path: Path) -> bool:
    """Apply idempotent patches to InstantMesh/run.py for modern diffusers & transformers v5."""
    import re

    if not run_py_path.is_file():
        return False
    src = run_py_path.read_text(encoding="utf-8")
    changed = False

    # 0) Inject transformers v5 compatibility shim for InstantMesh's dino.py (removed prune helpers)
    shim_marker = "# [ai_engine_transformers_v5_shim]"
    if shim_marker not in src:
        shim_header = (
            f"{shim_marker}\n"
            "import transformers.pytorch_utils as _tf_pu\n"
            "if not hasattr(_tf_pu, 'find_pruneable_heads_and_indices'):\n"
            "    def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):\n"
            "        import torch as _t\n"
            "        mask = _t.ones(n_heads, head_size)\n"
            "        heads = set(heads) - already_pruned_heads\n"
            "        for h in heads:\n"
            "            h = h - sum(1 if ah < h else 0 for ah in already_pruned_heads)\n"
            "            mask[h] = 0\n"
            "        index = _t.arange(len(mask.view(-1)))[mask.view(-1).contiguous().eq(1)].long()\n"
            "        return heads, index\n"
            "    _tf_pu.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices\n"
            "if not hasattr(_tf_pu, 'prune_linear_layer'):\n"
            "    def _prune_linear_layer(layer, index, dim=0):\n"
            "        import torch as _t\n"
            "        index = index.to(layer.weight.device)\n"
            "        W = layer.weight.index_select(dim, index).clone().detach()\n"
            "        b = None if layer.bias is None else (layer.bias.clone().detach() if dim == 1 else layer.bias[index].clone().detach())\n"
            "        new_size = list(layer.weight.size())\n"
            "        new_size[dim] = len(index)\n"
            "        new_layer = _t.nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(layer.weight.device)\n"
            "        new_layer.weight.requires_grad = False\n"
            "        new_layer.weight.copy_(W.contiguous())\n"
            "        new_layer.weight.requires_grad = True\n"
            "        if b is not None:\n"
            "            new_layer.bias.requires_grad = False\n"
            "            new_layer.bias.copy_(b.contiguous())\n"
            "            new_layer.bias.requires_grad = True\n"
            "        return new_layer\n"
            "    _tf_pu.prune_linear_layer = _prune_linear_layer\n"
            "\n"
        )
        src = shim_header + src
        changed = True

    # 1) Add trust_remote_code=True to DiffusionPipeline.from_pretrained(..., custom_pipeline="zero123plus", ...)
    if 'custom_pipeline="zero123plus"' in src and "trust_remote_code=True" not in src:
        src = src.replace(
            'custom_pipeline="zero123plus",',
            'custom_pipeline="zero123plus", trust_remote_code=True,',
        )
        changed = True
    elif "custom_pipeline='zero123plus'" in src and "trust_remote_code=True" not in src:
        src = src.replace(
            "custom_pipeline='zero123plus',",
            "custom_pipeline='zero123plus', trust_remote_code=True,",
        )
        changed = True

    # 2) Inject indentation-safe ViT v4->v5 state_dict remapper before model.load_state_dict(state_dict, strict=True)
    helper_marker = "# [ai_engine_vit_v5_patch]"
    if "model.load_state_dict(state_dict, strict=True)" in src and helper_marker not in src:
        def _repl(match: re.Match[str]) -> str:
            ind = match.group(1)
            lines = [
                f"{ind}{helper_marker}",
                f"{ind}_target_k = set(model.state_dict().keys())",
                f"{ind}_vit_rep = [('.encoder.layer.', '.layers.'), ('.attention.attention.query.', '.attention.q_proj.'), "
                "('.attention.attention.key.', '.attention.k_proj.'), ('.attention.attention.value.', '.attention.v_proj.'), "
                "('.attention.output.dense.', '.attention.o_proj.'), ('.intermediate.dense.', '.mlp.fc1.'), "
                "('.output.dense.', '.mlp.fc2.')]",
                f"{ind}_fixed_sd = {{}}",
                f"{ind}for _k, _v in state_dict.items():",
                f"{ind}    if _k in _target_k:",
                f"{ind}        _fixed_sd[_k] = _v",
                f"{ind}    else:",
                f"{ind}        _nk = _k",
                f"{ind}        for _a, _b in _vit_rep:",
                f"{ind}            if _a in _nk:",
                f"{ind}                _nk = _nk.replace(_a, _b)",
                f"{ind}        _fixed_sd[_nk if _nk in _target_k else _k] = _v",
                f"{ind}state_dict = _fixed_sd",
                f"{ind}model.load_state_dict(state_dict, strict=True)",
            ]
            return "\n".join(lines)

        new_src, count = re.subn(
            r"^([ \t]*)model\.load_state_dict\(state_dict,\s*strict=True\)",
            _repl,
            src,
            count=1,
            flags=re.MULTILINE,
        )
        if count > 0:
            src = new_src
            changed = True

    if changed:
        run_py_path.write_text(src, encoding="utf-8")
    return changed


def patch_instantmesh_synthesizer_mesh_py(synth_py_path: Path, chunk_size: int = 100_000) -> bool:
    """Chunk FlexiCubes grid_features lookup in synthesizer_mesh.py to avoid 15GB OOM on T4 GPUs.

    Mathematically identical to the unchunked index_select + net_weight call, while reducing
    peak temporary VRAM from ~15.0 GiB down to <0.8 GiB for instant-mesh-large.
    """
    import re

    if not synth_py_path.is_file():
        return False
    src = synth_py_path.read_text(encoding="utf-8")
    marker = "# [ai_engine_flexicubes_chunk_patch]"
    if marker in src:
        return False

    pattern = re.compile(
        r"^([ \t]*)grid_features\s*=\s*torch\.index_select\(\s*input=sampled_features,\s*index=flexicubes_indices\.reshape\(-1\),\s*dim=1\s*\)\s*\n"
        r"[ \t]*grid_features\s*=\s*grid_features\.reshape\([\s\S]*?\)\s*\n"
        r"[ \t]*weight\s*=\s*self\.net_weight\(grid_features\)\s*\*\s*0\.1",
        flags=re.MULTILINE,
    )

    def _repl(match: re.Match[str]) -> str:
        ind = match.group(1)
        lines = [
            f"{ind}{marker}",
            f"{ind}_w_chunks = []",
            f"{ind}_n_cubes = flexicubes_indices.shape[0]",
            f"{ind}_chunk = {int(chunk_size)}",
            f"{ind}for _s in range(0, _n_cubes, _chunk):",
            f"{ind}    _idx = flexicubes_indices[_s : _s + _chunk]",
            f"{ind}    _gf = torch.index_select(input=sampled_features, index=_idx.reshape(-1), dim=1)",
            f"{ind}    _gf = _gf.reshape(sampled_features.shape[0], _idx.shape[0], _idx.shape[1] * sampled_features.shape[-1])",
            f"{ind}    _w_chunks.append(self.net_weight(_gf) * 0.1)",
            f"{ind}    del _gf",
            f"{ind}weight = torch.cat(_w_chunks, dim=1)",
        ]
        return "\n".join(lines)

    new_src, count = pattern.subn(_repl, src, count=1)
    if count > 0:
        synth_py_path.write_text(new_src, encoding="utf-8")
        return True
    return False


class Zero123Pipeline(BasePipeline):
    """Multi-View Diffusion (Zero123++ v1.2) + InstantMesh 3D Mesh reconstruction pipeline."""

    name = "zero123_instantmesh"
    paradigm = "Multi-View Diffusion -> 3D Mesh (Closed Mesh)"
    requires_gpu = True

    def __init__(
        self,
        model_id: str = "sudo-ai/zero123plus-v1.2 + TencentARC/InstantMesh",
        device: Optional[str] = None,
        instantmesh_dir: Optional[str | Path] = None,
        config_name: str = "instant-mesh-large.yaml",
        diffusion_steps: int = 75,
        guidance_scale: float = 4.0,
        export_texmap: bool = True,
        seed: int = 42,
        mode: str = "auto",  # "auto" | "instantmesh" | "multiview_only"
        export_preview: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.instantmesh_dir = instantmesh_dir
        self.config_name = config_name
        self.diffusion_steps = diffusion_steps
        self.guidance_scale = guidance_scale
        self.export_texmap = export_texmap
        self.seed = seed
        self.mode = mode
        self.export_preview = export_preview
        self._diffusers_pipe = None

    @classmethod
    def check_readiness(
        cls,
        instantmesh_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Inspect CUDA GPU, InstantMesh repository, and diffusers readiness."""
        cuda_ok = bool(torch.cuda.is_available())
        vram_gb = None
        gpu_name = None
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            gpu_name = props.name

        repo = _find_instantmesh_repo(instantmesh_dir)
        has_diffusers = importlib.util.find_spec("diffusers") is not None
        has_nvdiffrast = importlib.util.find_spec("nvdiffrast") is not None

        return {
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "gpu_vram_gb": vram_gb,
            "instantmesh_repo_dir": str(repo) if repo else None,
            "has_diffusers": has_diffusers,
            "has_nvdiffrast": has_nvdiffrast,
            "ready_for_instantmesh": bool(cuda_ok and repo is not None and has_diffusers),
            "ready_for_multiview_only": bool(cuda_ok and has_diffusers),
        }

    def load(self) -> float:
        if self.device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                "Zero123++ (+ InstantMesh) CUDA GPU (12-16GB+ VRAM) gerektirir; "
                "yerel CPU ortamında çalıştırılamaz."
            )
        return 0.0

    def unload(self) -> None:
        self._diffusers_pipe = None
        super().unload()

    @staticmethod
    def _save_mesh_multiview(mesh: trimesh.Trimesh, out_path: Path, max_points: int = 30000) -> None:
        """Sample surface vertices/faces with colors and render 4 canonical viewpoints."""
        try:
            pts, face_idx = trimesh.sample.sample_surface(mesh, count=min(max_points, max(5000, len(mesh.faces) * 2)))
            if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None and len(mesh.visual.vertex_colors) == len(mesh.vertices):
                v_cols = np.asarray(mesh.visual.vertex_colors)[:, :3] / 255.0
                # Map sampled face centroid color from first vertex of each sampled face
                cols = v_cols[mesh.faces[face_idx, 0]]
            elif hasattr(mesh.visual, "to_color"):
                vc = mesh.visual.to_color()
                if hasattr(vc, "vertex_colors") and vc.vertex_colors is not None and len(vc.vertex_colors) == len(mesh.vertices):
                    v_cols = np.asarray(vc.vertex_colors)[:, :3] / 255.0
                    cols = v_cols[mesh.faces[face_idx, 0]]
                else:
                    cols = np.full((len(pts), 3), 0.65)
            else:
                cols = np.full((len(pts), 3), 0.65)
        except Exception:
            pts = np.asarray(mesh.vertices)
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

    def _run_instantmesh_subprocess(
        self,
        repo: Path,
        preprocess: PreprocessResult,
        out_dir: Path,
        hyperparams: Dict[str, Any],
    ) -> InferenceResult:
        """Execute InstantMesh run.py cleanly in an isolated GPU process (optimal for 15GB T4 VRAM)."""
        raw_out = out_dir / "instantmesh_raw"
        raw_out.mkdir(parents=True, exist_ok=True)

        cfg_path = repo / "configs" / self.config_name
        if not cfg_path.exists():
            # Graceful fallback to instant-mesh-base.yaml if large config is missing
            alt = repo / "configs" / "instant-mesh-base.yaml"
            if alt.exists():
                cfg_path = alt
                hyperparams["config_name"] = alt.name
            else:
                raise FileNotFoundError(f"InstantMesh config dosyası bulunamadı: {cfg_path}")

        input_rgba = Path(preprocess.rgba_path).resolve()
        cmd = [
            sys.executable,
            str(repo / "run.py"),
            str(cfg_path),
            str(input_rgba),
            "--output_path",
            str(raw_out.resolve()),
            "--diffusion_steps",
            str(self.diffusion_steps),
            "--seed",
            str(self.seed),
            "--no_rembg",
        ]
        if self.export_texmap:
            cmd.append("--export_texmap")

        # Patch InstantMesh for modern diffusers, transformers v5, and 15GB T4 FlexiCubes VRAM
        patch_instantmesh_run_py(repo / "run.py")
        patch_instantmesh_synthesizer_mesh_py(repo / "src" / "models" / "renderer" / "synthesizer_mesh.py")

        # Free any cached CUDA tensors in parent process before spawning InstantMesh
        torch.cuda.empty_cache()

        sub_env = os.environ.copy()
        sub_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        sub_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        t0 = time.perf_counter()
        with track_resources() as mon, _SubprocessVRAMMonitor() as vram_mon:
            proc = subprocess.run(
                cmd,
                cwd=str(repo),
                env=sub_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            inference_sec = time.perf_counter() - t0

            log_path = out_dir / "instantmesh_run.log"
            log_path.write_text(proc.stdout or "", encoding="utf-8", errors="replace")

            if proc.returncode != 0 and self.export_texmap:
                # Safe fallback: retry without --export_texmap if UV baking fails in a given environment
                fallback_cmd = [c for c in cmd if c != "--export_texmap"]
                proc = subprocess.run(
                    fallback_cmd,
                    cwd=str(repo),
                    env=sub_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
                hyperparams["export_texmap_fallback"] = True
                log_path.write_text(
                    (log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else "")
                    + "\n--- RETRY WITHOUT --export_texmap ---\n"
                    + (proc.stdout or ""),
                    encoding="utf-8",
                    errors="replace",
                )

            if proc.returncode != 0:
                tail = "\n".join((proc.stdout or "").splitlines()[-25:])
                raise RuntimeError(
                    f"InstantMesh run.py exit code {proc.returncode}. Son log satırları:\n{tail}"
                )

            t_post0 = time.perf_counter()
            obj_candidates = sorted(raw_out.rglob("*.obj"))
            if not obj_candidates:
                raise FileNotFoundError(f"InstantMesh çıktısında .obj dosyası bulunamadı ({raw_out}).")
            src_obj = obj_candidates[0]

            # Copy generated UV texture PNG if --export_texmap produced one
            tex_candidates = [p for p in sorted(src_obj.parent.glob("*.png"))]
            tex_dst = out_dir / "texture.png"
            has_tex = False
            if tex_candidates:
                shutil.copy2(tex_candidates[0], tex_dst)
                has_tex = True

            # Copy generated 6-view Zero123++ grid if produced
            mv_candidates = [p for p in sorted(raw_out.rglob("*.png")) if "images" in p.parts]
            mv_grid_dst = out_dir / "zero123_multiview_grid.png"
            has_mv_grid = False
            if mv_candidates:
                shutil.copy2(mv_candidates[0], mv_grid_dst)
                has_mv_grid = True

            # Load reconstructed mesh (preserving UV texture + material when available)
            loaded = trimesh.load(str(src_obj), force="mesh", process=False)
            if isinstance(loaded, trimesh.Scene):
                mesh = trimesh.util.concatenate(tuple(loaded.geometry.values()))
            else:
                mesh = loaded

            # Convert InstantMesh native Z-up coordinates -> canonical OpenGL/Three.js Y-up
            rot_z_to_y = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
            mesh.apply_transform(rot_z_to_y)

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
            "run_log": str(log_path),
        }
        if has_tex:
            output_files["texture_png"] = str(tex_dst)
        if has_mv_grid:
            output_files["multiview_grid_png"] = str(mv_grid_dst)
        if self.export_preview:
            output_files["multiview_preview_png"] = str(preview_path)

        return InferenceResult(
            pipeline_name=self.name,
            model_id=self.model_id,
            paradigm=self.paradigm,
            status="success",
            output_files=output_files,
            system_metrics=SystemMetrics(
                device="cuda",
                model_load_sec=0.0,  # Included in subprocess wall time
                inference_sec=round(inference_sec, 4),
                postprocess_sec=round(post_sec, 4),
                total_sec=round(mon.elapsed_sec, 4),
                peak_ram_mb=round(mon.peak_ram_mb, 2),
                ram_delta_mb=round(mon.ram_delta_mb, 2),
                peak_vram_mb=round(vram_mon.peak_vram_mb, 2) if vram_mon.peak_vram_mb is not None else None,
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

    def _run_multiview_only(
        self,
        preprocess: PreprocessResult,
        out_dir: Path,
        hyperparams: Dict[str, Any],
    ) -> InferenceResult:
        """Fallback: run sudo-ai/zero123plus-v1.2 directly to synthesize 6 consistent novel views."""
        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

        with track_resources() as mon:
            t_load0 = time.perf_counter()
            pipe = DiffusionPipeline.from_pretrained(
                "sudo-ai/zero123plus-v1.2",
                custom_pipeline="zero123plus",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            ).to("cuda")
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
                pipe.scheduler.config,
                timestep_spacing="trailing",
            )
            load_sec = time.perf_counter() - t_load0

            img = Image.open(preprocess.rgb_on_bg_path).convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
            gen = torch.Generator(device="cuda").manual_seed(self.seed)

            t_inf0 = time.perf_counter()
            with torch.inference_mode():
                mv_grid = pipe(
                    img,
                    num_inference_steps=self.diffusion_steps,
                    guidance_scale=self.guidance_scale,
                    generator=gen,
                ).images[0]
            torch.cuda.synchronize()
            inference_sec = time.perf_counter() - t_inf0

            t_post0 = time.perf_counter()
            grid_path = out_dir / "zero123_multiview_grid.png"
            mv_grid.save(grid_path)
            post_sec = time.perf_counter() - t_post0

            del pipe
            torch.cuda.empty_cache()

        return InferenceResult(
            pipeline_name=self.name,
            model_id="sudo-ai/zero123plus-v1.2 (multiview_only)",
            paradigm="Multi-View Diffusion (6-View Synthesis Only)",
            status="success",
            output_files={"multiview_grid_png": str(grid_path)},
            system_metrics=SystemMetrics(
                device="cuda",
                model_load_sec=round(load_sec, 4),
                inference_sec=round(inference_sec, 4),
                postprocess_sec=round(post_sec, 4),
                total_sec=round(mon.elapsed_sec, 4),
                peak_ram_mb=round(mon.peak_ram_mb, 2),
                ram_delta_mb=round(mon.ram_delta_mb, 2),
                peak_vram_mb=round(mon.peak_vram_mb, 2) if mon.peak_vram_mb is not None else None,
            ),
            geometry_stats=GeometryStats(
                output_type="multiview_images",
                primary_file_size_mb=file_size_mb(grid_path),
            ),
            hyperparameters=hyperparams,
        )

    def run(self, preprocess: PreprocessResult, output_dir: str | Path) -> InferenceResult:
        out_dir = Path(output_dir) / self.name
        out_dir.mkdir(parents=True, exist_ok=True)

        hyperparams: Dict[str, Any] = {
            "model_id": self.model_id,
            "config_name": self.config_name,
            "diffusion_steps": self.diffusion_steps,
            "guidance_scale": self.guidance_scale,
            "export_texmap": self.export_texmap,
            "seed": self.seed,
            "mode": self.mode,
            "requires_gpu": True,
        }

        if self.device != "cuda" or not torch.cuda.is_available():
            return InferenceResult(
                pipeline_name=self.name,
                model_id=self.model_id,
                paradigm=self.paradigm,
                status="skipped",
                hyperparameters=hyperparams,
                error_message=(
                    "Zero123++ (+ InstantMesh) CUDA GPU (12-16GB+ VRAM) gerektirir; "
                    "yerel CPU ortamında atlandı (Aşama 2 — Google Colab T4/L4 hedefi)."
                ),
            )

        try:
            repo = _find_instantmesh_repo(self.instantmesh_dir)
            effective_mode = self.mode
            if effective_mode == "auto":
                effective_mode = "instantmesh" if repo is not None else "multiview_only"
            hyperparams["effective_mode"] = effective_mode

            if effective_mode == "instantmesh":
                if repo is None:
                    raise RuntimeError(
                        "InstantMesh deposu bulunamadı. Lütfen third_party/InstantMesh veya "
                        "/content/InstantMesh dizinine klonlayın."
                    )
                return self._run_instantmesh_subprocess(repo, preprocess, out_dir, hyperparams)

            return self._run_multiview_only(preprocess, out_dir, hyperparams)

        except Exception as exc:
            return InferenceResult(
                pipeline_name=self.name,
                model_id=self.model_id,
                paradigm=self.paradigm,
                status="failed",
                hyperparameters=hyperparams,
                error_message=f"{type(exc).__name__}: {exc}",
            )
