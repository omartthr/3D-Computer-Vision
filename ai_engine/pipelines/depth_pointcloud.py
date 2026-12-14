"""Monocular Depth Estimation (Depth Anything V2) -> RGB-D 3D Point Cloud pipeline.

Supports Open3D natively when available (e.g. Linux / Colab) and automatically
falls back to a mathematically equivalent SciPy cKDTree + NumPy + binary PLY
backend when Open3D native DLLs are unavailable (e.g. Windows Smart App Control).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai_engine.metrics import file_size_mb, track_resources
from ai_engine.pipelines.base import BasePipeline
from ai_engine.schemas import GeometryStats, InferenceResult, PreprocessResult, SystemMetrics


def _try_import_open3d():
    try:
        import open3d as o3d

        return o3d
    except Exception:
        return None


def _write_binary_ply(
    path: Path,
    points: np.ndarray,
    colors_float01: np.ndarray,
    normals: Optional[np.ndarray] = None,
) -> None:
    """Write standard little-endian binary PLY compatible with Three.js PLYLoader, Open3D, and Trimesh."""
    n = int(points.shape[0])
    pts = np.asarray(points, dtype="<f4")
    rgb = np.clip(np.round(np.asarray(colors_float01) * 255.0), 0, 255).astype(np.uint8)

    if normals is not None and len(normals) == n:
        nrm = np.asarray(normals, dtype="<f4")
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float nx\n"
            "property float ny\n"
            "property float nz\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")
        dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("nx", "<f4"),
                ("ny", "<f4"),
                ("nz", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ]
        )
        structured = np.empty(n, dtype=dtype)
        structured["x"], structured["y"], structured["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        structured["nx"], structured["ny"], structured["nz"] = nrm[:, 0], nrm[:, 1], nrm[:, 2]
        structured["red"], structured["green"], structured["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    else:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")
        dtype = np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
        )
        structured = np.empty(n, dtype=dtype)
        structured["x"], structured["y"], structured["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        structured["red"], structured["green"], structured["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    with open(path, "wb") as f:
        f.write(header)
        structured.tofile(f)


def _compute_grid_normals(x_grid: np.ndarray, y_grid: np.ndarray, z_grid: np.ndarray) -> np.ndarray:
    """Compute smooth unit surface normals from structured 3D coordinate grids, oriented toward +Z camera."""
    xyz = np.stack([x_grid, y_grid, z_grid], axis=-1)  # (H, W, 3)
    du = np.gradient(xyz, axis=1)
    dv = np.gradient(xyz, axis=0)
    # Cross product oriented toward +Z (camera looks along -Z)
    nrm = np.cross(dv, du)
    norms = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.divide(nrm, np.maximum(norms, 1e-8))
    # Ensure normals point toward viewer (+Z)
    flip = nrm[:, :, 2] < 0
    nrm[flip] *= -1.0
    return nrm


def _statistical_outlier_removal_scipy(
    points: np.ndarray,
    nb_neighbors: int,
    std_ratio: float,
) -> np.ndarray:
    """Exact Statistical Outlier Removal (SOR) via SciPy cKDTree returning boolean inlier mask."""
    n = points.shape[0]
    if nb_neighbors <= 0 or n <= nb_neighbors:
        return np.ones(n, dtype=bool)
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=nb_neighbors + 1, workers=-1)
    mean_dists = dists[:, 1:].mean(axis=1)
    global_mean = float(mean_dists.mean())
    global_std = float(mean_dists.std())
    threshold = global_mean + std_ratio * global_std
    return mean_dists <= threshold


def _voxel_downsample_numpy(
    points: np.ndarray,
    colors: np.ndarray,
    normals: Optional[np.ndarray],
    voxel_size: float,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Centroid voxel grid downsampling in pure NumPy."""
    vox_idx = np.floor(points / voxel_size).astype(np.int64)
    _, inverse, counts = np.unique(vox_idx, axis=0, return_inverse=True, return_counts=True)
    m = len(counts)
    out_pts = np.zeros((m, 3), dtype=np.float64)
    out_cols = np.zeros((m, 3), dtype=np.float64)
    np.add.at(out_pts, inverse, points)
    np.add.at(out_cols, inverse, colors)
    out_pts /= counts[:, None]
    out_cols /= counts[:, None]

    out_nrm = None
    if normals is not None:
        out_nrm = np.zeros((m, 3), dtype=np.float64)
        np.add.at(out_nrm, inverse, normals)
        lens = np.linalg.norm(out_nrm, axis=1, keepdims=True)
        out_nrm = np.divide(out_nrm, np.maximum(lens, 1e-8))
    return out_pts, out_cols, out_nrm


class DepthPointCloudPipeline(BasePipeline):
    """Estimates monocular relative depth and back-projects foreground pixels to 3D point cloud."""

    name = "depth_pointcloud"
    paradigm = "Monocular Depth -> Point Cloud (2.5D)"
    requires_gpu = False

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: Optional[str] = None,
        fov_deg: float = 50.0,
        z_near: float = 1.0,
        z_far: float = 1.8,
        use_context_rgb: bool = True,
        depth_percentile_clip: tuple[float, float] = (2.0, 98.0),
        sor_nb_neighbors: int = 20,
        sor_std_ratio: float = 2.0,
        voxel_downsample: Optional[float] = None,
        export_preview: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.fov_deg = fov_deg
        self.z_near = z_near
        self.z_far = z_far
        self.use_context_rgb = use_context_rgb
        self.depth_percentile_clip = depth_percentile_clip
        self.sor_nb_neighbors = sor_nb_neighbors
        self.sor_std_ratio = sor_std_ratio
        self.voxel_downsample = voxel_downsample
        self.export_preview = export_preview

        self._processor = None
        self._model = None

    def load(self) -> float:
        if self._loaded and self._model is not None:
            return 0.0
        t0 = time.perf_counter()
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self._model.to(self.device)
        self._model.eval()
        self._loaded = True
        return time.perf_counter() - t0

    def unload(self) -> None:
        self._processor = None
        self._model = None
        super().unload()

    @staticmethod
    def _save_depth_colormap(depth_raw: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
        """Save masked and full depth maps side-by-side with Inferno colormap."""
        valid = depth_raw[mask]
        if valid.size == 0:
            vmin, vmax = float(depth_raw.min()), float(depth_raw.max())
        else:
            vmin, vmax = float(np.percentile(valid, 2)), float(np.percentile(valid, 98))
        norm = np.clip((depth_raw - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
        colored = (plt.get_cmap("inferno")(norm)[:, :, :3] * 255).astype(np.uint8)
        masked_colored = colored.copy()
        masked_colored[~mask] = 20

        fig, axes = plt.subplots(1, 2, figsize=(8, 4), dpi=150)
        axes[0].imshow(colored)
        axes[0].set_title("Tam Sahne Derinlik Haritası")
        axes[0].axis("off")
        axes[1].imshow(masked_colored)
        axes[1].set_title("Maskelenmiş Nesne Derinliği")
        axes[1].axis("off")
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def _save_multiview_preview(
        pts: np.ndarray,
        cols: np.ndarray,
        out_path: Path,
        max_points: int = 25000,
    ) -> None:
        """Render 4 canonical viewpoints (front, 45deg side, top, rear) using matplotlib."""
        if pts.shape[0] == 0:
            return

        if pts.shape[0] > max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(pts.shape[0], size=max_points, replace=False)
            pts = pts[idx]
            cols = cols[idx]

        # Map OpenGL-like (X right, Y up, Z front) -> matplotlib (X right, Y depth, Z up)
        x, y, z = pts[:, 0], -pts[:, 2], pts[:, 1]

        views = [
            ("Ön Görünüm (0°)", 10, -90),
            ("Çapraz Yan (45°)", 15, -45),
            ("Üst Görünüm (90°)", 85, -90),
            ("Arka Görünüm (180° — 2.5B Kısıtı)", 10, 90),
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

        o3d = _try_import_open3d()
        geometry_backend = "open3d" if o3d is not None else "scipy_numpy_fallback"

        hyperparams = {
            "model_id": self.model_id,
            "geometry_backend": geometry_backend,
            "fov_deg": self.fov_deg,
            "z_near": self.z_near,
            "z_far": self.z_far,
            "use_context_rgb": self.use_context_rgb,
            "depth_percentile_clip": list(self.depth_percentile_clip),
            "sor_nb_neighbors": self.sor_nb_neighbors,
            "sor_std_ratio": self.sor_std_ratio,
            "voxel_downsample": self.voxel_downsample,
        }

        try:
            with track_resources() as mon:
                load_sec = self.load()

                depth_input_path = preprocess.context_rgb_path if self.use_context_rgb else preprocess.rgb_on_bg_path
                depth_pil = Image.open(depth_input_path).convert("RGB")
                color_pil = Image.open(preprocess.rgba_path).convert("RGB")
                mask_np = np.array(Image.open(preprocess.mask_path).convert("L")) > 127

                h, w = mask_np.shape
                color_np = np.array(color_pil, dtype=np.float32) / 255.0

                # 1) Monocular depth estimation
                t_inf0 = time.perf_counter()
                inputs = self._processor(images=depth_pil, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    outputs = self._model(**inputs)
                    pred_depth = outputs.predicted_depth

                pred_depth = (
                    torch.nn.functional.interpolate(
                        pred_depth.unsqueeze(1),
                        size=(h, w),
                        mode="bicubic",
                        align_corners=False,
                    )
                    .squeeze()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                inference_sec = time.perf_counter() - t_inf0

                # 2) Back-projection & point cloud filtering
                t_post0 = time.perf_counter()
                valid_vals = pred_depth[mask_np]
                if valid_vals.size == 0:
                    raise ValueError("Maskelenmiş alanda geçerli derinlik pikseli bulunamadı.")

                p_low, p_high = self.depth_percentile_clip
                d_min = float(np.percentile(valid_vals, p_low))
                d_max = float(np.percentile(valid_vals, p_high))
                # Depth Anything V2 relative models output inverse depth (higher = closer)
                d_norm = np.clip((pred_depth - d_min) / max(1e-6, d_max - d_min), 0.0, 1.0)

                # Projectively consistent inverse-disparity to camera Z mapping
                z_map = (self.z_near * self.z_far) / (self.z_near + d_norm * (self.z_far - self.z_near))

                # Pinhole camera intrinsics
                fx = fy = (w / 2.0) / math.tan(math.radians(self.fov_deg) / 2.0)
                cx, cy = w / 2.0, h / 2.0

                u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                x_grid = (u_grid - cx) * z_map / fx
                y_grid = -(v_grid - cy) * z_map / fy  # +Y up
                z_3d_grid = -z_map  # faces +Z toward viewer (OpenGL / Three.js convention)

                normals_grid = _compute_grid_normals(x_grid, y_grid, z_3d_grid)

                points = np.stack([x_grid[mask_np], y_grid[mask_np], z_3d_grid[mask_np]], axis=-1).astype(np.float64)
                colors = color_np[mask_np].astype(np.float64)
                normals = normals_grid[mask_np].astype(np.float64)

                # Center and normalize into unit cube [-0.5, 0.5]
                center = (points.max(axis=0) + points.min(axis=0)) / 2.0
                points = points - center
                max_extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
                if max_extent > 1e-6:
                    points = points / max_extent

                num_before = int(points.shape[0])
                ply_path = out_dir / "pointcloud.ply"
                depth_npy_path = out_dir / "depth_raw.npy"
                depth_vis_path = out_dir / "depth_map.png"
                preview_path = out_dir / "multiview_preview.png"

                if o3d is not None:
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(points)
                    pcd.colors = o3d.utility.Vector3dVector(colors)
                    if self.voxel_downsample and self.voxel_downsample > 0:
                        pcd = pcd.voxel_down_sample(voxel_size=self.voxel_downsample)
                    if self.sor_nb_neighbors > 0 and len(pcd.points) > self.sor_nb_neighbors:
                        pcd, _ = pcd.remove_statistical_outlier(
                            nb_neighbors=self.sor_nb_neighbors,
                            std_ratio=self.sor_std_ratio,
                        )
                    # Re-center and unit-normalize after outlier removal
                    pts_final = np.asarray(pcd.points)
                    if len(pts_final) > 0:
                        c_post = (pts_final.max(axis=0) + pts_final.min(axis=0)) / 2.0
                        pts_final = pts_final - c_post
                        ext_post = float(np.max(pts_final.max(axis=0) - pts_final.min(axis=0)))
                        if ext_post > 1e-6:
                            pts_final = pts_final / ext_post
                        pcd.points = o3d.utility.Vector3dVector(pts_final)
                    pcd.estimate_normals(
                        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
                    )
                    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 2.0]))
                    o3d.io.write_point_cloud(str(ply_path), pcd, write_ascii=False)
                    pts_final = np.asarray(pcd.points)
                    cols_final = np.asarray(pcd.colors)
                else:
                    if self.voxel_downsample and self.voxel_downsample > 0:
                        points, colors, normals = _voxel_downsample_numpy(
                            points, colors, normals, self.voxel_downsample
                        )
                    if self.sor_nb_neighbors > 0 and points.shape[0] > self.sor_nb_neighbors:
                        inliers = _statistical_outlier_removal_scipy(
                            points, nb_neighbors=self.sor_nb_neighbors, std_ratio=self.sor_std_ratio
                        )
                        points = points[inliers]
                        colors = colors[inliers]
                        normals = normals[inliers]
                    if len(points) > 0:
                        c_post = (points.max(axis=0) + points.min(axis=0)) / 2.0
                        points = points - c_post
                        ext_post = float(np.max(points.max(axis=0) - points.min(axis=0)))
                        if ext_post > 1e-6:
                            points = points / ext_post
                    _write_binary_ply(ply_path, points, colors, normals)
                    pts_final = points
                    cols_final = colors

                np.save(depth_npy_path, pred_depth)
                self._save_depth_colormap(pred_depth, mask_np, depth_vis_path)
                if self.export_preview:
                    self._save_multiview_preview(pts_final, cols_final, preview_path)

                post_sec = time.perf_counter() - t_post0

            extents = (pts_final.max(axis=0) - pts_final.min(axis=0)).round(4).tolist() if len(pts_final) else [0, 0, 0]

            output_files = {
                "pointcloud_ply": str(ply_path),
                "depth_raw_npy": str(depth_npy_path),
                "depth_map_png": str(depth_vis_path),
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
                    output_type="point_cloud",
                    num_points=len(pts_final),
                    num_points_before_filter=num_before,
                    bbox_extents=extents,
                    primary_file_size_mb=file_size_mb(ply_path),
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
