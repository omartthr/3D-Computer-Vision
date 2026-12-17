"""3D Geometric Benchmark Metrics: Coarse-to-Fine ICP Alignment, Chamfer Distance, F-Score, 3D IoU."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree


@dataclass
class GeometricMetrics:
    """Standardized 3D geometric evaluation metrics against a Ground-Truth mesh."""

    chamfer_l2: float
    chamfer_l2_sq: float
    precision_005: float
    recall_005: float
    fscore_005: float
    precision_010: float
    recall_010: float
    fscore_010: float
    iou_3d_volumetric: Optional[float]
    iou_3d_surface: float
    alignment_scale: float
    alignment_yaw_deg: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_points_unit_cube(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Center points into [-0.5, 0.5]^3 unit cube and return (norm_pts, center, scale)."""
    p_min = pts.min(axis=0)
    p_max = pts.max(axis=0)
    center = (p_min + p_max) / 2.0
    extent = float(np.max(p_max - p_min))
    scale = 1.0 / extent if extent > 1e-8 else 1.0
    return (pts - center) * scale, center, scale


def load_3d_asset(path: str | Path) -> trimesh.Trimesh | trimesh.points.PointCloud:
    """Load a .glb/.obj mesh or .ply point cloud cleanly via trimesh."""
    loaded = trimesh.load(str(path))
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError(f"3B dosya boş sahne içeriyor: {path}")
        if all(isinstance(g, trimesh.Trimesh) for g in geoms):
            return trimesh.util.concatenate(tuple(geoms))
        return geoms[0]
    return loaded


def sample_surface_points(
    asset: trimesh.Trimesh | trimesh.points.PointCloud,
    num_points: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Uniformly sample `num_points` 3D points from a mesh surface or point cloud."""
    rng = np.random.default_rng(seed)
    if isinstance(asset, trimesh.Trimesh) and len(asset.faces) > 0:
        pts, _ = trimesh.sample.sample_surface(asset, count=num_points, seed=seed)
        return np.asarray(pts, dtype=np.float64)

    pts = np.asarray(asset.vertices, dtype=np.float64)
    if len(pts) == 0:
        raise ValueError("3B varlıkta nokta bulunamadı.")
    replace = len(pts) < num_points
    idx = rng.choice(len(pts), size=num_points, replace=replace)
    return pts[idx]


def compute_chamfer_and_fscore(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    thresholds: Tuple[float, float] = (0.05, 0.10),
) -> Dict[str, float]:
    """Compute symmetric L2 Chamfer Distance (Euclidean & squared) and F-Score at given thresholds."""
    tree_gt = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_pts)

    d_p2g, _ = tree_gt.query(pred_pts, k=1, workers=-1)
    d_g2p, _ = tree_pred.query(gt_pts, k=1, workers=-1)

    cd_l2 = float(d_p2g.mean() + d_g2p.mean())
    cd_l2_sq = float((d_p2g**2).mean() + (d_g2p**2).mean())

    out: Dict[str, float] = {"chamfer_l2": cd_l2, "chamfer_l2_sq": cd_l2_sq}
    for tau in thresholds:
        prec = float((d_p2g < tau).mean())
        rec = float((d_g2p < tau).mean())
        f1 = (2.0 * prec * rec) / max(1e-8, prec + rec)
        tag = f"{int(round(tau * 100)):03d}"
        out[f"precision_{tag}"] = prec
        out[f"recall_{tag}"] = rec
        out[f"fscore_{tag}"] = f1
    return out


def _rot_y(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _umeyama_align(src: np.ndarray, dst: np.ndarray, allow_scale: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
    """Closed-form Procrustes/Umeyama alignment: dst ~= s * (src @ R.T) + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d

    cov = (xd.T @ xs) / len(src)
    u, singular_vals, vt = np.linalg.svd(cov)
    d_mat = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d_mat[2, 2] = -1.0

    R = u @ d_mat @ vt
    if allow_scale:
        var_s = float(np.sum(xs**2) / len(src))
        s = float(np.sum(singular_vals * np.diag(d_mat)) / max(1e-8, var_s))
        s = float(np.clip(s, 0.85, 1.15))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return R, t, s


def align_pred_to_gt(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    yaw_steps: int = 24,
    icp_iters: int = 20,
    coarse_samples: int = 1024,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Coarse rotational search + ICP fine alignment. Returns (R_3x3, t_3, scale, best_yaw_deg)."""
    rng = np.random.default_rng(seed)
    p_sub = pred_pts[rng.choice(len(pred_pts), size=min(coarse_samples, len(pred_pts)), replace=False)]
    g_sub = gt_pts[rng.choice(len(gt_pts), size=min(coarse_samples, len(gt_pts)), replace=False)]
    tree_g = cKDTree(g_sub)

    best_cd = float("inf")
    best_R = np.eye(3, dtype=np.float64)
    best_yaw = 0.0

    # Test 6 canonical axis-up tilts in both multiplication orders x yaw_steps for global SO(3) coverage
    base_tilts = [_rot_x(0.0), _rot_x(90.0), _rot_x(-90.0), _rot_x(180.0)]
    candidates: list[Tuple[np.ndarray, float]] = []
    for tilt in base_tilts:
        for k in range(yaw_steps):
            yaw = (360.0 / yaw_steps) * k
            ry = _rot_y(yaw)
            candidates.append((ry @ tilt, yaw))
            if not np.allclose(tilt, np.eye(3)):
                candidates.append((tilt @ ry, yaw))

    p_coarse = pred_pts[rng.choice(len(pred_pts), size=min(512, len(pred_pts)), replace=False)]
    g_coarse = gt_pts[rng.choice(len(gt_pts), size=min(512, len(gt_pts)), replace=False)]
    tree_gc = cKDTree(g_coarse)

    for R_cand, yaw in candidates:
        p_rot = p_coarse @ R_cand.T
        d1, _ = tree_gc.query(p_rot, k=1)
        d2, _ = cKDTree(p_rot).query(g_coarse, k=1)
        cd = float(d1.mean() + d2.mean())
        if cd < best_cd:
            best_cd = cd
            best_R = R_cand
            best_yaw = yaw

    # Fine ICP (Point-to-Point with Umeyama rigid + bounded isotropic scale)
    R_tot = best_R.copy()
    t_tot = np.zeros(3, dtype=np.float64)
    s_tot = 1.0

    tree_g_fine = cKDTree(gt_pts)
    p_icp = pred_pts[rng.choice(len(pred_pts), size=min(2500, len(pred_pts)), replace=False)]
    p_cur = p_icp @ R_tot.T

    for _ in range(icp_iters):
        dists, idx = tree_g_fine.query(p_cur, k=1, workers=-1)
        # Robust trimming (keep closest 85% correspondences so open 2.5D shells don't drift)
        cutoff = float(np.percentile(dists, 85))
        inliers = dists <= max(cutoff, 1e-6)
        if inliers.sum() < 20:
            break
        R_step, t_step, s_step = _umeyama_align(p_cur[inliers], gt_pts[idx[inliers]], allow_scale=True)
        # Clamp cumulative scale to [0.75, 1.30]
        new_s = float(np.clip(s_tot * s_step, 0.75, 1.30))
        s_step_clamped = new_s / s_tot

        p_cur = s_step_clamped * (p_cur @ R_step.T) + t_step
        R_tot = R_step @ R_tot
        t_tot = s_step_clamped * (R_step @ t_tot) + t_step
        s_tot = new_s

    return R_tot, t_tot, s_tot, best_yaw


def _voxelize_points(pts: np.ndarray, grid_res: int = 32, bound: float = 0.55) -> np.ndarray:
    """Voxelize 3D points into a boolean (grid_res, grid_res, grid_res) occupancy grid."""
    scaled = (pts + bound) / (2.0 * bound) * grid_res
    idx = np.floor(scaled).astype(np.int32)
    valid = np.all((idx >= 0) & (idx < grid_res), axis=1)
    idx = idx[valid]
    grid = np.zeros((grid_res, grid_res, grid_res), dtype=bool)
    if len(idx) > 0:
        grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid


def compute_3d_iou(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    pred_is_closed_mesh: bool,
    grid_res: int = 32,
) -> Tuple[Optional[float], float]:
    """Compute both solid volumetric 3D IoU (for closed meshes) and surface voxel 3D IoU."""
    g_surf = _voxelize_points(gt_pts, grid_res=grid_res)
    p_surf = _voxelize_points(pred_pts, grid_res=grid_res)

    inter_s = int(np.logical_and(g_surf, p_surf).sum())
    union_s = int(np.logical_or(g_surf, p_surf).sum())
    iou_surface = float(inter_s / max(1, union_s))

    if not pred_is_closed_mesh:
        return None, iou_surface

    g_vol = binary_fill_holes(g_surf)
    p_vol = binary_fill_holes(p_surf)
    inter_v = int(np.logical_and(g_vol, p_vol).sum())
    union_v = int(np.logical_or(g_vol, p_vol).sum())
    iou_vol = float(inter_v / max(1, union_v))
    return iou_vol, iou_surface


def make_transform_matrix(R: np.ndarray, t: np.ndarray, s: float) -> np.ndarray:
    """Build 4x4 homogeneous similarity transform matrix for s * (R @ x) + t."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def evaluate_geometry(
    pred_asset_path: str | Path,
    gt_mesh_path: str | Path,
    num_points: int = 10_000,
    voxel_res: int = 32,
    seed: int = 42,
) -> Tuple[GeometricMetrics, np.ndarray, trimesh.Trimesh | trimesh.points.PointCloud, trimesh.Trimesh]:
    """Evaluate a predicted 3D mesh/pointcloud against a Ground-Truth mesh.

    Returns:
        metrics: GeometricMetrics dataclass
        T_align: 4x4 alignment matrix mapping normalized pred -> normalized GT frame
        pred_aligned: copy of normalized predicted asset transformed into GT frame
        gt_norm: normalized GT mesh
    """
    gt_raw = load_3d_asset(gt_mesh_path)
    pred_raw = load_3d_asset(pred_asset_path)

    # Normalize GT into canonical unit cube [-0.5, 0.5]^3
    gt_norm = gt_raw.copy()
    gt_c = (gt_norm.bounds[0] + gt_norm.bounds[1]) / 2.0
    gt_s = 1.0 / max(1e-8, float(np.max(gt_norm.extents)))
    gt_norm.apply_translation(-gt_c)
    gt_norm.apply_scale(gt_s)
    gt_pts = sample_surface_points(gt_norm, num_points=num_points, seed=seed)

    # Pre-normalize pred using rotation-invariant centroid & RMS radius (immune to AABB rotation distortion)
    pred_norm = pred_raw.copy()
    pred_pts_raw = sample_surface_points(pred_norm, num_points=num_points, seed=seed + 1)
    p_c = pred_pts_raw.mean(axis=0)
    gt_rms = float(np.sqrt(np.mean(np.sum((gt_pts - gt_pts.mean(axis=0)) ** 2, axis=1))))
    p_rms = float(np.sqrt(np.mean(np.sum((pred_pts_raw - p_c) ** 2, axis=1))))
    p_s = gt_rms / max(1e-8, p_rms)
    pred_norm.apply_translation(-p_c)
    pred_norm.apply_scale(p_s)
    pred_pts = (pred_pts_raw - p_c) * p_s

    R, t, s, best_yaw = align_pred_to_gt(pred_pts, gt_pts, seed=seed)
    T_align = make_transform_matrix(R, t, s)
    pred_pts_aligned = s * (pred_pts @ R.T) + t

    pred_aligned = pred_norm.copy()
    pred_aligned.apply_transform(T_align)

    cf = compute_chamfer_and_fscore(pred_pts_aligned, gt_pts, thresholds=(0.05, 0.10))
    pred_is_closed = isinstance(pred_aligned, trimesh.Trimesh) and len(pred_aligned.faces) > 0
    iou_vol, iou_surf = compute_3d_iou(pred_pts_aligned, gt_pts, pred_is_closed_mesh=pred_is_closed, grid_res=voxel_res)

    metrics = GeometricMetrics(
        chamfer_l2=round(cf["chamfer_l2"], 6),
        chamfer_l2_sq=round(cf["chamfer_l2_sq"], 6),
        precision_005=round(cf["precision_005"], 4),
        recall_005=round(cf["recall_005"], 4),
        fscore_005=round(cf["fscore_005"], 4),
        precision_010=round(cf["precision_010"], 4),
        recall_010=round(cf["recall_010"], 4),
        fscore_010=round(cf["fscore_010"], 4),
        iou_3d_volumetric=round(iou_vol, 4) if iou_vol is not None else None,
        iou_3d_surface=round(iou_surf, 4),
        alignment_scale=round(s, 4),
        alignment_yaw_deg=round(best_yaw, 1),
    )
    return metrics, T_align, pred_aligned, gt_norm
