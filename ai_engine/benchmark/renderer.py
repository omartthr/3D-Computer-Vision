"""Deterministic headless software 3D multi-view renderer for meshes and point clouds.

Requires zero OpenGL/EGL/X11 context, ensuring identical deterministic camera renders
across Windows CPU machines and headless Linux Google Colab GPUs.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import trimesh


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    """Compute world-to-camera 4x4 matrix (OpenGL convention: camera looks along -Z)."""
    z_axis = eye - target
    z_norm = np.linalg.norm(z_axis)
    if z_norm < 1e-8:
        z_axis = np.array([0.0, 0.0, 1.0])
    else:
        z_axis = z_axis / z_norm

    x_axis = np.cross(up, z_axis)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-8:
        x_axis = np.array([1.0, 0.0, 0.0])
    else:
        x_axis = x_axis / x_norm

    y_axis = np.cross(z_axis, x_axis)

    w2c = np.eye(4, dtype=np.float64)
    w2c[0, :3] = x_axis
    w2c[1, :3] = y_axis
    w2c[2, :3] = z_axis
    w2c[0, 3] = -np.dot(x_axis, eye)
    w2c[1, 3] = -np.dot(y_axis, eye)
    w2c[2, 3] = -np.dot(z_axis, eye)
    return w2c


def orbit_camera_eye(azimuth_deg: float, elevation_deg: float, distance: float = 2.0) -> np.ndarray:
    """Return 3D camera position in Y-up OpenGL coordinates."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    x = distance * math.cos(el) * math.sin(az)
    y = distance * math.sin(el)
    z = distance * math.cos(el) * math.cos(az)
    return np.array([x, y, z], dtype=np.float64)


def sample_colored_asset(
    asset: trimesh.Trimesh | trimesh.points.PointCloud,
    num_samples: int = 120_000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Extract dense (points, colors_01, normals) from either a textured/colored mesh or point cloud."""
    rng = np.random.default_rng(seed)

    if isinstance(asset, trimesh.Trimesh) and len(asset.faces) > 0:
        pts = None
        cols = None
        face_idx = None

        # Try exact UV texture sampling first
        try:
            res = trimesh.sample.sample_surface(asset, count=num_samples, sample_color=True, seed=seed)
            if len(res) == 3:
                pts, face_idx, raw_cols = res
                if raw_cols is not None and len(raw_cols) == len(pts):
                    cols = np.asarray(raw_cols, dtype=np.float32)[:, :3] / 255.0
        except Exception:
            pts = None

        if pts is None:
            pts, face_idx = trimesh.sample.sample_surface(asset, count=num_samples, seed=seed)

        if cols is None:
            # Try vertex colors or material conversion
            try:
                if hasattr(asset.visual, "vertex_colors") and asset.visual.vertex_colors is not None and len(asset.visual.vertex_colors) == len(asset.vertices):
                    v_cols = np.asarray(asset.visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0
                    cols = v_cols[asset.faces[face_idx, 0]]
                elif hasattr(asset.visual, "to_color"):
                    vc = asset.visual.to_color()
                    if hasattr(vc, "vertex_colors") and vc.vertex_colors is not None and len(vc.vertex_colors) == len(asset.vertices):
                        v_cols = np.asarray(vc.vertex_colors, dtype=np.float32)[:, :3] / 255.0
                        cols = v_cols[asset.faces[face_idx, 0]]
            except Exception:
                cols = None

        if cols is None:
            cols = np.full((len(pts), 3), 0.72, dtype=np.float32)

        normals = np.asarray(asset.face_normals[face_idx], dtype=np.float32)
        return np.asarray(pts, dtype=np.float64), np.clip(cols, 0.0, 1.0), normals

    # PointCloud path
    pts = np.asarray(asset.vertices, dtype=np.float64)
    if hasattr(asset, "colors") and asset.colors is not None and len(asset.colors) == len(pts):
        cols = np.asarray(asset.colors, dtype=np.float32)[:, :3]
        if cols.max() > 1.0:
            cols = cols / 255.0
    else:
        cols = np.full((len(pts), 3), 0.72, dtype=np.float32)

    if len(pts) > num_samples:
        idx = rng.choice(len(pts), size=num_samples, replace=False)
        pts = pts[idx]
        cols = cols[idx]

    return pts, np.clip(cols, 0.0, 1.0), None


def render_points_perspective(
    pts: np.ndarray,
    cols: np.ndarray,
    normals: Optional[np.ndarray] = None,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 15.0,
    distance: float = 1.85,
    image_size: int = 256,
    fov_deg: float = 45.0,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
    splat_radius: int = 1,
    apply_shading: bool = True,
) -> np.ndarray:
    """Render colored 3D points with perspective Z-buffer + soft studio shading into HxWx3 uint8 RGB."""
    eye = orbit_camera_eye(azimuth_deg, elevation_deg, distance)
    w2c = look_at_matrix(eye, np.zeros(3, dtype=np.float64))

    # Transform to camera coordinates (camera looks down -Z, so depth = -z_cam)
    pts_cam = (pts @ w2c[:3, :3].T) + w2c[:3, 3]
    depth = -pts_cam[:, 2]
    valid = depth > 0.05
    if not np.any(valid):
        return np.full((image_size, image_size, 3), bg_color, dtype=np.uint8)

    pts_cam = pts_cam[valid]
    depth = depth[valid]
    c = cols[valid].copy()

    # Back-face culling + soft studio directional & ambient shading for solid opaque mesh renders
    if normals is not None:
        n_cam = normals[valid] @ w2c[:3, :3].T
        # Camera sits at origin looking down -Z; front-facing surface normals satisfy n_cam · (-pts_cam) > 0
        view_vec = -pts_cam
        front_facing = np.sum(n_cam * view_vec, axis=1) > -0.05
        if np.any(front_facing):
            pts_cam = pts_cam[front_facing]
            depth = depth[front_facing]
            c = c[front_facing]
            n_cam = n_cam[front_facing]
        if apply_shading:
            light_dir = np.array([0.35, 0.55, 0.75], dtype=np.float32)
            light_dir /= np.linalg.norm(light_dir)
            ndotl = np.abs(np.sum(n_cam * light_dir[None, :], axis=1, keepdims=True))
            shade = 0.68 + 0.36 * np.clip(ndotl, 0.0, 1.0)
            c = np.clip(c * shade, 0.0, 1.0)

    f = (image_size / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    cx = cy = image_size / 2.0
    u = np.round(pts_cam[:, 0] * f / depth + cx).astype(np.int32)
    v = np.round(-pts_cam[:, 1] * f / depth + cy).astype(np.int32)

    in_bounds = (u >= 0) & (u < image_size) & (v >= 0) & (v < image_size)
    u, v, depth, c = u[in_bounds], v[in_bounds], depth[in_bounds], c[in_bounds]
    if len(u) == 0:
        return np.full((image_size, image_size, 3), bg_color, dtype=np.uint8)

    # Painter's algorithm (far-to-near sort) gives an exact vectorized Z-buffer in pure NumPy
    order = np.argsort(depth)[::-1]
    u = u[order]
    v = v[order]
    c_u8 = np.clip(np.round(c[order] * 255.0), 0, 255).astype(np.uint8)

    canvas = np.full((image_size, image_size, 3), bg_color, dtype=np.uint8)
    mask = np.zeros((image_size, image_size), dtype=np.uint8)

    if splat_radius <= 0:
        canvas[v, u] = c_u8
        mask[v, u] = 255
    else:
        for dy in range(-splat_radius, splat_radius + 1):
            for dx in range(-splat_radius, splat_radius + 1):
                if dx * dx + dy * dy > splat_radius * splat_radius + 1:
                    continue
                uu = np.clip(u + dx, 0, image_size - 1)
                vv = np.clip(v + dy, 0, image_size - 1)
                canvas[vv, uu] = c_u8
                mask[vv, uu] = 255

    # Close tiny 1px pinholes inside foreground only
    if splat_radius >= 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        pinholes = (closed_mask > 0) & (mask == 0)
        if np.any(pinholes):
            med = cv2.medianBlur(canvas, 3)
            canvas[pinholes] = med[pinholes]

    return canvas


def render_canonical_views(
    asset: trimesh.Trimesh | trimesh.points.PointCloud,
    azimuths: List[float] = [0, 45, 90, 135, 180, 225, 270, 315],
    elevation_deg: float = 15.0,
    distance: float = 1.85,
    image_size: int = 256,
    num_samples: int = 120_000,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
) -> List[np.ndarray]:
    """Render an asset from multiple canonical azimuths with identical camera setup."""
    pts, cols, normals = sample_colored_asset(asset, num_samples=num_samples)
    splat = 1 if image_size <= 256 else 2
    views = []
    for az in azimuths:
        views.append(
            render_points_perspective(
                pts,
                cols,
                normals=normals,
                azimuth_deg=float(az),
                elevation_deg=elevation_deg,
                distance=distance,
                image_size=image_size,
                bg_color=bg_color,
                splat_radius=splat,
                apply_shading=(normals is not None),
            )
        )
    return views
