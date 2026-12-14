"""Unit tests for Stage 1 AI Engine components."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from ai_engine.pipelines.depth_pointcloud import (
    _compute_grid_normals,
    _statistical_outlier_removal_scipy,
    _voxel_downsample_numpy,
    _write_binary_ply,
)
from ai_engine.pipelines.triposr_pipeline import TripoSRPipeline
from ai_engine.pipelines.zero123_pipeline import Zero123Pipeline
from ai_engine.schemas import PreprocessResult


def test_binary_ply_roundtrip_trimesh(tmp_path: Path) -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.1, -0.2], [-0.3, 0.4, 0.2], [0.1, -0.5, 0.3]],
        dtype=np.float32,
    )
    cols = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.5]],
        dtype=np.float32,
    )
    nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))

    out = tmp_path / "test_cloud.ply"
    _write_binary_ply(out, pts, cols, nrms)
    assert out.exists() and out.stat().st_size > 0

    loaded = trimesh.load(str(out))
    assert isinstance(loaded, trimesh.points.PointCloud)
    assert loaded.vertices.shape == (4, 3)
    assert np.allclose(loaded.vertices, pts, atol=1e-5)


def test_statistical_outlier_removal_removes_spikes() -> None:
    rng = np.random.default_rng(7)
    inlier_cluster = rng.normal(loc=0.0, scale=0.02, size=(200, 3))
    outliers = np.array([[5.0, 5.0, 5.0], [-4.0, 3.0, -5.0]])
    pts = np.vstack([inlier_cluster, outliers])

    mask = _statistical_outlier_removal_scipy(pts, nb_neighbors=15, std_ratio=2.0)
    assert mask[-1] is np.bool_(False)
    assert mask[-2] is np.bool_(False)
    assert mask[:200].sum() >= 185


def test_voxel_downsample_reduces_points() -> None:
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.5, 0.5, size=(1000, 3))
    cols = rng.uniform(0.0, 1.0, size=(1000, 3))
    nrms = np.tile(np.array([[0.0, 0.0, 1.0]]), (1000, 1))

    d_pts, d_cols, d_nrms = _voxel_downsample_numpy(pts, cols, nrms, voxel_size=0.2)
    assert 0 < len(d_pts) < len(pts)
    assert d_cols.shape == d_pts.shape
    assert d_nrms is not None and d_nrms.shape == d_pts.shape


def test_grid_normals_face_camera() -> None:
    u, v = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-1, 1, 16))
    z = np.zeros_like(u)
    nrms = _compute_grid_normals(u, v, z)
    assert nrms.shape == (16, 16, 3)
    assert np.all(nrms[:, :, 2] >= 0.0)


def test_triposr_readiness_check() -> None:
    info = TripoSRPipeline.check_readiness()
    assert "device" in info
    assert "ram_total_gb" in info
    assert "has_tsr_package" in info
    assert "ready_for_inference" in info


def test_zero123_skips_gracefully_on_cpu(tmp_path: Path) -> None:
    dummy_pp = PreprocessResult(
        input_path="dummy.jpg",
        original_size=(512, 512),
        processed_size=(512, 512),
        rgba_path="rgba.png",
        rgb_on_bg_path="rgb.png",
        context_rgb_path="ctx.png",
        mask_path="mask.png",
        foreground_coverage=0.5,
        bbox_xyxy=(50, 50, 450, 450),
        elapsed_sec=0.1,
        peak_ram_mb=100.0,
        rembg_model="u2net",
    )
    pipe = Zero123Pipeline(device="cpu")
    res = pipe.run(dummy_pp, tmp_path)
    assert res.status == "skipped"
    assert res.error_message is not None
