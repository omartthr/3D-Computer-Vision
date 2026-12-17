"""Unit tests for Stage 3 Academic 3D Benchmark Engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from ai_engine.benchmark.dataset import create_synthetic_benchmark_dataset
from ai_engine.benchmark.geometry_metrics import evaluate_geometry
from ai_engine.benchmark.visual_metrics import VisualEvaluator


def test_geometry_alignment_recovers_rotated_mesh(tmp_path: Path) -> None:
    """A rotated & translated copy of an asymmetric 3D mesh must align back with near-zero CD."""
    body = trimesh.creation.box(extents=[0.9, 0.4, 0.5])
    knob = trimesh.creation.icosphere(subdivisions=2, radius=0.2)
    knob.apply_translation([0.35, 0.25, 0.1])
    gt = trimesh.util.concatenate([body, knob])
    gt_path = tmp_path / "gt.glb"
    gt.export(str(gt_path))

    # Apply large unknown rotation (135 deg around Y + 90 deg around X) + translation
    pred = gt.copy()
    rot = trimesh.transformations.rotation_matrix(np.radians(135.0), [0, 1, 0]) @ trimesh.transformations.rotation_matrix(
        np.radians(90.0), [1, 0, 0]
    )
    pred.apply_transform(rot)
    pred.apply_translation([2.5, -1.2, 0.7])
    pred_path = tmp_path / "pred.glb"
    pred.export(str(pred_path))

    metrics, _, _, _ = evaluate_geometry(pred_path, gt_path, num_points=4000, voxel_res=24)
    assert metrics.chamfer_l2 < 0.035, f"Expected near-zero CD after alignment, got {metrics.chamfer_l2}"
    assert metrics.fscore_005 > 0.90, f"Expected high F-Score@0.05, got {metrics.fscore_005}"
    assert metrics.iou_3d_volumetric is not None and metrics.iou_3d_volumetric > 0.75


def test_geometry_open_pointcloud_precision_vs_recall(tmp_path: Path) -> None:
    """A 2.5D front-only point cloud has high Precision, low Recall, and volumetric IoU = None."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    gt_path = tmp_path / "sphere_gt.glb"
    sphere.export(str(gt_path))

    pts, _ = trimesh.sample.sample_surface(sphere, count=6000, seed=0)
    front_pts = pts[pts[:, 2] >= 0.0]  # Only front hemisphere (2.5D shell)
    pcd = trimesh.points.PointCloud(front_pts)
    pcd_path = tmp_path / "front_only.ply"
    pcd.export(str(pcd_path))

    metrics, _, _, _ = evaluate_geometry(pcd_path, gt_path, num_points=3000, voxel_res=24)
    assert metrics.iou_3d_volumetric is None
    assert metrics.precision_005 > metrics.recall_005
    assert metrics.recall_005 < 0.75


def test_visual_evaluator_identical_mesh_high_ssim_psnr(tmp_path: Path) -> None:
    mesh = trimesh.creation.box(extents=[0.8, 0.5, 0.6])
    mesh.visual.vertex_colors = np.tile(np.array([40, 120, 220, 255], dtype=np.uint8), (len(mesh.vertices), 1))

    ev = VisualEvaluator(azimuths=[0, 90, 180, 270], image_size=128, enable_lpips=False, enable_clip=False)
    v_metrics, pred_views, gt_views = ev.evaluate_assets(mesh, mesh)
    assert len(pred_views) == 4 and len(gt_views) == 4
    assert v_metrics.ssim > 0.99
    assert v_metrics.psnr >= 45.0


def test_synthetic_dataset_and_stage3_notebook(tmp_path: Path) -> None:
    objs = create_synthetic_benchmark_dataset(tmp_path / "syn", input_size=256)
    assert len(objs) == 2
    for o in objs:
        assert Path(o.gt_mesh_path).is_file()
        assert Path(o.input_image_path).is_file()

    nb_path = Path("notebooks/stage3_colab_benchmark.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10
