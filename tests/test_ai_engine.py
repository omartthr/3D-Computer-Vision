"""Unit tests for Stage 1 & Stage 2 AI Engine components."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from ai_engine.compare import format_comparison_markdown, generate_comparison_artifacts
from ai_engine.pipelines.depth_pointcloud import (
    _compute_grid_normals,
    _statistical_outlier_removal_scipy,
    _voxel_downsample_numpy,
    _write_binary_ply,
)
from ai_engine.pipelines.triposr_pipeline import (
    TripoSRPipeline,
    _install_torchmcubes_shim_if_needed,
    remap_vit_state_dict_for_transformers_v5,
)
from ai_engine.pipelines.zero123_pipeline import (
    Zero123Pipeline,
    patch_instantmesh_run_py,
    patch_instantmesh_synthesizer_mesh_py,
)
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


def test_triposr_readiness_and_mcubes_shim() -> None:
    info = TripoSRPipeline.check_readiness()
    assert "device" in info
    assert "ram_total_gb" in info
    assert "has_tsr_package" in info
    assert "ready_for_inference" in info

    backend = _install_torchmcubes_shim_if_needed()
    assert backend in {"torchmcubes", "skimage_shim"}
    import torchmcubes

    # Verify marching cubes on a synthetic 3D sphere field
    grid = np.linspace(-1.0, 1.0, 24, dtype=np.float32)
    X, Y, Z = np.meshgrid(grid, grid, grid, indexing="ij")
    vol = torch.from_numpy(0.6 - np.sqrt(X**2 + Y**2 + Z**2))
    verts, faces = torchmcubes.marching_cubes(vol, 0.0)
    assert verts.ndim == 2 and verts.shape[1] == 3 and len(verts) > 50
    assert faces.ndim == 2 and faces.shape[1] == 3 and len(faces) > 50


def test_zero123_readiness_and_cpu_skip(tmp_path: Path) -> None:
    info = Zero123Pipeline.check_readiness()
    assert "cuda_available" in info
    assert "ready_for_instantmesh" in info
    assert "ready_for_multiview_only" in info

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


def test_comparison_markdown_and_artifacts(tmp_path: Path) -> None:
    sample_report = {
        "environment": {"gpu_name": "Tesla T4", "cpu_logical_cores": 2, "ram_total_gb": 12.7},
        "preprocessing": {
            "input_path": "data/samples/sample_sneaker.jpg",
            "original_size": [1152, 864],
            "processed_size": [512, 512],
            "rembg_model": "u2net",
            "elapsed_sec": 1.2,
            "foreground_coverage": 0.223,
            "rgba_path": "",
        },
        "pipelines": [
            {
                "pipeline_name": "depth_pointcloud",
                "paradigm": "Monocular Depth -> Point Cloud (2.5D)",
                "status": "success",
                "output_files": {},
                "system_metrics": {
                    "device": "cuda",
                    "inference_sec": 0.12,
                    "total_sec": 1.45,
                    "peak_ram_mb": 1200.0,
                    "peak_vram_mb": 650.0,
                },
                "geometry_stats": {
                    "output_type": "point_cloud",
                    "num_points": 70304,
                    "primary_file_size_mb": 3.42,
                },
            },
            {
                "pipeline_name": "triposr",
                "paradigm": "Feed-Forward 3D Generation (Closed Mesh)",
                "status": "success",
                "output_files": {},
                "system_metrics": {
                    "device": "cuda",
                    "inference_sec": 2.1,
                    "total_sec": 5.3,
                    "peak_ram_mb": 2800.0,
                    "peak_vram_mb": 6400.0,
                },
                "geometry_stats": {
                    "output_type": "mesh",
                    "num_vertices": 24500,
                    "num_faces": 49000,
                    "is_watertight": True,
                    "primary_file_size_mb": 2.15,
                },
            },
        ],
    }
    md = format_comparison_markdown(sample_report)
    assert "Tesla T4" in md
    assert "`depth_pointcloud`" in md
    assert "`triposr`" in md
    assert "70,304 nokta" in md
    assert "24,500 V / 49,000 F" in md

    out = generate_comparison_artifacts(tmp_path, report=sample_report)
    assert Path(out["comparison_table_md"]).is_file()


def test_colab_notebook_is_valid_json() -> None:
    nb_path = Path("notebooks/stage2_colab_3way_validation.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10


def test_vit_v4_to_v5_state_dict_remapping() -> None:
    old_keys = [
        "image_tokenizer.model.encoder.layer.0.attention.attention.query.weight",
        "image_tokenizer.model.encoder.layer.0.attention.attention.key.bias",
        "image_tokenizer.model.encoder.layer.0.attention.attention.value.weight",
        "image_tokenizer.model.encoder.layer.0.attention.output.dense.weight",
        "image_tokenizer.model.encoder.layer.0.intermediate.dense.weight",
        "image_tokenizer.model.encoder.layer.0.output.dense.bias",
        "image_tokenizer.model.encoder.layer.0.layernorm_before.weight",
        "image_tokenizer.model.encoder.layer.0.layernorm_after.bias",
        "renderer.net.0.weight",
    ]
    target_keys = {
        "image_tokenizer.model.layers.0.attention.q_proj.weight",
        "image_tokenizer.model.layers.0.attention.k_proj.bias",
        "image_tokenizer.model.layers.0.attention.v_proj.weight",
        "image_tokenizer.model.layers.0.attention.o_proj.weight",
        "image_tokenizer.model.layers.0.mlp.fc1.weight",
        "image_tokenizer.model.layers.0.mlp.fc2.bias",
        "image_tokenizer.model.layers.0.layernorm_before.weight",
        "image_tokenizer.model.layers.0.layernorm_after.bias",
        "renderer.net.0.weight",
    }
    raw_sd = {k: i for i, k in enumerate(old_keys)}
    fixed = remap_vit_state_dict_for_transformers_v5(raw_sd, target_keys)
    assert set(fixed.keys()) == target_keys


def test_patch_instantmesh_run_py_compiles_cleanly(tmp_path: Path) -> None:
    mock_run = tmp_path / "run.py"
    mock_run.write_text(
        "def load_all(DiffusionPipeline, model, state_dict, torch):\n"
        "    pipe = DiffusionPipeline.from_pretrained(\n"
        '        "sudo-ai/zero123plus-v1.2",\n'
        '        custom_pipeline="zero123plus",\n'
        "        torch_dtype=torch.float16,\n"
        "    )\n"
        "    if True:\n"
        "        model.load_state_dict(state_dict, strict=True)\n",
        encoding="utf-8",
    )
    assert patch_instantmesh_run_py(mock_run) is True
    patched_txt = mock_run.read_text(encoding="utf-8")
    assert "trust_remote_code=True" in patched_txt
    assert "# [ai_engine_vit_v5_patch]" in patched_txt
    # Must be valid Python syntax with preserved indentation
    compile(patched_txt, str(mock_run), "exec")
    # Calling twice must be idempotent
    assert patch_instantmesh_run_py(mock_run) is False


def test_patch_instantmesh_synthesizer_chunking_exact_equivalence(tmp_path: Path) -> None:
    mock_synth = tmp_path / "synthesizer_mesh.py"
    mock_synth.write_text(
        "import torch\n"
        "class DummyDecoder:\n"
        "    def __init__(self, c):\n"
        "        self.net_weight = torch.nn.Linear(8 * c, 21)\n"
        "    def get_geometry_prediction(self, sampled_features, flexicubes_indices):\n"
        "        grid_features = torch.index_select(input=sampled_features, index=flexicubes_indices.reshape(-1), dim=1)\n"
        "        grid_features = grid_features.reshape(\n"
        "            sampled_features.shape[0], flexicubes_indices.shape[0], flexicubes_indices.shape[1] * sampled_features.shape[-1])\n"
        "        weight = self.net_weight(grid_features) * 0.1\n"
        "        return None, None, weight\n",
        encoding="utf-8",
    )
    # Run reference unchunked version
    torch.manual_seed(0)
    ns_ref: dict = {}
    exec(mock_synth.read_text(encoding="utf-8"), ns_ref)
    dec_ref = ns_ref["DummyDecoder"](4)
    feats = torch.randn(1, 50, 4)
    idx = torch.randint(0, 50, (37, 8))
    _, _, w_ref = dec_ref.get_geometry_prediction(feats, idx)

    # Patch with small chunk_size=10 and verify exact numerical match
    assert patch_instantmesh_synthesizer_mesh_py(mock_synth, chunk_size=10) is True
    assert patch_instantmesh_synthesizer_mesh_py(mock_synth, chunk_size=10) is False  # idempotent
    ns_pat: dict = {}
    exec(mock_synth.read_text(encoding="utf-8"), ns_pat)
    dec_pat = ns_pat["DummyDecoder"](4)
    dec_pat.net_weight.load_state_dict(dec_ref.net_weight.state_dict())
    _, _, w_pat = dec_pat.get_geometry_prediction(feats, idx)

    assert torch.allclose(w_ref, w_pat, atol=1e-6)


def test_option_a_quality_defaults_and_uv_glb_export(tmp_path: Path) -> None:
    import trimesh
    from PIL import Image

    # 1) Verify Option A defaults
    z_pipe = Zero123Pipeline(device="cpu")
    assert z_pipe.export_texmap is True
    t_pipe_cuda = TripoSRPipeline(device="cuda")
    assert t_pipe_cuda.mc_resolution == 320

    # 2) Verify UV-textured OBJ loaded with process=False preserves texture in GLB export
    tex_img = Image.fromarray(np.full((16, 16, 3), [40, 120, 220], dtype=np.uint8))
    tex_path = tmp_path / "albedo.png"
    tex_img.save(tex_path)
    mtl_path = tmp_path / "quad.mtl"
    mtl_path.write_text("newmtl mat0\nKd 1 1 1\nmap_Kd albedo.png\n", encoding="utf-8")
    obj_path = tmp_path / "quad.obj"
    obj_path.write_text(
        "mtllib quad.mtl\n"
        "usemtl mat0\n"
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n",
        encoding="utf-8",
    )
    loaded = trimesh.load(str(obj_path), force="mesh", process=False)
    assert loaded.visual.kind == "texture"
    glb_path = tmp_path / "quad.glb"
    loaded.export(str(glb_path))
    reloaded = trimesh.load(str(glb_path), force="mesh")
    assert glb_path.stat().st_size > 100
    assert reloaded.visual.kind == "texture"


def test_hunyuan3d_readiness_and_cpu_skip(tmp_path: Path) -> None:
    import trimesh
    from ai_engine.pipelines.hunyuan3d_pipeline import Hunyuan3DPipeline, _normalize_mesh_preserve_visual
    from ai_engine.schemas import PreprocessResult

    info = Hunyuan3DPipeline.check_readiness()
    assert "hy3dgen_available" in info
    assert "ready_for_inference" in info
    assert "ready_for_texture_paint" in info

    pipe = Hunyuan3DPipeline(device="cpu", variant="v2mini")
    assert pipe.model_id == "tencent/Hunyuan3D-2mini"
    assert pipe.shape_subfolder == "hunyuan3d-dit-v2-mini"

    dummy_img = tmp_path / "dummy.png"
    dummy_img.write_bytes(b"")
    pp = PreprocessResult(
        input_path=str(dummy_img),
        rgba_path=str(dummy_img),
        rgb_on_bg_path=str(dummy_img),
        context_rgb_path=str(dummy_img),
        mask_path=str(dummy_img),
        original_size=[512, 512],
        processed_size=[512, 512],
        bbox_xyxy=[0, 0, 512, 512],
        foreground_coverage=0.3,
        elapsed_sec=0.1,
        peak_ram_mb=100.0,
        rembg_model="u2net",
    )
    res = pipe.run(pp, tmp_path)
    if not info["cuda_available"]:
        assert res.status == "skipped"

    box = trimesh.creation.box(extents=[4.0, 2.0, 2.0])
    box.apply_translation([10.0, -5.0, 3.0])
    norm = _normalize_mesh_preserve_visual(box)
    assert np.allclose(norm.extents.max(), 1.0, atol=1e-4)
    assert np.allclose(norm.bounds.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-4)

    # Verify idempotent diffusers trust_remote_code=True patch for Hunyuan3D-2 PBR Paint
    from ai_engine.pipelines.hunyuan3d_pipeline import patch_hunyuan3d_multiview_utils

    mv_file = tmp_path / "hy3dgen" / "texgen" / "utils" / "multiview_utils.py"
    mv_file.parent.mkdir(parents=True, exist_ok=True)
    mv_file.write_text(
        "pipeline = DiffusionPipeline.from_pretrained(\n"
        "    multiview_ckpt_path,\n"
        "    custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16)\n",
        encoding="utf-8",
    )
    assert patch_hunyuan3d_multiview_utils(tmp_path) is True
    assert "trust_remote_code=True" in mv_file.read_text(encoding="utf-8")
    assert patch_hunyuan3d_multiview_utils(tmp_path) is False
