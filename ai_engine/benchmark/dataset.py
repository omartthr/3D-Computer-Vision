"""Google Scanned Objects (GSO) Benchmark Dataset Manager & Synthetic Offline Generator."""

from __future__ import annotations

import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import trimesh
from PIL import Image

from ai_engine.benchmark.renderer import render_points_perspective, sample_colored_asset


@dataclass
class BenchmarkObject:
    """Metadata and file paths for a single benchmark 3D object."""

    object_id: str
    name: str
    category: str
    gt_mesh_path: str
    input_image_path: str
    source: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


# Diverse 12-object target specification across 6 geometry categories (2 objects / category)
CURATED_CATEGORY_SPECS: List[Tuple[str, List[str], List[str]]] = [
    # (category, preferred_exact_names, fallback_substrings)
    (
        "footwear",
        [
            "ASICS_GELDirt_Dog_4_SunFlameBlack",
            "ASICS_GELResolution_5_Flash_YellowBlackSilver",
            "Adrenaline_GTS_13_Color_WhtObsdianBlckOlmpcSlvr_Size_70",
        ],
        ["ASICS", "Shoe", "Sneaker", "Boot", "Sandal"],
    ),
    (
        "toy_organic",
        [
            "Android_Figure_Panda",
            "Android_Figure_Orange",
            "Android_Figure_Chrome",
        ],
        ["Figure", "Dino", "Toy", "Animal", "Mario", "Dragon", "Lion"],
    ),
    (
        "kitchen_concave",
        [
            "Threshold_Porcelain_Teapot_White",
            "Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring",
            "Room_Essentials_Mug_White_Yellow",
        ],
        ["Teapot", "Mug", "Cup", "Pitcher", "Bowl", "Pot", "Kettle"],
    ),
    (
        "boxed_planar",
        [
            "Animal_Crossing_New_Leaf_Nintendo_3DS_Game",
            "5_HTP",
            "3D_Dollhouse_Sink",
        ],
        ["Nintendo", "Box", "Game", "Cereal", "Board", "Book", "Carton"],
    ),
    (
        "cylindrical_symmetric",
        [
            "Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White",
            "Ecoforms_Plant_Container_S14_Turquoise",
        ],
        ["Bottle", "Container", "Jar", "Can", "Vase", "Cup", "Pot", "Thermos"],
    ),
    (
        "multipart_complex",
        [
            "Razer_Abyssus_Essential_Ambidextrous_Gaming_Mouse",
            "Logitech_Wireless_Mouse_M325",
            "Sony_PlayStation_4_DualShock_4_Wireless_Controller",
        ],
        ["Mouse", "Backpack", "Bag", "Keyboard", "Headphone", "Stapler", "Clock", "Alarm", "Camera", "Hat"],
    ),
]


def load_and_normalize_gt_mesh(mesh_path: str | Path) -> trimesh.Trimesh:
    """Load any GSO .glb/.obj mesh, merge scene parts, convert Z-up->Y-up if needed, normalize to [-0.5, 0.5]."""
    loaded = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    else:
        mesh = loaded

    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) / 2.0
    mesh.apply_translation(-center)
    max_extent = float(np.max(mesh.extents))
    if max_extent > 1e-6:
        mesh.apply_scale(1.0 / max_extent)
    return mesh


class GSODatasetManager:
    """Downloads a diverse 10-12 object subset of Google Scanned Objects (GSO) with multi-source fallback."""

    HF_GLB_URL = "https://huggingface.co/datasets/hugging-3d/gso-objects/resolve/main/objects/{name}/model.glb"
    FUEL_LIST_URL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models?per_page=100&page={page}"
    FUEL_ZIP_URL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models/{name}/tip.zip"

    def __init__(self, dataset_dir: str | Path = "data/gso_benchmark") -> None:
        self.dataset_dir = Path(dataset_dir)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.dataset_dir / "manifest.json"

    def _fetch_fuel_catalog(self, max_pages: int = 4) -> List[str]:
        """Fetch verified model names directly from official Gazebo Fuel GoogleResearch catalog."""
        names: List[str] = []
        for page in range(1, max_pages + 1):
            try:
                r = requests.get(
                    self.FUEL_LIST_URL.format(page=page),
                    headers={"Accept": "application/json"},
                    timeout=15,
                )
                if r.status_code != 200:
                    break
                items = r.json()
                if not items:
                    break
                for item in items:
                    n = item.get("name")
                    if n:
                        names.append(str(n))
            except Exception:
                break
        return names

    def _download_single_object(self, name: str, obj_dir: Path) -> Tuple[Optional[Path], str, Optional[Path]]:
        """Try HuggingFace GLB first, then official Gazebo Fuel ZIP. Returns (mesh_path, source, thumb_path)."""
        obj_dir.mkdir(parents=True, exist_ok=True)
        gt_glb = obj_dir / "gt_mesh.glb"
        if gt_glb.is_file() and gt_glb.stat().st_size > 1024:
            return gt_glb, "cached", None

        # Source 1: HuggingFace hugging-3d/gso-objects self-contained GLB
        try:
            url = self.HF_GLB_URL.format(name=name)
            r = requests.get(url, stream=True, timeout=30)
            if r.status_code == 200:
                with open(gt_glb, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                if gt_glb.stat().st_size > 2048:
                    return gt_glb, "hf:hugging-3d/gso-objects", None
                gt_glb.unlink(missing_ok=True)
        except Exception:
            gt_glb.unlink(missing_ok=True)

        # Source 2: Official Gazebo Fuel ZIP
        try:
            url = self.FUEL_ZIP_URL.format(name=name)
            r = requests.get(url, stream=True, timeout=45)
            if r.status_code == 200:
                zip_path = obj_dir / "fuel.zip"
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                raw_dir = obj_dir / "fuel_raw"
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(raw_dir)
                zip_path.unlink(missing_ok=True)

                objs = list(raw_dir.rglob("*.obj"))
                thumbs = sorted(raw_dir.rglob("thumbnails/*.png"))
                thumb_path = thumbs[0] if thumbs else None
                if objs:
                    # Convert GSO Z-up OBJ -> normalized Y-up GLB for unified evaluation
                    mesh = load_and_normalize_gt_mesh(objs[0])
                    rot = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0])
                    mesh.apply_transform(rot)
                    mesh.export(str(gt_glb))
                    return gt_glb, "gazebo_fuel:GoogleResearch", thumb_path
        except Exception:
            pass

        return None, "failed", None

    def prepare_subset(self, num_objects: int = 12, input_size: int = 512) -> List[BenchmarkObject]:
        """Download and prepare a diverse `num_objects` GSO benchmark subset with canonical input images."""
        if self.manifest_path.is_file():
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if len(data) >= num_objects:
                return [BenchmarkObject(**item) for item in data[:num_objects]]

        catalog = self._fetch_fuel_catalog(max_pages=4)
        used_names: set[str] = set()
        selected: List[BenchmarkObject] = []
        per_cat_target = max(1, (num_objects + len(CURATED_CATEGORY_SPECS) - 1) // len(CURATED_CATEGORY_SPECS))

        for category, preferred, keywords in CURATED_CATEGORY_SPECS:
            if len(selected) >= num_objects:
                break
            candidates: List[str] = list(preferred)
            # Append live catalog matches for this category
            for cname in catalog:
                if cname in candidates or cname in used_names:
                    continue
                if any(kw.lower() in cname.lower() for kw in keywords):
                    candidates.append(cname)

            cat_count = 0
            for cand in candidates:
                if cat_count >= per_cat_target or len(selected) >= num_objects:
                    break
                if cand in used_names:
                    continue
                safe_id = f"{len(selected)+1:02d}_{category}_{cand[:28]}"
                safe_id = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in safe_id)
                obj_dir = self.dataset_dir / safe_id

                mesh_path, source, thumb_path = self._download_single_object(cand, obj_dir)
                if mesh_path is None:
                    continue

                try:
                    gt_mesh = load_and_normalize_gt_mesh(mesh_path)
                    # Re-export normalized unit-cube GT mesh cleanly
                    norm_glb = obj_dir / "gt_normalized.glb"
                    gt_mesh.export(str(norm_glb))

                    input_img_path = obj_dir / "input_view.png"
                    if thumb_path is not None and thumb_path.is_file():
                        Image.open(thumb_path).convert("RGB").resize((input_size, input_size), Image.Resampling.LANCZOS).save(
                            input_img_path
                        )
                    else:
                        pts, cols, nrms = sample_colored_asset(gt_mesh, num_samples=160_000)
                        rendered = render_points_perspective(
                            pts,
                            cols,
                            normals=nrms,
                            azimuth_deg=35.0,
                            elevation_deg=18.0,
                            distance=1.85,
                            image_size=input_size,
                            bg_color=(245, 245, 245),
                            splat_radius=2,
                            apply_shading=True,
                        )
                        Image.fromarray(rendered).save(input_img_path)

                    selected.append(
                        BenchmarkObject(
                            object_id=safe_id,
                            name=cand,
                            category=category,
                            gt_mesh_path=str(norm_glb),
                            input_image_path=str(input_img_path),
                            source=source,
                        )
                    )
                    used_names.add(cand)
                    cat_count += 1
                    print(f"[GSO {len(selected):02d}/{num_objects}] Hazır: {cand} ({category}, kaynak={source})")
                except Exception as exc:
                    print(f"[GSO Uyarı] {cand} işlenemedi: {exc}")

        self.manifest_path.write_text(
            json.dumps([o.to_dict() for o in selected], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return selected


def create_synthetic_benchmark_dataset(out_dir: str | Path, input_size: int = 512) -> List[BenchmarkObject]:
    """Create a 2-object textured synthetic 3D GT dataset for offline local testing & CI verification."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    objects: List[BenchmarkObject] = []

    # 1) Synthetic Mug-like Cylinder + Handle
    body = trimesh.creation.cylinder(radius=0.35, height=0.75, sections=48)
    body.visual.vertex_colors = np.tile(np.array([210, 55, 45, 255], dtype=np.uint8), (len(body.vertices), 1))
    handle = trimesh.creation.torus(major_radius=0.22, minor_radius=0.055, major_sections=32, minor_sections=16)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0]))
    handle.apply_translation([0.36, 0.0, 0.0])
    handle.visual.vertex_colors = np.tile(np.array([240, 240, 240, 255], dtype=np.uint8), (len(handle.vertices), 1))
    mug = trimesh.util.concatenate([body, handle])

    # 2) Synthetic Stacked Architectural Box + Dome
    base = trimesh.creation.box(extents=[0.9, 0.45, 0.65])
    base.visual.vertex_colors = np.tile(np.array([45, 110, 200, 255], dtype=np.uint8), (len(base.vertices), 1))
    top = trimesh.creation.icosphere(subdivisions=3, radius=0.28)
    top.apply_translation([0.0, 0.32, 0.0])
    top.visual.vertex_colors = np.tile(np.array([235, 175, 40, 255], dtype=np.uint8), (len(top.vertices), 1))
    arch = trimesh.util.concatenate([base, top])

    specs = [
        ("01_synthetic_mug", "Synthetic_Mug", "kitchen_concave", mug),
        ("02_synthetic_arch", "Synthetic_BoxDome", "boxed_planar", arch),
    ]

    for obj_id, name, cat, mesh in specs:
        obj_dir = root / obj_id
        obj_dir.mkdir(parents=True, exist_ok=True)
        center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0
        mesh.apply_translation(-center)
        mesh.apply_scale(1.0 / float(np.max(mesh.extents)))

        glb_path = obj_dir / "gt_normalized.glb"
        mesh.export(str(glb_path))

        pts, cols, nrms = sample_colored_asset(mesh, num_samples=100_000)
        img = render_points_perspective(
            pts,
            cols,
            normals=nrms,
            azimuth_deg=35.0,
            elevation_deg=18.0,
            distance=1.85,
            image_size=input_size,
            bg_color=(242, 244, 248),
            splat_radius=2,
            apply_shading=True,
        )
        img_path = obj_dir / "input_view.png"
        Image.fromarray(img).save(img_path)

        objects.append(
            BenchmarkObject(
                object_id=obj_id,
                name=name,
                category=cat,
                gt_mesh_path=str(glb_path),
                input_image_path=str(img_path),
                source="synthetic_offline",
            )
        )

    (root / "manifest.json").write_text(
        json.dumps([o.to_dict() for o in objects], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return objects
