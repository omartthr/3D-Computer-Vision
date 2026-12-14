"""Image preprocessing: background removal, centering, alpha mask & context crop."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from ai_engine.metrics import track_resources
from ai_engine.schemas import PreprocessConfig, PreprocessResult


class ImagePreprocessor:
    """Segments a single foreground object and prepares aligned 512x512 inputs."""

    def __init__(self, config: Optional[PreprocessConfig] = None) -> None:
        self.config = config or PreprocessConfig()
        self._session = None

    def _get_session(self):
        if self._session is None:
            from rembg import new_session

            self._session = new_session(self.config.rembg_model)
        return self._session

    @staticmethod
    def _crop_with_edge_padding(arr: np.ndarray, x0: int, y0: int, side: int, pad_mode: str = "edge") -> np.ndarray:
        """Crop a square [y0:y0+side, x0:x0+side] from HxW(xC) array with safe border padding."""
        h, w = arr.shape[:2]
        pad_left = max(0, -x0)
        pad_top = max(0, -y0)
        pad_right = max(0, (x0 + side) - w)
        pad_bottom = max(0, (y0 + side) - h)

        if any((pad_left, pad_top, pad_right, pad_bottom)):
            if arr.ndim == 3:
                pad_width = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
            else:
                pad_width = ((pad_top, pad_bottom), (pad_left, pad_right))
            if pad_mode == "constant":
                arr = np.pad(arr, pad_width, mode="constant", constant_values=0)
            else:
                arr = np.pad(arr, pad_width, mode="edge")
            x0 += pad_left
            y0 += pad_top

        return arr[y0 : y0 + side, x0 : x0 + side]

    def process(self, image_path: str | Path, output_dir: str | Path) -> PreprocessResult:
        """Run rembg segmentation and produce aligned RGBA, RGB-on-BG, context RGB, and mask."""
        from rembg import remove

        in_path = Path(image_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Girdi görüntüsü bulunamadı: {in_path}")

        out_dir = Path(output_dir) / "preprocessed"
        out_dir.mkdir(parents=True, exist_ok=True)

        with track_resources() as mon:
            pil_rgb = ImageOps.exif_transpose(Image.open(in_path)).convert("RGB")
            orig_w, orig_h = pil_rgb.size

            # Segment foreground object using rembg
            session = self._get_session()
            rgba_pil = remove(pil_rgb, session=session).convert("RGBA")

            rgba_np = np.array(rgba_pil)
            rgb_np = np.array(pil_rgb)
            alpha_np = rgba_np[:, :, 3]

            # Validate foreground detection
            fg_binary = alpha_np > self.config.alpha_threshold
            fg_pixels = int(fg_binary.sum())
            total_pixels = orig_w * orig_h
            coverage = fg_pixels / max(1, total_pixels)
            if coverage < 0.005:
                raise ValueError(
                    "Ön planda belirgin bir nesne tespit edilemedi "
                    f"(ön plan oranı: {coverage:.4f}). Lütfen tek ve net bir nesne fotoğrafı kullanın."
                )

            ys, xs = np.where(fg_binary)
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            bw = x_max - x_min + 1
            bh = y_max - y_min + 1

            # Build aligned square crop around foreground center so object fills foreground_ratio
            fg_ratio = max(0.2, min(0.98, self.config.foreground_ratio))
            crop_side = max(1, int(round(max(bw, bh) / fg_ratio)))
            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            crop_x0 = int(round(cx - crop_side / 2.0))
            crop_y0 = int(round(cy - crop_side / 2.0))

            rgba_crop = self._crop_with_edge_padding(rgba_np, crop_x0, crop_y0, crop_side, pad_mode="constant")
            ctx_crop = self._crop_with_edge_padding(rgb_np, crop_x0, crop_y0, crop_side, pad_mode="edge")

            size = self.config.target_size
            rgba_resized = Image.fromarray(rgba_crop, mode="RGBA").resize((size, size), Image.Resampling.LANCZOS)
            ctx_resized = Image.fromarray(ctx_crop, mode="RGB").resize((size, size), Image.Resampling.LANCZOS)

            # Composite onto solid background (TripoSR default: neutral gray 127,127,127)
            rgba_arr = np.array(rgba_resized, dtype=np.float32)
            alpha_f = rgba_arr[:, :, 3:4] / 255.0
            bg = np.array(self.config.bg_color, dtype=np.float32).reshape(1, 1, 3)
            comp_rgb = (rgba_arr[:, :, :3] * alpha_f + bg * (1.0 - alpha_f)).clip(0, 255).astype(np.uint8)
            rgb_on_bg_pil = Image.fromarray(comp_rgb, mode="RGB")

            # Clean binary mask: keep primary connected component(s) to eliminate isolated alpha speckles
            mask_u8 = (np.array(rgba_resized)[:, :, 3] > self.config.alpha_threshold).astype(np.uint8) * 255
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
            if num_labels > 2:
                areas = stats[1:, cv2.CC_STAT_AREA]
                max_area = int(areas.max())
                cleaned = np.zeros_like(mask_u8)
                for lbl_idx, area in enumerate(areas, start=1):
                    if area >= max(50, int(0.02 * max_area)):
                        cleaned[labels == lbl_idx] = 255
                if cleaned.sum() > 0:
                    mask_u8 = cleaned

            # Slightly erode mask to remove boundary halo in depth back-projection
            if self.config.mask_erosion_px > 0:
                k = 2 * self.config.mask_erosion_px + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                eroded = cv2.erode(mask_u8, kernel, iterations=1)
                if eroded.sum() > 0:
                    mask_u8 = eroded
            mask_pil = Image.fromarray(mask_u8, mode="L")

            rgba_path = out_dir / "rgba_centered.png"
            rgb_on_bg_path = out_dir / "rgb_on_bg.png"
            context_rgb_path = out_dir / "context_rgb.png"
            mask_path = out_dir / "mask.png"

            rgba_resized.save(rgba_path)
            rgb_on_bg_pil.save(rgb_on_bg_path)
            ctx_resized.save(context_rgb_path)
            mask_pil.save(mask_path)

        return PreprocessResult(
            input_path=str(in_path),
            original_size=(orig_w, orig_h),
            processed_size=(size, size),
            rgba_path=str(rgba_path),
            rgb_on_bg_path=str(rgb_on_bg_path),
            context_rgb_path=str(context_rgb_path),
            mask_path=str(mask_path),
            foreground_coverage=round(coverage, 4),
            bbox_xyxy=(x_min, y_min, x_max, y_max),
            elapsed_sec=round(mon.elapsed_sec, 4),
            peak_ram_mb=round(mon.peak_ram_mb, 2),
            rembg_model=self.config.rembg_model,
        )
