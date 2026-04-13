"""Core image quality analysis engine.

Wraps the low-level signal computation into a single function that returns
a dictionary of named metrics. All downstream decision logic lives in rules.py.
"""

from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def detect_image_quality(image_array: np.ndarray) -> Dict[str, Any]:
    """Compute image quality metrics from an RGB numpy array.

    The function analyses sharpness, noise, pixelation, exposure, resolution,
    and compression artifacts. Results are returned as a plain dictionary of
    numeric scores (0–100, higher = better) plus a list of raw issue tokens.

    Args:
        image_array: A uint8 numpy array in RGB format with shape (H, W, 3)
                     or (H, W) for grayscale.

    Returns:
        A dictionary with keys:
            blur_score, noise_score, pixelation_score, exposure_score,
            resolution_score, compression_score, overall_score (all 0–100),
            issues (list[str]), dimensions (str "WxH").
        On failure returns a safe fallback dict with overall_score=0.
    """
    try:
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array

        quality_metrics: Dict[str, Any] = {}
        issues = []

        height, width = gray.shape
        total_pixels = float(height * width)
        gray_float = gray.astype(np.float64)
        gray_std = float(np.std(gray_float))
        gray_mean = float(np.mean(gray_float))

        # ── 1. Blur (Laplacian variance + Tenengrad, normalised by texture) ──
        lap = cv2.Laplacian(gray_float, cv2.CV_64F)
        lap_var = float(lap.var())
        sobel_x = cv2.Sobel(gray_float, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_float, cv2.CV_64F, 0, 1, ksize=3)
        tenengrad = np.hypot(sobel_x, sobel_y)
        ten_var = float(tenengrad.var())
        texture_var = float(np.var(gray_float)) + 1e-6
        lap_norm = lap_var / texture_var
        ten_norm = ten_var / texture_var
        blur_index = 0.5 * lap_norm + 0.5 * ten_norm

        # Depth-of-field guard: intentional subject blur shouldn't penalise
        center_h, center_w = height // 2, width // 2
        center_size = min(height, width) // 3
        y1 = max(0, center_h - center_size // 2)
        y2 = min(height, center_h + center_size // 2)
        x1 = max(0, center_w - center_size // 2)
        x2 = min(width, center_w + center_size // 2)

        center_sharpness = float(np.mean(lap[y1:y2, x1:x2])) + float(
            np.mean(tenengrad[y1:y2, x1:x2])
        )
        edge_regions = [r for r in [
            lap[:y1, :] if y1 > 0 else None,
            lap[y2:, :] if y2 < height else None,
            lap[:, :x1] if x1 > 0 else None,
            lap[:, x2:] if x2 < width else None,
        ] if r is not None]

        if edge_regions:
            edge_sharpness = float(np.mean([np.mean(r) for r in edge_regions]))
            dof_ratio = center_sharpness / (edge_sharpness + 1e-6)
            if dof_ratio > 2.0:
                blur_index *= 1.3

        blur_score = max(0.0, min(100.0, (blur_index / 1.2) * 100.0))
        if blur_score < 40:
            issues.append("blur")
        quality_metrics["blur_score"] = float(round(blur_score, 1))

        # ── 2. Noise (resolution-aware SNR + high-pass residual) ──
        hp_kernel = np.array(
            [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64
        )
        residual = cv2.filter2D(
            gray_float, -1, hp_kernel, borderType=cv2.BORDER_REFLECT
        )
        resolution_factor = min(2.0, max(0.5, total_pixels / 500_000.0))

        edges_mask = cv2.Canny(gray.astype(np.uint8), 50, 150) == 0
        mean_blur = cv2.blur(gray_float, (5, 5))
        sqmean = cv2.blur(gray_float * gray_float, (5, 5))
        local_var = np.maximum(0.0, sqmean - mean_blur * mean_blur)
        texture_threshold = 50.0 * resolution_factor
        flats_mask = (local_var < texture_threshold) & edges_mask

        residual_std = (
            float(np.std(residual[flats_mask]))
            if np.any(flats_mask)
            else float(np.std(residual))
        )
        snr = (gray_mean + 1e-6) / (gray_std + 1e-6)
        contrast_ratio = gray_std / (gray_mean + 1e-6)
        snr_score = max(
            0.0,
            min(100.0, (snr / (8.0 if contrast_ratio > 0.3 else 10.0)) * 100.0),
        )
        residual_threshold = 50.0 * resolution_factor
        residual_penalty = max(
            0.0, min(100.0, (residual_std / residual_threshold) * 100.0)
        )
        noise_score = max(
            0.0, min(100.0, 0.7 * snr_score + 0.3 * (100.0 - residual_penalty))
        )
        noise_threshold = max(25.0, 35.0 - (resolution_factor - 1.0) * 10.0)
        if noise_score < noise_threshold:
            issues.append("noise")
        quality_metrics["noise_score"] = float(round(noise_score, 1))

        # ── 3. Pixelation (FFT grid energy + edge density + SSIM round-trip) ──
        max_side = 512
        scale = max(1.0, max(height, width) / max_side)
        small = (
            cv2.resize(
                gray_float,
                (int(round(width / scale)), int(round(height / scale))),
                interpolation=cv2.INTER_AREA,
            )
            if scale > 1.0
            else gray_float
        )
        f = np.fft.fftshift(np.fft.fft2(small))
        mag = np.abs(f)
        h, w = small.shape
        cy, cx = h // 2, w // 2
        low_radius = max(3, int(0.02 * min(h, w)))
        yy, xx = np.ogrid[:h, :w]
        mask_low = (yy - cy) ** 2 + (xx - cx) ** 2 <= low_radius ** 2
        mag_filt = mag.copy()
        mag_filt[mask_low] = 0

        band_radius = max(1, int(0.01 * min(h, w)))
        grid_energy = 0.0
        for k in (1, 2, 3):
            for bx, by in [(int(round(w / 8.0 * k)), 0), (0, int(round(h / 8.0 * k)))]:
                if bx:
                    grid_energy += float(mag_filt[:, max(0, cx - bx - band_radius):min(w, cx - bx + band_radius)].sum())
                    grid_energy += float(mag_filt[:, max(0, cx + bx - band_radius):min(w, cx + bx + band_radius)].sum())
                if by:
                    grid_energy += float(mag_filt[max(0, cy - by - band_radius):min(h, cy - by + band_radius), :].sum())
                    grid_energy += float(mag_filt[max(0, cy + by - band_radius):min(h, cy + by + band_radius), :].sum())

        total_hf_energy = float(mag_filt.sum()) + 1e-6
        grid_ratio = grid_energy / total_hf_energy

        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        edge_density = float(np.sum(edges > 0) / total_pixels)

        pixelation_penalty = max(0.0, min(100.0, (grid_ratio / 0.3) * 100.0))
        try:
            up2 = cv2.resize(
                gray.astype(np.uint8),
                (width * 2, height * 2),
                interpolation=cv2.INTER_CUBIC,
            )
            down2 = cv2.resize(up2, (width, height), interpolation=cv2.INTER_AREA)
            ssim_val = float(ssim(gray.astype(np.uint8), down2, data_range=255))
        except Exception:
            ssim_val = 1.0

        ssim_change = 1.0 - ssim_val
        if edge_density < 0.06 and grid_ratio > 0.12 and ssim_change > 0.15:
            issues.append("pixelation")
        else:
            pixelation_penalty *= 0.5
        pixelation_score = max(0.0, min(100.0, 100.0 - pixelation_penalty))
        quality_metrics["pixelation_score"] = float(round(pixelation_score, 1))

        # ── 4. Exposure (histogram + entropy + contrast + clipping) ──
        hist, _ = np.histogram(gray, bins=256, range=(0, 256))
        hist = hist.astype(np.float64)
        hist /= hist.sum() + 1e-6
        dark_pixels = float(np.sum(hist[:85]))
        mid_pixels = float(np.sum(hist[85:170]))
        bright_pixels = float(np.sum(hist[170:]))
        very_bright_pixels = float(np.sum(hist[200:]))
        white_bg = very_bright_pixels > 0.4

        exposure_score = 100.0
        if dark_pixels > 0.60:
            issues.append("underexposed")
            exposure_score = max(0.0, 100.0 - (dark_pixels - 0.50) * 200.0)
        elif bright_pixels > 0.60:
            if white_bg:
                if bright_pixels > 0.80:
                    issues.append("overexposed")
                    exposure_score = max(0.0, 100.0 - (bright_pixels - 0.70) * 150.0)
                else:
                    exposure_score = max(80.0, 100.0 - (bright_pixels - 0.60) * 50.0)
            else:
                issues.append("overexposed")
                exposure_score = max(0.0, 100.0 - (bright_pixels - 0.50) * 200.0)
        elif mid_pixels < 0.25:
            exposure_score = max(0.0, mid_pixels * 400.0)

        nz = hist[hist > 0]
        entropy = float(-(nz * np.log2(nz)).sum() / np.log2(256))
        entropy_score = max(0.0, min(100.0, entropy * 100.0))
        contrast_score = max(0.0, min(100.0, (gray_std / 255.0) * 100.0))

        zeros_frac = float(np.mean(gray == 0))
        fulls_frac = float(np.mean(gray == 255))
        clip_frac = zeros_frac + fulls_frac
        if clip_frac > 0.15:
            issues.append("clipped")
            exposure_score = min(
                exposure_score, max(0.0, 100.0 - (clip_frac - 0.10) * 300.0)
            )

        exposure_combined = (
            0.5 * exposure_score + 0.25 * entropy_score + 0.25 * contrast_score
        )
        quality_metrics["exposure_score"] = float(round(exposure_combined, 1))

        # ── 5. Resolution ──
        if total_pixels < 100_000:
            issues.append("low_resolution")
            resolution_score = max(0.0, (total_pixels / 100_000.0) * 100.0)
        elif total_pixels < 400_000:
            resolution_score = 80.0
        else:
            resolution_score = 100.0

        aspect_ratio = max(width / float(height), height / float(width))
        if aspect_ratio > 3.0:
            penalty = min(30.0, (aspect_ratio - 3.0) * 10.0)
            resolution_score = max(0.0, resolution_score - penalty)

        if resolution_score > 80.0 and quality_metrics["blur_score"] < 50.0:
            resolution_score = min(resolution_score, quality_metrics["blur_score"] + 20.0)
        quality_metrics["resolution_score"] = float(round(resolution_score, 1))

        # ── 6. Compression artifacts (8×8 border blockiness) ──
        block = 8
        vb = sum(
            float(np.sum(np.abs(gray_float[:, x - 1] - gray_float[:, x % width])))
            for x in range(block, width, block)
        )
        hb = sum(
            float(np.sum(np.abs(gray_float[y - 1, :] - gray_float[y % height, :])))
            for y in range(block, height, block)
        )
        border_energy = vb + hb
        intra_h = float(np.sum(np.abs(gray_float[:, 1:] - gray_float[:, :-1]))) + 1e-6
        intra_v = float(np.sum(np.abs(gray_float[1:, :] - gray_float[:-1, :]))) + 1e-6
        blockiness_ratio = border_energy / (intra_h + intra_v)
        compression_score = max(
            0.0, min(100.0, 100.0 - (blockiness_ratio / 0.12) * 100.0)
        )

        if entropy_score < 20.0:
            # Flat/solid image – blockiness metrics are unreliable
            compression_score = 100.0
            issues = [i for i in issues if i != "compression_artifacts"]
        elif compression_score < 50.0:
            issues.append("compression_artifacts")
        quality_metrics["compression_score"] = float(round(compression_score, 1))

        # ── Post-processing adjustments ──
        # Tiny images: relax metrics that are unreliable at small sizes
        if min(height, width) < 128:
            quality_metrics["blur_score"] = float(
                max(quality_metrics["blur_score"], 40.0)
            )
            quality_metrics["exposure_score"] = float(
                max(quality_metrics["exposure_score"], 40.0)
            )
            issues = [i for i in issues if i not in ("underexposed", "overexposed")]

        # Flat backgrounds: low entropy images shouldn't be flagged as blurry
        if entropy_score < 30.0:
            prev_blur = quality_metrics["blur_score"]
            quality_metrics["blur_score"] = float(max(prev_blur, 60.0))
            if prev_blur < 60.0 and "blur" in issues and quality_metrics["blur_score"] >= 60.0:
                issues = [i for i in issues if i != "blur"]

        # ── Overall weighted score ──
        weights = {
            "blur_score": 0.25,
            "resolution_score": 0.25,
            "exposure_score": 0.15,
            "noise_score": 0.15,
            "compression_score": 0.15,
            "pixelation_score": 0.05,
        }
        overall_score = sum(quality_metrics[k] * v for k, v in weights.items())
        quality_metrics["overall_score"] = round(float(overall_score), 1)
        quality_metrics["issues"] = issues
        quality_metrics["dimensions"] = f"{width}x{height}"

        return quality_metrics

    except Exception as exc:
        return {
            "overall_score": 0.0,
            "issues": ["analysis_failed"],
            "error": str(exc),
            "blur_score": 0.0,
            "noise_score": 0.0,
            "pixelation_score": 0.0,
            "exposure_score": 0.0,
            "resolution_score": 0.0,
            "compression_score": 0.0,
            "dimensions": "0x0",
        }
