#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = PROJECT_ROOT / ".venv311" / "bin" / "python"
MPLCONFIGDIR = PROJECT_ROOT / ".cache" / "matplotlib"

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)


def maybe_reexec_into_venv() -> None:
    if not VENV_PYTHON.exists():
        return

    current_python = Path(sys.executable).resolve()
    target_python = VENV_PYTHON.resolve()
    if current_python == target_python:
        return

    os.execv(str(target_python), [str(target_python), __file__, *sys.argv[1:]])


maybe_reexec_into_venv()

import cv2
import img2pdf
import numpy as np
from PIL import Image


_ALIGNER = None
_ALIGNER_KEY = None


def load_aligner(model_type: str, model_cfg: str):
    global _ALIGNER, _ALIGNER_KEY

    key = (model_type, model_cfg)
    if _ALIGNER is not None and _ALIGNER_KEY == key:
        return _ALIGNER

    import docaligner

    _ALIGNER = docaligner.DocAligner(model_type=model_type, model_cfg=model_cfg)
    _ALIGNER_KEY = key
    return _ALIGNER


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Document preprocessing only: render, perspective correction, cleanup, debug dumps."
    )
    parser.add_argument("input_path", help="Input PDF or raster image")
    parser.add_argument("output_pdf", nargs="?", help="Output preprocessed PDF")
    parser.add_argument(
        "--debug-dir",
        help="Directory where every intermediate step will be saved",
    )
    parser.add_argument(
        "--render-dpi",
        type=int,
        default=300,
        help="Rasterization DPI for PDF input, default: 300",
    )
    parser.add_argument(
        "--model-type",
        choices=("point", "heatmap"),
        default="point",
        help="DocAligner model family, default: point",
    )
    parser.add_argument(
        "--model-cfg",
        default="lcnet050",
        help="DocAligner model config, default: lcnet050",
    )
    parser.add_argument(
        "--skip-rectify",
        action="store_true",
        help="Skip perspective correction and only run cleanup",
    )
    return parser


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem} preprocessed.pdf")


def default_debug_dir(output_pdf: Path) -> Path:
    return output_pdf.with_name(f"{output_pdf.stem}_debug")


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def save_image(path: Path, image: np.ndarray, dpi: tuple[float, float] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 2:
        pil_image = Image.fromarray(image)
    else:
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    save_kwargs = {}
    if dpi:
        save_kwargs["dpi"] = (round(float(dpi[0])), round(float(dpi[1])))
    pil_image.save(path, **save_kwargs)


def load_image(path: Path, fallback_dpi: int) -> tuple[np.ndarray, tuple[float, float]]:
    with Image.open(path) as image:
        dpi = image.info.get("dpi", (fallback_dpi, fallback_dpi))
        rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (float(dpi[0]), float(dpi[1]))


def render_pdf_to_images(pdf_path: Path, render_dir: Path, dpi: int) -> list[Path]:
    render_dir.mkdir(parents=True, exist_ok=True)
    pattern = render_dir / "render-%03d.png"
    run(
        [
            "gs",
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=png16m",
            f"-r{dpi}",
            f"-sOutputFile={pattern}",
            str(pdf_path),
        ]
    )
    return sorted(render_dir.glob("render-*.png"))


def order_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    diffs = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect


def polygon_is_usable(points: np.ndarray, width: int, height: int) -> bool:
    if points.shape != (4, 2):
        return False
    if not np.isfinite(points).all():
        return False

    ordered = order_points(points)
    area = abs(cv2.contourArea(ordered))
    if area < width * height * 0.2:
        return False

    margin_x = width * 0.25
    margin_y = height * 0.25
    if ordered[:, 0].min() < -margin_x or ordered[:, 0].max() > width + margin_x:
        return False
    if ordered[:, 1].min() < -margin_y or ordered[:, 1].max() > height + margin_y:
        return False
    return True


def expand_polygon(points: np.ndarray, width: int, height: int, scale: float) -> np.ndarray:
    center = points.mean(axis=0)
    expanded = center + (points - center) * scale
    expanded[:, 0] = np.clip(expanded[:, 0], 0, width - 1)
    expanded[:, 1] = np.clip(expanded[:, 1], 0, height - 1)
    return expanded.astype(np.float32)


def pad_rect_for_warp(
    points: np.ndarray,
    width: int,
    height: int,
    pad_x_ratio: float = 0.03,
    pad_top_ratio: float = 0.02,
    pad_bottom_ratio: float = 0.16,
) -> np.ndarray:
    rect = order_points(points)
    tl, tr, br, bl = rect

    horizontal = tr - tl
    vertical = bl - tl
    horizontal_len = max(np.linalg.norm(horizontal), 1.0)
    vertical_len = max(np.linalg.norm(vertical), 1.0)
    horizontal_unit = horizontal / horizontal_len
    vertical_unit = vertical / vertical_len

    pad_x = horizontal_len * pad_x_ratio
    pad_top = vertical_len * pad_top_ratio
    pad_bottom = vertical_len * pad_bottom_ratio

    padded = np.array(
        [
            tl - horizontal_unit * pad_x - vertical_unit * pad_top,
            tr + horizontal_unit * pad_x - vertical_unit * pad_top,
            br + horizontal_unit * pad_x + vertical_unit * pad_bottom,
            bl - horizontal_unit * pad_x + vertical_unit * pad_bottom,
        ],
        dtype=np.float32,
    )
    padded[:, 0] = np.clip(padded[:, 0], 0, width - 1)
    padded[:, 1] = np.clip(padded[:, 1], 0, height - 1)
    return padded


def polygon_for_warp(points: np.ndarray, width: int, height: int) -> np.ndarray:
    min_rect = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)))
    return pad_rect_for_warp(min_rect, width, height)


def warp_perspective(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points)
    tl, tr, br, bl = rect

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_right = np.linalg.norm(br - tr)
    height_left = np.linalg.norm(bl - tl)

    max_width = max(int(round(max(width_top, width_bottom))), 1)
    max_height = max(int(round(max(height_right, height_left))), 1)

    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def rectify_document(
    image: np.ndarray,
    model_type: str,
    model_cfg: str,
    skip_rectify: bool,
) -> tuple[np.ndarray, list[list[float]] | None, list[list[float]] | None]:
    if skip_rectify:
        return image.copy(), None, None

    aligner = load_aligner(model_type, model_cfg)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    polygon = np.asarray(aligner(rgb), dtype=np.float32)

    height, width = image.shape[:2]
    if not polygon_is_usable(polygon, width, height):
        return image.copy(), None, None

    warp_polygon = polygon_for_warp(polygon, width, height)
    warped = warp_perspective(image, warp_polygon)
    return warped, polygon.tolist(), warp_polygon.tolist()


def remove_black_border_fill(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray < 80).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = image.copy()
    height, width = gray.shape

    for label in range(1, count):
        x, y, w, h, area = stats[label]
        touches_border = x == 0 or y == 0 or x + w == width or y + h == height
        if touches_border and area > 0:
            cleaned[labels == label] = 255

    return cleaned


def to_grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def estimate_projection_skew_angle(gray: np.ndarray) -> float:
    sample = gray[::3, ::3]
    ys, xs = np.where(sample < 180)
    if xs.size < 500:
        return 0.0

    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)

    def score(angle_deg: float) -> int:
        radians = np.deg2rad(angle_deg)
        projected = np.round(xs * np.sin(radians) + ys * np.cos(radians)).astype(np.int32)
        bins = np.bincount(projected - projected.min())
        return int((bins * bins).sum())

    coarse_angles = np.arange(-5.0, 5.01, 0.25)
    coarse_best = max(coarse_angles, key=score)
    fine_angles = np.arange(coarse_best - 0.3, coarse_best + 0.31, 0.05)
    return float(max(fine_angles, key=score))


def normalize_line_angle(angle_deg: float) -> float:
    return float(((angle_deg + 90.0) % 180.0) - 90.0)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cutoff = weights.sum() * 0.5
    return float(values[np.searchsorted(np.cumsum(weights), cutoff)])


def detect_structural_lines(gray: np.ndarray) -> list[dict[str, float | tuple[int, int, int, int]]]:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
    min_length = max(240, int(round(gray.shape[1] * 0.18)))
    max_gap = max(20, int(round(gray.shape[1] * 0.015)))

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 1800,
        threshold=80,
        minLineLength=min_length,
        maxLineGap=max_gap,
    )
    if lines is None:
        return []

    candidates: list[dict[str, float | tuple[int, int, int, int]]] = []
    for raw_line in lines[:, 0]:
        x1, y1, x2, y2 = (int(value) for value in raw_line)
        angle = normalize_line_angle(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        length = float(np.hypot(x2 - x1, y2 - y1))
        if abs(angle) > 6.0 or length < min_length:
            continue
        candidates.append(
            {
                "segment": (x1, y1, x2, y2),
                "angle": angle,
                "length": length,
            }
        )
    return candidates


def render_structural_line_debug(
    gray: np.ndarray,
    candidates: list[dict[str, float | tuple[int, int, int, int]]],
    inlier_segments: set[tuple[int, int, int, int]],
    line_angle_deg: float | None,
    method_label: str,
) -> np.ndarray:
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for candidate in candidates:
        x1, y1, x2, y2 = candidate["segment"]  # type: ignore[assignment]
        color = (0, 180, 255)
        thickness = 1
        if candidate["segment"] in inlier_segments:
            color = (0, 180, 0)
            thickness = 2
        cv2.line(overlay, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    label = method_label
    if line_angle_deg is not None:
        label += f" | line angle {line_angle_deg:+.3f} deg"
    cv2.putText(
        overlay,
        label,
        (24, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def estimate_structural_skew_angle(
    gray: np.ndarray,
) -> tuple[float | None, np.ndarray, dict[str, float | int | str | None]]:
    candidates = detect_structural_lines(gray)
    if len(candidates) < 3:
        overlay = render_structural_line_debug(gray, candidates, set(), None, "structural lines unavailable")
        return None, overlay, {"candidate_count": len(candidates), "selected_count": len(candidates), "inlier_count": 0, "line_angle_deg": None}

    selected = candidates
    width = gray.shape[1]
    for ratio in (0.35, 0.30, 0.25, 0.20):
        subset = [
            candidate
            for candidate in candidates
            if float(candidate["length"]) >= width * ratio
        ]
        if len(subset) >= 3:
            selected = subset
            break

    angles = np.array([float(candidate["angle"]) for candidate in selected], dtype=np.float32)
    weights = np.array([float(candidate["length"]) for candidate in selected], dtype=np.float32)
    median = weighted_median(angles, weights)
    deviations = np.abs(angles - median)
    mad = weighted_median(deviations, weights)
    tolerance = max(0.25, float(mad) * 3.0)
    inlier_mask = deviations <= tolerance

    if not np.any(inlier_mask):
        overlay = render_structural_line_debug(gray, selected, set(), None, "structural lines rejected")
        return None, overlay, {"candidate_count": len(candidates), "selected_count": len(selected), "inlier_count": 0, "line_angle_deg": None}

    inlier_angles = angles[inlier_mask]
    inlier_weights = weights[inlier_mask]
    line_angle = float(np.average(inlier_angles, weights=inlier_weights))
    rotation_angle = line_angle
    if abs(rotation_angle) > 1.5:
        overlay = render_structural_line_debug(gray, selected, set(), line_angle, "structural lines rejected")
        return None, overlay, {"candidate_count": len(candidates), "selected_count": len(selected), "inlier_count": int(inlier_mask.sum()), "line_angle_deg": line_angle}

    inlier_segments = {
        candidate["segment"]  # type: ignore[misc]
        for candidate, keep in zip(selected, inlier_mask, strict=False)
        if keep
    }
    overlay = render_structural_line_debug(gray, selected, inlier_segments, line_angle, "structural line deskew")
    return (
        rotation_angle,
        overlay,
        {
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "inlier_count": int(inlier_mask.sum()),
            "line_angle_deg": line_angle,
        },
    )


def estimate_deskew_angle(
    gray: np.ndarray,
) -> tuple[float, np.ndarray, dict[str, float | int | str | None]]:
    structural_angle, structural_debug, structural_meta = estimate_structural_skew_angle(gray)
    if structural_angle is not None:
        return (
            0.0 if abs(structural_angle) < 0.05 else float(structural_angle),
            structural_debug,
            {"method": "structural_hough", **structural_meta},
        )

    projection_angle = estimate_projection_skew_angle(gray)
    if abs(projection_angle) > 1.5:
        projection_angle = 0.0
    projection_angle = 0.0 if abs(projection_angle) < 0.05 else float(projection_angle)
    projection_debug = render_structural_line_debug(
        gray,
        [],
        set(),
        None,
        f"projection fallback | rot {projection_angle:+.3f} deg",
    )
    return projection_angle, projection_debug, {**structural_meta, "method": "projection_fallback", "selected_count": 0}


def rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.1:
        return image

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))

    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]

    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def normalize_background(gray: np.ndarray) -> np.ndarray:
    sigma = max(9, int(round(min(gray.shape[:2]) / 30)))
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = cv2.divide(gray, background, scale=255)
    return cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX)


def adaptive_binarize(gray: np.ndarray) -> np.ndarray:
    block_size = max(35, (min(gray.shape[:2]) // 16) | 1)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        15,
    )


def detect_dark_fill_mask(normalized: np.ndarray) -> np.ndarray:
    smoothed = cv2.GaussianBlur(normalized, (5, 5), 0)
    dark_mask = smoothed < 175

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        dark_mask.astype(np.uint8), connectivity=8
    )
    fill_mask = np.zeros_like(normalized, dtype=np.uint8)

    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area >= 150 and w >= 30 and h >= 8:
            fill_mask[labels == label] = 255

    return fill_mask


def preserve_dark_fills(binary: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    restored = binary.copy()
    restored[fill_mask > 0] = 0
    return restored


def build_hybrid_output(normalized: np.ndarray, binary: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    hybrid = binary.copy()
    hybrid[fill_mask > 0] = normalized[fill_mask > 0]
    return hybrid


def remove_small_components(binary: np.ndarray) -> np.ndarray:
    inverted = (255 - binary) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        inverted.astype(np.uint8), connectivity=8
    )
    cleaned = binary.copy()

    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area <= 6 or (area <= 12 and w <= 2 and h <= 2):
            cleaned[labels == label] = 255

    return cleaned


def trim_outer_margin(image: np.ndarray, margin: int = 8) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= margin * 2 or height <= margin * 2:
        return image
    return image[margin : height - margin, margin : width - margin]


def crop_dark_edge_artifacts(image: np.ndarray) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark_ratio_cols = (gray < 245).mean(axis=0)

    left = 0
    while left < len(dark_ratio_cols) // 8 and dark_ratio_cols[left] > 0.02:
        left += 1

    right = len(dark_ratio_cols) - 1
    while right > len(dark_ratio_cols) * 7 // 8 and dark_ratio_cols[right] > 0.02:
        right -= 1

    if right <= left:
        return image
    return image[:, left : right + 1]


def process_page(
    source_image_path: Path,
    page_dir: Path,
    render_dpi: int,
    model_type: str,
    model_cfg: str,
    skip_rectify: bool,
) -> Path:
    page_dir.mkdir(parents=True, exist_ok=True)
    for existing in page_dir.iterdir():
        if existing.is_file():
            existing.unlink()

    image_bgr, dpi = load_image(source_image_path, render_dpi)
    save_image(page_dir / "00-render.png", image_bgr, dpi)

    rectified, polygon, warp_polygon = rectify_document(
        image_bgr,
        model_type=model_type,
        model_cfg=model_cfg,
        skip_rectify=skip_rectify,
    )
    save_image(page_dir / "01-rectified.png", rectified, dpi)

    deskew_input = to_grayscale(remove_black_border_fill(rectified))
    deskew_angle, deskew_debug, deskew_meta = estimate_deskew_angle(deskew_input)
    save_image(page_dir / "01b-deskew-lines.png", deskew_debug, dpi)

    deskewed = rotate_image(rectified, deskew_angle)
    save_image(page_dir / "02-deskewed.png", deskewed, dpi)

    white_bg = remove_black_border_fill(deskewed)
    save_image(page_dir / "03-white-bg.png", white_bg, dpi)

    gray = to_grayscale(white_bg)
    save_image(page_dir / "04-grayscale.png", gray, dpi)

    normalized = normalize_background(gray)
    save_image(page_dir / "05-normalized.png", normalized, dpi)

    binary = adaptive_binarize(normalized)
    save_image(page_dir / "06-binarized.png", binary, dpi)

    dark_fill_mask = detect_dark_fill_mask(normalized)
    save_image(page_dir / "06b-dark-fill-mask.png", dark_fill_mask, dpi)

    fill_preserved = preserve_dark_fills(binary, dark_fill_mask)
    save_image(page_dir / "06c-fill-preserved.png", fill_preserved, dpi)

    denoised = remove_small_components(fill_preserved)
    save_image(page_dir / "07-denoised.png", denoised, dpi)

    hybrid = build_hybrid_output(normalized, denoised, dark_fill_mask)
    save_image(page_dir / "07b-hybrid-preview.png", hybrid, dpi)

    final_binary = trim_outer_margin(denoised, margin=24)
    final_binary = crop_dark_edge_artifacts(final_binary)
    save_image(page_dir / "08c-final-binary.png", final_binary, dpi)

    final_hybrid = trim_outer_margin(hybrid, margin=24)
    final_hybrid = crop_dark_edge_artifacts(final_hybrid)
    save_image(page_dir / "08b-final-hybrid.png", final_hybrid, dpi)

    final = trim_outer_margin(normalized, margin=24)
    final = crop_dark_edge_artifacts(final)
    save_image(page_dir / "08-final.png", final, dpi)

    metadata = {
        "source_image": str(source_image_path),
        "render_dpi": render_dpi,
        "input_size": list(image_bgr.shape[:2][::-1]),
        "rectified_size": list(rectified.shape[:2][::-1]),
        "deskew_angle_deg": deskew_angle,
        "deskew_method": deskew_meta["method"],
        "deskew_line_angle_deg": deskew_meta["line_angle_deg"],
        "deskew_line_candidate_count": deskew_meta["candidate_count"],
        "deskew_line_selected_count": deskew_meta["selected_count"],
        "deskew_line_inlier_count": deskew_meta["inlier_count"],
        "final_mode": "normalized_grayscale",
        "final_size": list(final.shape[:2][::-1]),
        "dpi": [dpi[0], dpi[1]],
        "predicted_polygon": polygon,
        "warp_polygon": warp_polygon,
        "skip_rectify": skip_rectify,
        "model_type": model_type,
        "model_cfg": model_cfg,
    }
    (page_dir / "meta.json").write_text(json.dumps(metadata, indent=2))
    return page_dir / "08-final.png"


def convert_images_to_pdf(images: list[Path], output_pdf: Path) -> None:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with output_pdf.open("wb") as handle:
        handle.write(img2pdf.convert([str(image) for image in images]))


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    input_path = Path(args.input_path).expanduser().resolve()
    if not input_path.exists():
        parser.error(f"Input file not found: {input_path}")

    output_pdf = (
        Path(args.output_pdf).expanduser().resolve()
        if args.output_pdf
        else default_output_path(input_path)
    )
    debug_dir = (
        Path(args.debug_dir).expanduser().resolve()
        if args.debug_dir
        else default_debug_dir(output_pdf)
    )
    debug_dir.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() == ".pdf":
        render_dir = debug_dir / "rendered_pages"
        source_pages = render_pdf_to_images(input_path, render_dir, args.render_dpi)
    else:
        source_pages = [input_path]

    final_pages: list[Path] = []
    for index, source_page in enumerate(source_pages, start=1):
        page_dir = debug_dir / f"page-{index:03d}"
        final_page = process_page(
            source_image_path=source_page,
            page_dir=page_dir,
            render_dpi=args.render_dpi,
            model_type=args.model_type,
            model_cfg=args.model_cfg,
            skip_rectify=args.skip_rectify,
        )
        final_pages.append(final_page)

    convert_images_to_pdf(final_pages, output_pdf)
    print(output_pdf)
    print(debug_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
