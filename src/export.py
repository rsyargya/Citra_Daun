"""
export.py — Modul ekspor hasil analisis citra tunggal dan batch.

Tanggung jawab:
- Menyusun ringkasan metrik dan parameter pemrosesan ke format CSV
- Mengonversi citra visualisasi overlay ke format PNG siap unduh
- Menyediakan fungsi unduhan yang aman dan konsisten
"""

import io
import csv
import zipfile
import datetime
import cv2
import numpy as np
from typing import Dict, Any, Optional


def create_single_result_csv(
    metadata: Dict[str, Any],
    measurement: Dict[str, Any],
    pipeline_params: Dict[str, Any],
) -> str:
    """
    Format hasil analisis satu citra ke format CSV string.

    Args:
        metadata: Metadata citra (nama file, dimensi asli, dll).
        measurement: Hasil pengukuran (piksel daun, kerusakan, persentase).
        pipeline_params: Ringkasan parameter yang digunakan saat pemrosesan.

    Returns:
        str: Konten CSV string dengan header.
    """
    output = io.StringIO()
    writer = csv.writer(output)

    # Header CSV
    headers = [
        "timestamp",
        "file_name",
        "original_width",
        "original_height",
        "processed_width",
        "processed_height",
        "leaf_pixels",
        "damage_pixels",
        "damage_percentage",
        "is_valid",
        "background_profile",
        "kernel_shape",
        "kernel_size",
        "notes",
    ]
    writer.writerow(headers)

    # Nilai baris
    timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = [
        timestamp_str,
        metadata.get("file_name", ""),
        metadata.get("original_width", ""),
        metadata.get("original_height", ""),
        pipeline_params.get("processed_width", ""),
        pipeline_params.get("processed_height", ""),
        measurement.get("leaf_pixels", 0),
        measurement.get("damage_pixels", 0),
        measurement.get("damage_percentage", ""),
        measurement.get("is_valid", False),
        pipeline_params.get("bg_profile_name", ""),
        pipeline_params.get("kernel_shape", ""),
        pipeline_params.get("kernel_size", ""),
        measurement.get("error_message", ""),
    ]
    writer.writerow(row)

    return output.getvalue()


def encode_image_to_png_bytes(rgb_image: np.ndarray) -> Optional[bytes]:
    """
    Encode citra RGB numpy ke bytes PNG untuk diunduh.

    Args:
        rgb_image: Citra dalam format RGB numpy.

    Returns:
        bytes: Data biner PNG, atau None jika gagal.
    """
    if rgb_image is None or rgb_image.size == 0:
        return None

    # OpenCV imencode membutuhkan format BGR
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    success, buffer = cv2.imencode(".png", bgr_image)

    if not success:
        return None

    return buffer.tobytes()


def create_pipeline_visualizations_zip(
    visualizations: Dict[str, np.ndarray],
    csv_report: str,
    base_name: str,
) -> bytes:
    """
    Kemas seluruh citra hasil visualisasi 7 tahap dan laporan CSV ke dalam satu file ZIP biner.

    Args:
        visualizations: Dictionary nama tahap -> numpy ndarray RGB.
        csv_report: String konten CSV laporan pengukuran.
        base_name: Nama dasar file (tanpa ekstensi).

    Returns:
        bytes: Data biner ZIP siap unduh.
    """
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Tulis CSV laporan
        zf.writestr(f"laporan_pengukuran_{base_name}.csv", csv_report)

        # 2. Tulis masing-masing citra tahap
        stage_order = [
            ("1_original_image", "vis_original", "original"),
            ("2_hsv_segmentation", "vis_hsv_segmentation", "hsv_segmentation"),
            ("3_leaf_mask", "vis_leaf_mask", "leaf_mask"),
            ("4_damage_mask", "vis_damage_mask", "damage_mask"),
            ("5_morphological_result", "vis_morphological_result", "morphological_result"),
            ("6_contour_detection", "vis_contour_detection", "contour_detection"),
            ("7_final_damage_overlay", "vis_final_damage_overlay", "final_damage_overlay"),
        ]

        for file_prefix, key1, key2 in stage_order:
            img = visualizations.get(key1)
            if img is None:
                img = visualizations.get(key2)
            if img is not None and isinstance(img, np.ndarray):
                png_bytes = encode_image_to_png_bytes(img)
                if png_bytes is not None:
                    zf.writestr(f"{file_prefix}_{base_name}.png", png_bytes)

    zip_buffer.seek(0)
    return zip_buffer.getvalue()


