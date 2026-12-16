"""
dataset.py — Modul manajemen dataset, pembacaan metadata, dan pemrosesan batch.

Tanggung jawab:
- Pembacaan dan validasi kolom metadata.csv (PRD §9.4)
- Eksekusi pemrosesan citra secara berkelompok (batch processing) dengan parameter seragam
- Penanganan toleran terhadap file rusak / gagal tanpa menghentikan batch
- Penyusunan tabel ringkasan metrik dan ekspor rekap CSV batch
"""

import os
import io
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from src.image_io import load_image
from src.preprocessing import preprocess_image
from src.segmentation import segment_leaf, segment_damage
from src.measurement import calculate_damage_percentage
from src.contours import draw_contour_overlay
from src.evaluation import evaluate_single_image


# Kolom standar metadata dataset (PRD §9.4)
EXPECTED_METADATA_COLUMNS = [
    "image_id",
    "file_name",
    "plant_type",
    "sampling_group",
    "official_label",
    "split",
    "leaf_mask_file",
    "damage_mask_file",
    "capture_date",
    "notes",
]


def load_metadata_csv(file_or_path: Any) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """
    Muat metadata.csv dan periksa kelengkapan kolom minimum.

    Args:
        file_or_path: Path string atau objek file dari Streamlit uploader.

    Returns:
        Tuple:
        - df: DataFrame jika berhasil, None jika gagal
        - warnings: List peringatan mengenai kolom yang hilang atau format
    """
    warnings = []
    try:
        if isinstance(file_or_path, str):
            if not os.path.exists(file_or_path):
                return None, [f"File metadata '{file_or_path}' tidak ditemukan."]
            df = pd.read_csv(file_or_path)
        else:
            df = pd.read_csv(file_or_path)

        # Cek kolom penting
        if "file_name" not in df.columns:
            return None, ["Kolom wajib 'file_name' tidak ditemukan pada metadata.csv."]

        # Catat kolom standar yang absen sebagai info opsional
        missing_cols = [c for c in EXPECTED_METADATA_COLUMNS if c not in df.columns]
        if missing_cols:
            warnings.append(
                f"Kolom metadata opsional berikut tidak ada: {', '.join(missing_cols)}. "
                f"Aplikasi tetap dapat memproses citra."
            )

        return df, warnings

    except Exception as e:
        return None, [f"Gagal membaca file CSV metadata: {str(e)}"]


def process_single_batch_item(
    file_bytes: bytes,
    file_name: str,
    pipeline_params: Dict[str, Any],
    max_dimension: int = 1600,
    decimal_places: int = 2,
    gt_leaf_mask: Optional[np.ndarray] = None,
    gt_damage_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Proses satu citra dalam antrean batch dengan parameter pipeline yang konsisten.

    Args:
        file_bytes: Bytes data file.
        file_name: Nama file.
        pipeline_params: Parameter kalibrasi seragam (bg_profile, damage_ranges, morph_config).
        max_dimension: Batas sisi terpanjang resize.
        decimal_places: Pembulatan desimal persentase.
        gt_leaf_mask: Masker daun acuan manual jika tersedia.
        gt_damage_mask: Masker kerusakan acuan manual jika tersedia.

    Returns:
        Dict hasil pemrosesan lengkap per foto.
    """
    record: Dict[str, Any] = {
        "file_name": file_name,
        "status": "Gagal",
        "leaf_pixels": 0,
        "damage_pixels": 0,
        "damage_percentage": None,
        "error_message": "",
        "warnings": "",
        "leaf_iou": None,
        "leaf_dice": None,
        "damage_iou": None,
        "damage_dice": None,
        "manual_percentage": None,
        "absolute_error": None,
    }

    # 1. Baca dan validasi
    image, metadata, err = load_image(file_bytes, file_name)
    if image is None:
        record["error_message"] = f"Validasi gagal: {err}"
        return record

    # 2. Preprocessing
    resized_bgr, hsv_image, _ = preprocess_image(image, max_dimension=max_dimension)

    # 3. Segmentasi Daun
    leaf_mask, leaf_cnt, warnings = segment_leaf(
        hsv_image=hsv_image,
        bg_profile=pipeline_params["bg_profile"],
        morph_config=pipeline_params.get("morph_config"),
    )
    if warnings:
        record["warnings"] = "; ".join(warnings)

    # 4. Segmentasi Kerusakan
    damage_mask, _ = segment_damage(
        hsv_image=hsv_image,
        leaf_mask=leaf_mask,
        damage_ranges=pipeline_params["damage_ranges"],
        morph_config=pipeline_params.get("morph_config"),
    )

    # 5. Pengukuran
    measurement = calculate_damage_percentage(
        leaf_mask=leaf_mask,
        damage_mask=damage_mask,
        decimal_places=decimal_places,
    )

    record["leaf_pixels"] = measurement["leaf_pixels"]
    record["damage_pixels"] = measurement["damage_pixels"]
    record["damage_percentage"] = measurement["damage_percentage"]

    if measurement["is_valid"]:
        record["status"] = "Berhasil"
    else:
        record["error_message"] = measurement["error_message"]
        return record

    # 6. Evaluasi jika masker ground truth tersedia
    if gt_leaf_mask is not None and gt_damage_mask is not None:
        eval_metrics = evaluate_single_image(
            pred_leaf_mask=leaf_mask,
            pred_damage_mask=damage_mask,
            gt_leaf_mask=gt_leaf_mask,
            gt_damage_mask=gt_damage_mask,
            pred_percentage=measurement["damage_percentage"],
        )
        record.update(eval_metrics)

    return record


def generate_batch_summary_csv(results: List[Dict[str, Any]]) -> str:
    """
    Konversi list hasil batch menjadi format CSV string untuk diunduh.

    Args:
        results: List dictionary hasil per foto.

    Returns:
        str: Konten CSV string.
    """
    if not results:
        return ""

    df = pd.DataFrame(results)
    output = io.StringIO()
    df.to_csv(output, index=False)
    return output.getvalue()

