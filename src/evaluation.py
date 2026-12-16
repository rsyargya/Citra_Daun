"""
evaluation.py — Modul evaluasi kuantitatif terhadap anotasi manual (ground truth).

Tanggung jawab:
- Perhitungan Intersection over Union (IoU) untuk masker daun dan masker kerusakan
- Perhitungan Koefisien Dice untuk masker daun dan masker kerusakan
- Perhitungan Mean Absolute Error (MAE) persentase kerusakan dalam poin persentase
- Penanganan kasus khusus (kedua masker kosong -> skor 1.0; salah satu kosong -> 0.0)

Aturan Evaluasi (PRD §11.2):
- IoU = |Mask_aplikasi ∩ Mask_manual| / |Mask_aplikasi ∪ Mask_manual|
- Dice = 2 * |Mask_aplikasi ∩ Mask_manual| / (|Mask_aplikasi| + |Mask_manual|)
- MAE = (1/N) * Σ |P_aplikasi,i - P_manual,i|
"""

import numpy as np
import cv2
from typing import Dict, Any, List, Optional, Tuple


def calculate_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> float:
    """
    Hitung Intersection over Union (IoU) antara masker prediksi dan acuan manual.

    Args:
        pred_mask: Masker biner hasil aplikasi uint8 (0 atau 255).
        gt_mask: Masker biner acuan manual uint8 (0 atau 255).

    Returns:
        float: Skor IoU antara 0.0 hingga 1.0.
    """
    if pred_mask is None or gt_mask is None:
        return 0.0

    # Pastikan dimensi sama
    if pred_mask.shape != gt_mask.shape:
        return 0.0

    bin_pred = pred_mask > 0
    bin_gt = gt_mask > 0

    intersection = np.logical_and(bin_pred, bin_gt).sum()
    union = np.logical_or(bin_pred, bin_gt).sum()

    # Kasus kedua masker sama-sama kosong (misal foto kontrol tanpa kerusakan)
    if union == 0:
        return 1.0

    return float(intersection / union)


def calculate_dice(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> float:
    """
    Hitung Koefisien Dice (F1-score) antara masker prediksi dan acuan manual.

    Args:
        pred_mask: Masker biner hasil aplikasi uint8 (0 atau 255).
        gt_mask: Masker biner acuan manual uint8 (0 atau 255).

    Returns:
        float: Skor Dice antara 0.0 hingga 1.0.
    """
    if pred_mask is None or gt_mask is None:
        return 0.0

    if pred_mask.shape != gt_mask.shape:
        return 0.0

    bin_pred = pred_mask > 0
    bin_gt = gt_mask > 0

    intersection = np.logical_and(bin_pred, bin_gt).sum()
    total_elements = bin_pred.sum() + bin_gt.sum()

    # Kasus kedua masker sama-sama kosong
    if total_elements == 0:
        return 1.0

    return float((2.0 * intersection) / total_elements)


def evaluate_single_image(
    pred_leaf_mask: np.ndarray,
    pred_damage_mask: np.ndarray,
    gt_leaf_mask: np.ndarray,
    gt_damage_mask: np.ndarray,
    pred_percentage: Optional[float],
) -> Dict[str, Any]:
    """
    Evaluasi metrik lengkap untuk satu citra terhadap masker acuan manual.

    Args:
        pred_leaf_mask: Masker daun hasil aplikasi.
        pred_damage_mask: Masker kerusakan hasil aplikasi.
        gt_leaf_mask: Masker daun acuan manual.
        gt_damage_mask: Masker kerusakan acuan manual.
        pred_percentage: Persentase kerusakan hasil aplikasi (0 - 100).

    Returns:
        Dict metrik evaluasi:
        - leaf_iou: float
        - leaf_dice: float
        - damage_iou: float
        - damage_dice: float
        - manual_percentage: Optional[float]
        - absolute_error: Optional[float]
    """
    leaf_iou = calculate_iou(pred_leaf_mask, gt_leaf_mask)
    leaf_dice = calculate_dice(pred_leaf_mask, gt_leaf_mask)

    damage_iou = calculate_iou(pred_damage_mask, gt_damage_mask)
    damage_dice = calculate_dice(pred_damage_mask, gt_damage_mask)

    # Hitung persentase manual
    gt_leaf_pixels = int((gt_leaf_mask > 0).sum())
    gt_damage_pixels = int((gt_damage_mask > 0).sum())

    manual_percentage = None
    abs_error = None

    if gt_leaf_pixels > 0:
        manual_percentage = round((gt_damage_pixels / gt_leaf_pixels) * 100.0, 2)
        if pred_percentage is not None:
            abs_error = round(abs(pred_percentage - manual_percentage), 2)

    return {
        "leaf_iou": round(leaf_iou, 4),
        "leaf_dice": round(leaf_dice, 4),
        "damage_iou": round(damage_iou, 4),
        "damage_dice": round(damage_dice, 4),
        "manual_percentage": manual_percentage,
        "absolute_error": abs_error,
    }


def calculate_batch_mae(absolute_errors: List[float]) -> Optional[float]:
    """
    Hitung Mean Absolute Error (MAE) dari daftar absolute error per citra.

    Args:
        absolute_errors: Daftar selisih absolut persentase (|P_app - P_manual|).

    Returns:
        Optional[float]: Rata-rata MAE dalam poin persentase, atau None jika kosong.
    """
    valid_errors = [e for e in absolute_errors if e is not None]
    if not valid_errors:
        return None
    return round(float(np.mean(valid_errors)), 2)

