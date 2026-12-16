"""
visualization.py — Modul visualisasi hasil antara dan overlay kontur.

Tanggung jawab:
- Penggabungan visualisasi tahapan pipeline ke format RGB siap tampil
- Pembuatan overlay kontur daun (hijau) dan kerusakan (merah)
- Pembuatan panel komparasi berdampingan
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple

from src.preprocessing import convert_bgr_to_rgb
from src.contours import draw_contour_overlay


def mask_to_rgb(mask: np.ndarray, color_rgb: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """
    Ubah masker biner 1 kanal menjadi citra RGB 3 kanal untuk visualisasi.

    Args:
        mask: Masker biner uint8 (nilai 0 atau 255).
        color_rgb: Warna RGB untuk piksel bernilai 255 (default putih).

    Returns:
        np.ndarray: Citra RGB 3 kanal.
    """
    if mask is None:
        return np.zeros((100, 100, 3), dtype=np.uint8)

    rgb_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    bool_mask = mask > 0

    rgb_mask[bool_mask] = color_rgb
    return rgb_mask


def create_highlight_overlay(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    color_bgr: Tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Beri arsiran warna transparan (highlight) pada area masker di atas citra.

    Args:
        image_bgr: Citra BGR latar.
        mask: Masker area yang diarsir.
        color_bgr: Warna arsiran (BGR).
        alpha: Tingkat transparansi (0.0 - 1.0).

    Returns:
        np.ndarray: Citra BGR dengan arsiran transparan.
    """
    overlay = image_bgr.copy()
    if mask is None or cv2.countNonZero(mask) == 0:
        return overlay

    color_layer = np.zeros_like(image_bgr)
    color_layer[mask > 0] = color_bgr

    # Blend hanya pada area masker
    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, color_layer, alpha, 0)
    np.copyto(overlay, blended, where=(mask[:, :, None] > 0))

    return overlay


def generate_full_overlay(
    image_bgr: np.ndarray,
    leaf_contour: Optional[np.ndarray],
    damage_contours: List[np.ndarray],
    damage_mask: Optional[np.ndarray] = None,
    thickness: int = 2,
    highlight_damage: bool = True,
) -> np.ndarray:
    """
    Buat visualisasi komprehensif: kontur daun (hijau), kontur bercak (merah),
    dan arsiran transparan merah pada area bercak.

    Args:
        image_bgr: Citra BGR asli.
        leaf_contour: Kontur daun utama.
        damage_contours: List kontur bercak.
        damage_mask: Masker biner bercak untuk arsiran warna.
        thickness: Ketebalan garis kontur.
        highlight_damage: Apakah mengarsir transparan area bercak.

    Returns:
        np.ndarray: Citra RGB siap ditampilkan di Streamlit.
    """
    canvas = image_bgr.copy()

    # Highlight area kerusakan jika ada
    if highlight_damage and damage_mask is not None:
        canvas = create_highlight_overlay(
            canvas, damage_mask, color_bgr=(0, 0, 255), alpha=0.35
        )

    # Gambar garis kontur
    canvas = draw_contour_overlay(
        canvas,
        leaf_contour=leaf_contour,
        damage_contours=damage_contours,
        leaf_color=(0, 255, 0),    # Hijau
        damage_color=(0, 0, 255),  # Merah
        thickness=thickness,
    )

    return convert_bgr_to_rgb(canvas)

