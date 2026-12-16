"""
contours.py — Modul ekstraksi, analisis, dan visualisasi kontur.

Tanggung jawab:
- Ekstraksi kontur eksternal dari masker biner (cv2.findContours)
- Seleksi kontur objek daun utama berdasarkan luas area terbesar
- Deteksi anomali: kontur menyentuh tepi frame (indikasi terpotong)
- Deteksi kontur ganda (indikasi lebih dari satu helai daun)
- Penggambaran kontur daun dan kontur bercak pada citra overlay

Catatan:
- Sesuai PRD §7.6: Luas utama tetap dihitung dari jumlah piksel biner masker,
  bukan penjumlahan cv2.contourArea(), agar tetap konsisten dengan grid piksel.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any


def find_external_contours(mask: np.ndarray) -> List[np.ndarray]:
    """
    Ekstraksi seluruh kontur eksternal dari masker biner.

    Args:
        mask: Masker biner uint8 (nilai 0 dan 255).

    Returns:
        List kontur (tiap kontur berupa np.ndarray koordinat titik).
    """
    if mask is None or mask.size == 0:
        return []

    # Pastikan masker berformat biner 8-bit
    binary_mask = (mask > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return list(contours)


def get_largest_contour(contours: List[np.ndarray]) -> Optional[np.ndarray]:
    """
    Ambil satu kontur dengan luas area terbesar.

    Args:
        contours: List kontur dari cv2.findContours.

    Returns:
        Kontur terbesar sebagai np.ndarray, atau None jika list kosong.
    """
    if not contours:
        return None

    return max(contours, key=cv2.contourArea)


def create_mask_from_contour(
    image_shape: Tuple[int, int], contour: Optional[np.ndarray]
) -> np.ndarray:
    """
    Buat masker biner berarsir penuh (filled) dari satu kontur tertutup.

    Args:
        image_shape: Dimensi (tinggi, lebar) citra keluaran.
        contour: Kontur yang akan digambar penuh (nilai 255).

    Returns:
        np.ndarray: Masker biner uint8 dengan bentuk terarsir putih (255).
    """
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    if contour is not None and len(contour) > 0:
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    return mask


def check_contour_touches_border(
    contour: Optional[np.ndarray],
    image_shape: Tuple[int, int],
    margin: int = 2,
) -> bool:
    """
    Periksa apakah kontur daun menyentuh batas tepi frame citra.
    Menyentuh batas tepi mengindikasikan daun terpotong (PRD §7.3).

    Args:
        contour: Kontur daun utama.
        image_shape: Dimensi (tinggi, lebar).
        margin: Jarak piksel dari tepi frame untuk toleransi deteksi.

    Returns:
        bool: True jika kontur menyentuh batas frame.
    """
    if contour is None or len(contour) == 0:
        return False

    height, width = image_shape[:2]

    # Ekstrak koordinat x dan y dari kontur
    points = contour.reshape(-1, 2)
    x = points[:, 0]
    y = points[:, 1]

    touches_left = np.any(x <= margin)
    touches_top = np.any(y <= margin)
    touches_right = np.any(x >= (width - 1 - margin))
    touches_bottom = np.any(y >= (height - 1 - margin))

    return bool(touches_left or touches_top or touches_right or touches_bottom)


def analyze_leaf_contours(
    contours: List[np.ndarray],
    image_shape: Tuple[int, int],
    min_area_ratio: float = 0.01,
    border_margin: int = 2,
) -> Dict[str, Any]:
    """
    Analisis kontur daun untuk memeriksa kelayakan sampel satu daun.

    Args:
        contours: List kontur eksternal dari masker kandidat daun.
        image_shape: Dimensi citra (H, W).
        min_area_ratio: Ambang batas luas kontur relatif terhadap luas citra
                        agar dianggap sebagai objek signifikan.
        border_margin: Toleransi batas frame.

    Returns:
        Dict berisi:
        - largest_contour: np.ndarray kontur daun utama
        - touches_border: bool
        - significant_count: int jumlah objek signifikan
        - warnings: List[str] pesan peringatan jika ada anomali
    """
    total_image_pixels = image_shape[0] * image_shape[1]
    min_area = total_image_pixels * min_area_ratio

    warnings = []
    largest = get_largest_contour(contours)

    if largest is None or cv2.contourArea(largest) < min_area:
        warnings.append("Tidak ditemukan objek siluet daun yang signifikan.")
        return {
            "largest_contour": None,
            "touches_border": False,
            "significant_count": 0,
            "warnings": warnings,
        }

    # Hitung objek signifikan lain (potensi multipel daun)
    significant_objects = [c for c in contours if cv2.contourArea(c) >= min_area]
    significant_count = len(significant_objects)
    if significant_count > 1:
        warnings.append(
            f"Terdeteksi {significant_count} objek besar dalam foto. "
            f"Protokol mengharuskan tepat satu daun per foto."
        )

    # Cek apakah daun menyentuh batas tepi frame
    touches_border = check_contour_touches_border(
        largest, image_shape, margin=border_margin
    )
    if touches_border:
        warnings.append(
            "Siluet daun menyentuh batas tepi foto. "
            "Daun kemungkinan terpotong sehingga estimasi luas dapat bias."
        )

    return {
        "largest_contour": largest,
        "touches_border": touches_border,
        "significant_count": significant_count,
        "warnings": warnings,
    }


def draw_contour_overlay(
    image: np.ndarray,
    leaf_contour: Optional[np.ndarray] = None,
    damage_contours: Optional[List[np.ndarray]] = None,
    leaf_color: Tuple[int, int, int] = (0, 255, 0),      # Hijau BGR
    damage_color: Tuple[int, int, int] = (0, 0, 255),    # Merah BGR
    thickness: int = 2,
) -> np.ndarray:
    """
    Buat visualisasi overlay kontur di atas citra asli (BGR).

    Args:
        image: Citra BGR latar.
        leaf_contour: Kontur siluet daun (digambar hijau).
        damage_contours: List kontur bercak kerusakan (digambar merah).
        leaf_color: Warna BGR kontur daun.
        damage_color: Warna BGR kontur kerusakan.
        thickness: Ketebalan garis kontur.

    Returns:
        np.ndarray: Citra BGR dengan overlay garis kontur.
    """
    overlay = image.copy()

    if leaf_contour is not None and len(leaf_contour) > 0:
        cv2.drawContours(overlay, [leaf_contour], -1, leaf_color, thickness)

    if damage_contours:
        cv2.drawContours(overlay, damage_contours, -1, damage_color, thickness)

    return overlay

