"""
segmentation.py — Modul segmentasi citra berbasis warna HSV dan analisis siluet.

Tanggung jawab:
- Segmentasi latar belakang (background) berdasarkan profil warna (putih / biru)
- Pembentukan siluet daun utuh (leaf_mask) melalui inversi latar dan pengisian interior
- Segmentasi bercak kerusakan (damage_mask) berbasis rentang HSV cokelat dan kekuningan
- Pembatasan bercak agar MUTLAK berada di dalam siluet daun (damage_mask AND leaf_mask)

Prinsip Wajib (PRD §7.3 & §7.4):
- Masker daun BUKAN dibuat dari threshold warna hijau saja, melainkan dari
  keseluruhan siluet daun (foreground). Area bercak nekrotik, cokelat, maupun
  kuning di dalam kontur siluet daun HARUS tetap tercakup dalam masker daun.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional, List

from src.morphology import clean_mask, apply_opening, apply_closing, get_structuring_element
from src.contours import (
    find_external_contours,
    analyze_leaf_contours,
    create_mask_from_contour,
)


def segment_background(
    hsv_image: np.ndarray,
    h_min: int,
    h_max: int,
    s_min: int,
    s_max: int,
    v_min: int,
    v_max: int,
    include_letterbox_black: bool = False,
    black_v_max: int = 35,
) -> np.ndarray:
    """
    Buat masker biner latar belakang berdasarkan rentang HSV.

    Piksel yang masuk dalam rentang diberi nilai 255 (background),
    lainnya 0.

    Args:
        hsv_image: Citra dalam ruang warna HSV (H: 0-179, S: 0-255, V: 0-255).
        h_min, h_max: Batas Hue.
        s_min, s_max: Batas Saturation.
        v_min, v_max: Batas Value.
        include_letterbox_black: Jika True, margin hitam letterbox (V < black_v_max)
                                juga dikelompokkan sebagai latar belakang.
        black_v_max: Batas kecerahan Value untuk margin letterbox hitam.

    Returns:
        np.ndarray: Masker biner latar belakang uint8 (255 = latar).
    """
    lower = np.array([int(h_min), int(s_min), int(v_min)], dtype=np.uint8)
    upper = np.array([int(h_max), int(s_max), int(v_max)], dtype=np.uint8)
    bg_mask = cv2.inRange(hsv_image, lower, upper)

    if include_letterbox_black:
        black_mask = cv2.inRange(
            hsv_image,
            np.array([0, 0, 0], dtype=np.uint8),
            np.array([180, 255, int(black_v_max)], dtype=np.uint8),
        )
        bg_mask = cv2.bitwise_or(bg_mask, black_mask)

    return bg_mask


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """
    Tutup seluruh lubang interior di dalam objek biner menggunakan flood fill yang aman.

    Metode:
    1. Buat kanvas dengan padding 1 piksel di setiap sisi agar batas luar
       selalu terhubung sebagai background dari pojok (0, 0).
    2. Flood fill dari titik (0, 0).
    3. Inversi hasil flood fill unpadded untuk mendapatkan lubang interior.
    4. Gabungkan masker asli dengan lubang interior (operasi bitwise OR).

    Args:
        mask: Masker biner uint8 (255 = objek, 0 = background).

    Returns:
        np.ndarray: Masker biner dengan semua lubang interior terisi penuh.
    """
    if mask is None or mask.size == 0:
        return mask

    h, w = mask.shape[:2]
    # Padding 1 piksel di setiap sisi (H+2, W+2)
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:h + 1, 1:w + 1] = mask

    flood_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    flood_filled = padded.copy()

    # Flood fill dari titik (0, 0) yang pasti di luar objek
    cv2.floodFill(flood_filled, flood_mask, (0, 0), 255)

    # Ambil kembali ukuran asli (unpad)
    unpadded_flood = flood_filled[1:h + 1, 1:w + 1]
    inverted_flood = cv2.bitwise_not(unpadded_flood)

    # Gabungkan objek awal dengan lubang interior
    filled = cv2.bitwise_or(mask, inverted_flood)
    return filled


def segment_leaf(
    hsv_image: np.ndarray,
    bg_profile: Dict[str, Any],
    morph_config: Optional[Dict[str, Any]] = None,
    contour_config: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    """
    Segmentasi siluet daun utuh dari citra HSV.

    Langkah-langkah:
    1. Masker latar belakang (background) sesuai profil HSV (putih/biru).
    2. Inversi masker background untuk memperoleh kandidat foreground (daun).
    3. Pembersihan morfologi kandidat foreground.
    4. Ekstraksi kontur eksternal dan pemilihan objek terbesar sebagai daun utama.
    5. Pengarsiran penuh interior siluet (fill) sehingga seluruh area bercak,
       urat daun, dan jaringan berubah warna di dalam siluet tetap dihitung.
    6. Deteksi anomali (kontur terpotong tepi / multipel daun).

    Args:
        hsv_image: Citra dalam format HSV (H, W, 3).
        bg_profile: Konfigurasi profil latar belakang (h_min, h_max, s_min, dst).
        morph_config: Konfigurasi morfologi pembersihan siluet.
        contour_config: Konfigurasi ambang batas kontur dan toleransi.

    Returns:
        Tuple:
        - leaf_mask: Masker biner uint8 siluet daun utuh (255 = daun).
        - leaf_contour: Kontur daun utama (np.ndarray atau None).
        - warnings: List pesan peringatan anomali citra.
    """
    morph_cfg = morph_config or {}
    cnt_cfg = contour_config or {}

    h_min = bg_profile.get("h_min", 0)
    h_max = bg_profile.get("h_max", 180)
    s_min = bg_profile.get("s_min", 0)
    s_max = bg_profile.get("s_max", 50)
    v_min = bg_profile.get("v_min", 160)
    v_max = bg_profile.get("v_max", 255)
    include_letterbox_black = bg_profile.get("include_letterbox_black", False)
    black_v_max = bg_profile.get("black_v_max", 35)

    # 1. Masker background
    bg_mask = segment_background(
        hsv_image,
        h_min, h_max, s_min, s_max, v_min, v_max,
        include_letterbox_black=include_letterbox_black,
        black_v_max=black_v_max,
    )

    # 2. Inversi untuk mendapatkan kandidat foreground
    candidate_fg = cv2.bitwise_not(bg_mask)

    # 3. Pembersihan morfologi kandidat
    kernel_shape = morph_cfg.get("kernel_shape", "ellipse")
    kernel_size = morph_cfg.get("kernel_size", 5)
    open_iter = morph_cfg.get("open_iterations", 1)
    close_iter = morph_cfg.get("close_iterations", 2)

    cleaned_fg = clean_mask(
        candidate_fg,
        kernel_shape=kernel_shape,
        kernel_size=kernel_size,
        open_iterations=open_iter,
        close_iterations=close_iter,
    )

    # 4. Analisis kontur untuk memilih objek daun utama
    contours = find_external_contours(cleaned_fg)
    min_area_ratio = cnt_cfg.get("min_leaf_area_ratio", 0.01)
    contour_analysis = analyze_leaf_contours(
        contours,
        cleaned_fg.shape[:2],
        min_area_ratio=min_area_ratio,
        border_margin=cnt_cfg.get("border_margin", 2),
    )

    largest_contour = contour_analysis["largest_contour"]
    warnings = list(contour_analysis["warnings"])

    if largest_contour is None:
        empty_mask = np.zeros(cleaned_fg.shape[:2], dtype=np.uint8)
        return empty_mask, None, warnings

    # 5. Masker daun akhir: gambar kontur terluar terarsir penuh (filled).
    # Ini menjamin bercak cokelat/kuning di dalam siluet daun tidak terpotong.
    leaf_mask = create_mask_from_contour(cleaned_fg.shape[:2], largest_contour)

    # Tutup kemungkinan celah mikroskopis interior
    leaf_mask = fill_mask_holes(leaf_mask)

    return leaf_mask, largest_contour, warnings


def segment_damage(
    hsv_image: np.ndarray,
    leaf_mask: np.ndarray,
    damage_ranges: Dict[str, Dict[str, Any]],
    morph_config: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Segmentasi bercak kerusakan visual (cokelat dan kekuningan) di dalam daun.

    Langkah-langkah:
    1. Segmentasi tiap rentang bercak (misal brown_spot, yellowish_spot) dengan cv2.inRange.
    2. Gabungkan seluruh kandidat bercak menggunakan operasi OR logis.
    3. Batasi kandidat kerusakan HANYA di dalam siluet daun:
       damage_mask = candidate_damage AND leaf_mask
    4. Terapkan operasi morfologi (opening untuk membuang noise terisolasi,
       closing untuk merapatkan bercak).
    5. Masker akhir kembali di-AND dengan leaf_mask untuk memastikan tidak ada
       pelebaran morfologi yang meluber ke luar siluet daun.

    Args:
        hsv_image: Citra HSV (H, W, 3).
        leaf_mask: Masker siluet daun (uint8, 255 = daun).
        damage_ranges: Dictionary definisi rentang HSV (brown_spot, yellowish_spot).
        morph_config: Parameter morfologi (kernel_shape, kernel_size, iterasi).

    Returns:
        Tuple:
        - final_damage_mask: Masker biner kerusakan (uint8, 255 = rusak).
        - damage_contours: List kontur bercak kerusakan.
    """
    if leaf_mask is None or cv2.countNonZero(leaf_mask) == 0:
        empty_mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
        return empty_mask, []

    morph_cfg = morph_config or {}
    combined_damage_candidate = np.zeros(hsv_image.shape[:2], dtype=np.uint8)

    # 1 & 2. Segmentasi tiap rentang dan OR gabungan
    for range_name, params in damage_ranges.items():
        h_min = params.get("h_min", 0)
        h_max = params.get("h_max", 180)
        s_min = params.get("s_min", 0)
        s_max = params.get("s_max", 255)
        v_min = params.get("v_min", 0)
        v_max = params.get("v_max", 255)

        lower = np.array([int(h_min), int(s_min), int(v_min)], dtype=np.uint8)
        upper = np.array([int(h_max), int(s_max), int(v_max)], dtype=np.uint8)

        spot_mask = cv2.inRange(hsv_image, lower, upper)
        combined_damage_candidate = cv2.bitwise_or(
            combined_damage_candidate, spot_mask
        )

    # 3. Irisan mutlak dengan masker daun
    damage_in_leaf = cv2.bitwise_and(combined_damage_candidate, leaf_mask)

    # 4. Operasi morfologi pembersihan noise
    kernel_shape = morph_cfg.get("kernel_shape", "ellipse")
    kernel_size = morph_cfg.get("kernel_size", 3)
    open_iter = morph_cfg.get("open_iterations", 1)
    close_iter = morph_cfg.get("close_iterations", 1)

    cleaned_damage = clean_mask(
        damage_in_leaf,
        kernel_shape=kernel_shape,
        kernel_size=kernel_size,
        open_iterations=open_iter,
        close_iterations=close_iter,
    )

    # 5. Jaminan keamanan: irisan kembali dengan leaf_mask agar tidak bocor
    final_damage_mask = cv2.bitwise_and(cleaned_damage, leaf_mask)

    # Ekstraksi kontur komponen kerusakan
    damage_contours = find_external_contours(final_damage_mask)

    return final_damage_mask, damage_contours

