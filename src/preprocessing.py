"""
preprocessing.py — Modul preprocessing citra.

Tanggung jawab:
- Resize proporsional dengan batas sisi terpanjang
- Konversi ruang warna BGR → HSV
- TIDAK melakukan enhancement warna otomatis yang mengubah karakteristik
  bercak tanpa dicatat (sesuai PRD §7.2)

Catatan:
- Resize menjaga rasio aspek. Hanya dilakukan jika sisi terpanjang
  melebihi batas yang dikonfigurasi.
- Metode interpolasi default: cv2.INTER_AREA (optimal untuk downscaling).
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Any


# Mapping nama interpolasi ke konstanta OpenCV
_INTERPOLATION_MAP = {
    "INTER_AREA": cv2.INTER_AREA,
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
    "INTER_NEAREST": cv2.INTER_NEAREST,
}


def resize_proportional(
    image: np.ndarray,
    max_dimension: int = 1600,
    interpolation: str = "INTER_AREA",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Resize citra secara proporsional jika sisi terpanjang melebihi batas.

    Rasio aspek dijaga. Jika kedua sisi sudah ≤ max_dimension,
    citra dikembalikan tanpa perubahan.

    Args:
        image: Array BGR numpy (H, W, C).
        max_dimension: Batas sisi terpanjang dalam piksel.
        interpolation: Nama metode interpolasi OpenCV.

    Returns:
        Tuple (resized_image, resize_info).
        resize_info berisi: was_resized, original_size, new_size, scale_factor.
    """
    height, width = image.shape[:2]
    longest_side = max(height, width)

    resize_info = {
        "was_resized": False,
        "original_size": (width, height),
        "new_size": (width, height),
        "scale_factor": 1.0,
    }

    if longest_side <= max_dimension:
        return image, resize_info

    # Hitung faktor skala
    scale = max_dimension / longest_side
    new_width = int(width * scale)
    new_height = int(height * scale)

    # Pastikan dimensi minimal 1
    new_width = max(1, new_width)
    new_height = max(1, new_height)

    # Ambil metode interpolasi
    interp_flag = _INTERPOLATION_MAP.get(interpolation, cv2.INTER_AREA)

    resized = cv2.resize(image, (new_width, new_height), interpolation=interp_flag)

    resize_info["was_resized"] = True
    resize_info["new_size"] = (new_width, new_height)
    resize_info["scale_factor"] = scale

    return resized, resize_info


def convert_bgr_to_hsv(image: np.ndarray) -> np.ndarray:
    """
    Konversi citra dari ruang warna BGR ke HSV.

    Ruang warna HSV digunakan untuk segmentasi berbasis warna karena
    memisahkan informasi warna (Hue), kepekatan warna (Saturation),
    dan kecerahan (Value).

    Range OpenCV HSV:
    - Hue: 0-179
    - Saturation: 0-255
    - Value: 0-255

    Args:
        image: Array BGR numpy (H, W, 3).

    Returns:
        Array HSV numpy (H, W, 3).
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def convert_bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """
    Konversi citra dari BGR (OpenCV) ke RGB (untuk tampilan Streamlit/Matplotlib).

    Args:
        image: Array BGR numpy.

    Returns:
        Array RGB numpy.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess_image(
    image: np.ndarray,
    max_dimension: int = 1600,
    interpolation: str = "INTER_AREA",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Fungsi utama preprocessing: resize proporsional dan konversi ke HSV.

    Args:
        image: Array BGR numpy dari image_io.load_image().
        max_dimension: Batas sisi terpanjang.
        interpolation: Metode interpolasi.

    Returns:
        Tuple (resized_bgr, hsv_image, resize_info).
    """
    # 1. Resize proporsional
    resized_bgr, resize_info = resize_proportional(
        image, max_dimension, interpolation
    )

    # 2. Konversi ke HSV
    hsv_image = convert_bgr_to_hsv(resized_bgr)

    return resized_bgr, hsv_image, resize_info

