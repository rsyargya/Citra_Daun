"""
measurement.py — Modul penghitungan luas piksel dan persentase kerusakan.

Tanggung jawab:
- Menghitung jumlah piksel daun (A_daun) menggunakan cv2.countNonZero
- Menghitung jumlah piksel kerusakan (A_rusak) menggunakan cv2.countNonZero
- Menghitung persentase kerusakan: P = (A_rusak / A_daun) * 100%
- Validasi ketat batas nilai: A_daun > 0, A_rusak <= A_daun, P <= 100%

Aturan Mutlak (PRD §7.7):
- Jika A_daun = 0, proses dinyatakan gagal dan persentase tidak dihitung.
- Jangan menampilkan satuan cm² (hanya satuan piksel relatif).
- Jangan mengeluarkan keputusan klasifikasi keparahan (ringan/sedang/berat).
"""

import cv2
import numpy as np
from typing import Dict, Any, Optional


def count_pixels(mask: np.ndarray) -> int:
    """
    Hitung jumlah piksel non-zero (nilai > 0) pada masker biner.

    Args:
        mask: Masker biner numpy uint8.

    Returns:
        int: Jumlah piksel non-zero.
    """
    if mask is None or mask.size == 0:
        return 0
    return int(cv2.countNonZero(mask))


def calculate_damage_percentage(
    leaf_mask: np.ndarray,
    damage_mask: np.ndarray,
    decimal_places: int = 2,
) -> Dict[str, Any]:
    """
    Hitung metrik luas dan persentase kerusakan visual daun.

    Rumus:
    P = (A_rusak / A_daun) * 100%

    Args:
        leaf_mask: Masker siluet daun (uint8).
        damage_mask: Masker bercak kerusakan (uint8).
        decimal_places: Jumlah digit desimal pembulatan.

    Returns:
        Dict berisi:
        - leaf_pixels: int (A_daun)
        - damage_pixels: int (A_rusak)
        - damage_percentage: Optional[float] (P dalam persen, None jika gagal)
        - is_valid: bool (status keberhasilan perhitungan)
        - error_message: str (alasan jika perhitungan gagal)
    """
    a_daun = count_pixels(leaf_mask)
    a_rusak = count_pixels(damage_mask)

    result: Dict[str, Any] = {
        "leaf_pixels": a_daun,
        "damage_pixels": a_rusak,
        "damage_percentage": None,
        "is_valid": False,
        "error_message": "",
    }

    # Validasi 1: Siluet daun tidak boleh kosong
    if a_daun == 0:
        result["error_message"] = (
            "Masker daun kosong (0 piksel). Siluet daun tidak terdeteksi."
        )
        return result

    # Validasi 2: Kerusakan tidak boleh melebihi luas siluet daun
    if a_rusak > a_daun:
        result["error_message"] = (
            f"Anomali segmentasi: piksel kerusakan ({a_rusak}) "
            f"melebihi piksel siluet daun ({a_daun})."
        )
        return result

    # Hitung persentase
    percentage = (a_rusak / a_daun) * 100.0
    rounded_percentage = round(percentage, decimal_places)

    # Validasi 3: Batas persentase logis (0% - 100%)
    if rounded_percentage < 0.0 or rounded_percentage > 100.0:
        result["error_message"] = (
            f"Persentase di luar rentang valid 0-100%: {rounded_percentage}%"
        )
        return result

    result["damage_percentage"] = rounded_percentage
    result["is_valid"] = True
    return result

