"""
morphology.py — Modul operasi morfologi citra.

Tanggung jawab:
- Pembuatan structuring element (kernel) dengan bentuk dan ukuran tertentu
- Operasi Opening (erosi dilanjutkan dilasi) untuk menghilangkan noise kecil / piksel terisolasi
- Operasi Closing (dilasi dilanjutkan erosi) untuk menutup celah halus dan lubang kecil
- Pembersihan masker biner secara terstruktur

Catatan:
- Digunakan untuk membersihkan kandidat masker daun dan masker bercak kerusakan.
- Sesuai PRD §7.5: Kernel awal berupa elips 3x3 atau 5x5 dan parameternya konsisten.
"""

import cv2
import numpy as np
from typing import Optional


# Pemetaan bentuk kernel ke konstanta OpenCV
_KERNEL_SHAPE_MAP = {
    "ellipse": cv2.MORPH_ELLIPSE,
    "rect": cv2.MORPH_RECT,
    "cross": cv2.MORPH_CROSS,
}


def get_structuring_element(shape: str = "ellipse", size: int = 5) -> np.ndarray:
    """
    Buat structuring element (kernel) untuk operasi morfologi.

    Args:
        shape: Bentuk kernel ('ellipse', 'rect', 'cross').
        size: Ukuran sisi kernel (harus bilangan bulat ganjil positif, misal 3, 5, 7).

    Returns:
        np.ndarray: Kernel morfologi biner uint8.
    """
    shape_flag = _KERNEL_SHAPE_MAP.get(shape.lower(), cv2.MORPH_ELLIPSE)

    # Pastikan ukuran ganjil dan minimal 1
    ksize = max(1, int(size))
    if ksize % 2 == 0:
        ksize += 1

    return cv2.getStructuringElement(shape_flag, (ksize, ksize))


def apply_opening(
    mask: np.ndarray,
    kernel: Optional[np.ndarray] = None,
    kernel_shape: str = "ellipse",
    kernel_size: int = 5,
    iterations: int = 1,
) -> np.ndarray:
    """
    Terapkan morphological opening (erosi lalu dilasi).
    Efektif untuk menghilangkan noise putih kecil pada latar hitam.

    Args:
        mask: Masker biner (uint8, nilai 0 atau 255).
        kernel: Kernel siap pakai. Jika None, dibuat dari kernel_shape & kernel_size.
        kernel_shape: Bentuk kernel jika kernel=None.
        kernel_size: Ukuran kernel jika kernel=None.
        iterations: Jumlah perulangan operasi.

    Returns:
        np.ndarray: Masker hasil opening.
    """
    if mask is None or mask.size == 0 or iterations <= 0:
        return mask

    if kernel is None:
        kernel = get_structuring_element(kernel_shape, kernel_size)

    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)


def apply_closing(
    mask: np.ndarray,
    kernel: Optional[np.ndarray] = None,
    kernel_shape: str = "ellipse",
    kernel_size: int = 5,
    iterations: int = 1,
) -> np.ndarray:
    """
    Terapkan morphological closing (dilasi lalu erosi).
    Efektif untuk menutup lubang kecil dan celah sempit di dalam objek.

    Args:
        mask: Masker biner (uint8, nilai 0 atau 255).
        kernel: Kernel siap pakai. Jika None, dibuat dari kernel_shape & kernel_size.
        kernel_shape: Bentuk kernel jika kernel=None.
        kernel_size: Ukuran kernel jika kernel=None.
        iterations: Jumlah perulangan operasi.

    Returns:
        np.ndarray: Masker hasil closing.
    """
    if mask is None or mask.size == 0 or iterations <= 0:
        return mask

    if kernel is None:
        kernel = get_structuring_element(kernel_shape, kernel_size)

    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def clean_mask(
    mask: np.ndarray,
    kernel_shape: str = "ellipse",
    kernel_size: int = 5,
    open_iterations: int = 1,
    close_iterations: int = 1,
) -> np.ndarray:
    """
    Bersihkan masker biner dengan kombinasi opening dan closing berurutan.

    Args:
        mask: Masker biner (uint8, nilai 0 atau 255).
        kernel_shape: Bentuk kernel ('ellipse', 'rect', 'cross').
        kernel_size: Ukuran kernel.
        open_iterations: Iterasi opening untuk noise reduction.
        close_iterations: Iterasi closing untuk penutupan celah.

    Returns:
        np.ndarray: Masker yang telah dibersihkan.
    """
    if mask is None or mask.size == 0:
        return mask

    kernel = get_structuring_element(kernel_shape, kernel_size)
    result = mask

    if open_iterations > 0:
        result = apply_opening(result, kernel=kernel, iterations=open_iterations)

    if close_iterations > 0:
        result = apply_closing(result, kernel=kernel, iterations=close_iterations)

    return result

