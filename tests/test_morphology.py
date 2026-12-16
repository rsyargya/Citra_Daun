"""
test_morphology.py — Unit test untuk modul operasi morfologi.

Menguji:
- Pembuatan kernel berbagai bentuk (ellipse, rect, cross) dan ukuran
- Operasi Opening (menghilangkan noise titik putih terisolasi)
- Operasi Closing (menutup celah sempit pada objek)
- Pembersihan masker kombinasi
"""

import pytest
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.morphology import (
    get_structuring_element,
    apply_opening,
    apply_closing,
    clean_mask,
)


class TestStructuringElement:
    """Test pembuatan structuring element."""

    def test_ellipse_kernel(self):
        kernel = get_structuring_element("ellipse", 5)
        assert kernel.shape == (5, 5)
        assert kernel.dtype == np.uint8

    def test_rect_kernel(self):
        kernel = get_structuring_element("rect", 3)
        assert kernel.shape == (3, 3)
        assert np.all(kernel == 1)

    def test_even_size_adjusted_to_odd(self):
        kernel = get_structuring_element("ellipse", 4)
        assert kernel.shape == (5, 5)  # Dibulatkan ke atas menjadi ganjil


class TestMorphologicalOperations:
    """Test fungsi opening dan closing."""

    def test_opening_removes_single_pixel_noise(self):
        """Piksel tunggal terisolasi (noise) harus hilang setelah opening."""
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[10, 10] = 255  # 1 piksel noise

        cleaned = apply_opening(mask, kernel_shape="rect", kernel_size=3)
        assert np.all(cleaned == 0)

    def test_opening_preserves_large_object(self):
        """Objek berukuran besar tidak boleh hilang oleh opening kecil."""
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[5:25, 5:25] = 255

        cleaned = apply_opening(mask, kernel_shape="ellipse", kernel_size=3)
        assert cv2.countNonZero(cleaned) > 0

    def test_closing_bridges_gap(self):
        """Closing harus menghubungkan celah selebar 1 piksel antar objek."""
        mask = np.zeros((20, 20), dtype=np.uint8)
        # Dua blok berdekatan dengan celah 1 baris di baris 10
        mask[5:10, 5:15] = 255
        mask[11:16, 5:15] = 255
        assert mask[10, 10] == 0  # Celah

        closed = apply_closing(mask, kernel_shape="rect", kernel_size=3)
        # Celah di baris 10 sekarang harus tertutup
        assert closed[10, 10] == 255

    def test_clean_mask_handles_none_and_empty(self):
        assert clean_mask(None) is None
        empty = np.zeros((0, 0), dtype=np.uint8)
        assert clean_mask(empty).size == 0

