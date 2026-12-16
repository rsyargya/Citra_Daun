"""
test_contours.py — Unit test untuk modul analisis kontur.

Menguji:
- Ekstraksi kontur eksternal
- Seleksi kontur terbesar
- Deteksi kontur menyentuh batas tepi frame (daun terpotong)
- Deteksi multiple objek signifikan
- Pembuatan masker biner dari kontur
"""

import pytest
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.contours import (
    find_external_contours,
    get_largest_contour,
    create_mask_from_contour,
    check_contour_touches_border,
    analyze_leaf_contours,
    draw_contour_overlay,
)


class TestContourExtraction:
    """Test ekstraksi dan manipulasi kontur."""

    def test_find_external_contours(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Gambar kotak 20x20 di tengah
        mask[40:60, 40:60] = 255
        contours = find_external_contours(mask)
        assert len(contours) == 1

    def test_get_largest_contour(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Objek kecil 10x10 (luas ~100)
        mask[10:20, 10:20] = 255
        # Objek besar 30x30 (luas ~900)
        mask[50:80, 50:80] = 255

        contours = find_external_contours(mask)
        largest = get_largest_contour(contours)

        assert largest is not None
        assert cv2.contourArea(largest) > 500

    def test_create_mask_from_contour(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:60, 20:60] = 255
        contours = find_external_contours(mask)
        largest = get_largest_contour(contours)

        reconstructed_mask = create_mask_from_contour((100, 100), largest)
        assert cv2.countNonZero(reconstructed_mask) > 0


class TestBorderAndMultiObjectDetection:
    """Test deteksi anomali pada kontur daun."""

    def test_contour_touches_border_detected(self):
        """Kontur yang menempel di tepi kiri (x=0) harus terdeteksi menyentuh tepi."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[30:70, 0:40] = 255  # Menempel di x=0

        contours = find_external_contours(mask)
        largest = get_largest_contour(contours)

        assert check_contour_touches_border(largest, (100, 100), margin=2) is True

    def test_contour_inside_frame_not_touching(self):
        """Kontur di tengah frame tidak boleh terdeteksi menyentuh tepi."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[30:70, 30:70] = 255  # Jauh dari tepi

        contours = find_external_contours(mask)
        largest = get_largest_contour(contours)

        assert check_contour_touches_border(largest, (100, 100), margin=2) is False

    def test_analyze_contours_multiple_objects_warning(self):
        """Jika ada 2 objek besar, warning multipel objek harus muncul."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Dua objek besar (masing-masing 30x30 = 900 piksel = 9% luas gambar)
        mask[10:40, 10:40] = 255
        mask[60:90, 60:90] = 255

        contours = find_external_contours(mask)
        analysis = analyze_leaf_contours(contours, (100, 100), min_area_ratio=0.01)

        assert analysis["significant_count"] == 2
        assert any("objek besar" in w for w in analysis["warnings"])


class TestDrawContourOverlay:
    """Test overlay kontur visual."""

    def test_overlay_returns_same_shape(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[30:70, 30:70] = 255
        cnt = get_largest_contour(find_external_contours(mask))

        overlay = draw_contour_overlay(img, leaf_contour=cnt)
        assert overlay.shape == img.shape
        # Piksel kontur harus diubah (garis hijau)
        assert np.any(overlay[:, :, 1] == 255)

