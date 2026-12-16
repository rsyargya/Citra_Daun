"""
test_preprocessing.py — Unit test untuk modul preprocessing.

Menguji:
- Resize proporsional (dengan dan tanpa resize)
- Konversi BGR → HSV
- Fungsi preprocess_image end-to-end
"""

import pytest
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import (
    resize_proportional,
    convert_bgr_to_hsv,
    convert_bgr_to_rgb,
    preprocess_image,
)


class TestResizeProportional:
    """Test resize proporsional."""

    def test_no_resize_needed(self):
        """Citra sudah kecil → tidak perlu resize."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        resized, info = resize_proportional(image, max_dimension=1600)

        assert info["was_resized"] is False
        assert resized.shape == (100, 200, 3)
        assert info["scale_factor"] == 1.0

    def test_resize_wide_image(self):
        """Citra lebar > max_dimension → di-resize."""
        image = np.zeros((1000, 3200, 3), dtype=np.uint8)
        resized, info = resize_proportional(image, max_dimension=1600)

        assert info["was_resized"] is True
        assert resized.shape[1] == 1600  # Lebar = max
        assert resized.shape[0] == 500   # Tinggi proporsional
        assert abs(info["scale_factor"] - 0.5) < 0.01

    def test_resize_tall_image(self):
        """Citra tinggi > max_dimension → di-resize."""
        image = np.zeros((4000, 800, 3), dtype=np.uint8)
        resized, info = resize_proportional(image, max_dimension=1600)

        assert info["was_resized"] is True
        assert resized.shape[0] == 1600  # Tinggi = max
        assert resized.shape[1] == 320   # Lebar proporsional

    def test_resize_preserves_aspect_ratio(self):
        """Rasio aspek harus dijaga setelah resize."""
        image = np.zeros((900, 1600, 3), dtype=np.uint8)
        original_ratio = 1600 / 900

        resized, info = resize_proportional(image, max_dimension=800)
        new_ratio = resized.shape[1] / resized.shape[0]

        assert abs(original_ratio - new_ratio) < 0.02

    def test_resize_exact_boundary(self):
        """Citra tepat di batas max_dimension → tidak di-resize."""
        image = np.zeros((1600, 1600, 3), dtype=np.uint8)
        resized, info = resize_proportional(image, max_dimension=1600)

        assert info["was_resized"] is False

    def test_resize_small_max_dimension(self):
        """Max dimension sangat kecil → resize ke ukuran kecil."""
        image = np.zeros((200, 400, 3), dtype=np.uint8)
        resized, info = resize_proportional(image, max_dimension=100)

        assert info["was_resized"] is True
        assert resized.shape[1] == 100
        assert resized.shape[0] == 50


class TestColorConversion:
    """Test konversi ruang warna."""

    def test_bgr_to_hsv_shape(self):
        """Dimensi output HSV harus sama dengan input BGR."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        hsv = convert_bgr_to_hsv(image)
        assert hsv.shape == image.shape

    def test_bgr_to_hsv_pure_red(self):
        """Piksel merah murni dalam BGR → Hue mendekati 0 atau 180 di HSV."""
        # BGR merah murni = [0, 0, 255]
        image = np.zeros((1, 1, 3), dtype=np.uint8)
        image[0, 0] = [0, 0, 255]
        hsv = convert_bgr_to_hsv(image)
        assert hsv[0, 0, 0] == 0  # Hue = 0 untuk merah
        assert hsv[0, 0, 1] == 255  # Saturation penuh
        assert hsv[0, 0, 2] == 255  # Value penuh

    def test_bgr_to_rgb_swap(self):
        """BGR → RGB harus menukar channel B dan R."""
        image = np.zeros((1, 1, 3), dtype=np.uint8)
        image[0, 0] = [100, 150, 200]  # BGR: B=100, G=150, R=200
        rgb = convert_bgr_to_rgb(image)
        assert rgb[0, 0, 0] == 200  # R
        assert rgb[0, 0, 1] == 150  # G
        assert rgb[0, 0, 2] == 100  # B


class TestPreprocessImage:
    """Test fungsi preprocess_image end-to-end."""

    def test_preprocess_returns_three_items(self):
        """Harus mengembalikan (bgr, hsv, resize_info)."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        bgr, hsv, info = preprocess_image(image, max_dimension=1600)

        assert bgr.shape == (100, 200, 3)
        assert hsv.shape == (100, 200, 3)
        assert isinstance(info, dict)

    def test_preprocess_with_resize(self):
        """Citra besar harus di-resize sebelum konversi HSV."""
        image = np.zeros((2000, 3000, 3), dtype=np.uint8)
        bgr, hsv, info = preprocess_image(image, max_dimension=1600)

        assert info["was_resized"] is True
        assert bgr.shape[1] == 1600  # Lebar di-resize
        assert hsv.shape == bgr.shape  # HSV sama dimensi dengan BGR

