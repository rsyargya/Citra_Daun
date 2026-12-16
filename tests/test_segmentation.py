"""
test_segmentation.py — Unit test untuk modul segmentasi HSV dan pembentukan masker.

Menguji:
- Segmentasi background profil putih dan biru
- Inversi background menghasilkan foreground
- UJI KRITIS: Masker daun mencakup SELURUH siluet termasuk area bercak
  yang berubah warna (bukan hanya area hijau)
- Segmentasi kerusakan menghasilkan bercak cokelat/kuning di dalam daun
- Masker kerusakan di luar siluet daun MUTLAK bernilai 0
- Daun kontrol (sehat/tanpa bercak) menghasilkan masker kerusakan kosong
"""

import pytest
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.segmentation import (
    segment_background,
    fill_mask_holes,
    segment_leaf,
    segment_damage,
)


class TestBackgroundSegmentation:
    """Test segmentasi background berbasis HSV."""

    def test_white_background_detection(self):
        """Piksel putih (S rendah, V tinggi) harus terdeteksi sebagai background."""
        # HSV: H=0, S=10 (sangat pucat), V=240 (sangat terang)
        hsv_img = np.full((50, 50, 3), [0, 10, 240], dtype=np.uint8)
        bg_mask = segment_background(hsv_img, h_min=0, h_max=180, s_min=0, s_max=40, v_min=200, v_max=255)
        assert np.all(bg_mask == 255)

    def test_blue_background_detection(self):
        """Piksel biru (H=110, S=200, V=200) harus terdeteksi sebagai background biru."""
        hsv_img = np.full((50, 50, 3), [110, 200, 200], dtype=np.uint8)
        bg_mask = segment_background(hsv_img, h_min=90, h_max=130, s_min=50, s_max=255, v_min=50, v_max=255)
        assert np.all(bg_mask == 255)


class TestLeafSilhouetteMandate:
    """
    UJI KRITIS MANDAT PRD:
    Masker daun harus mencakup SELURUH siluet daun, termasuk area yang
    berubah warna akibat kerusakan (cokelat/kuning).
    Tidak boleh menghitung luas daun hanya berdasarkan piksel hijau.
    """

    def test_leaf_mask_preserves_discolored_spot_inside_silhouette(self):
        """
        Buat citra sintetis:
        - Latar belakang: Putih (H=0, S=0, V=255)
        - Tubuh daun (siluet): Hijau (H=50, S=150, V=150), posisi [20:80, 20:80]
        - Bercak kerusakan di dalam daun: Cokelat (H=15, S=150, V=100), posisi [40:60, 40:60]

        Ekspektasi:
        Piksel pada area [40:60, 40:60] (bercak cokelat) HARUS bernilai 255 pada leaf_mask!
        """
        # Kanvas 100x100 latar putih
        hsv_img = np.full((100, 100, 3), [0, 0, 255], dtype=np.uint8)

        # Daun hijau di [20:80, 20:80]
        hsv_img[20:80, 20:80] = [50, 150, 150]

        # Bercak cokelat di dalam daun [40:60, 40:60]
        hsv_img[40:60, 40:60] = [15, 150, 100]

        bg_profile = {
            "h_min": 0, "h_max": 180,
            "s_min": 0, "s_max": 40,
            "v_min": 200, "v_max": 255,
        }

        leaf_mask, contour, warnings = segment_leaf(
            hsv_image=hsv_img,
            bg_profile=bg_profile,
            morph_config={"kernel_size": 3, "open_iterations": 1, "close_iterations": 1},
            contour_config={"min_leaf_area_ratio": 0.01},
        )

        assert leaf_mask is not None
        assert contour is not None

        # Verifikasi area bercak cokelat [40:60, 40:60] TETAP bernilai 255 pada masker daun
        spot_area = leaf_mask[40:60, 40:60]
        assert np.all(spot_area == 255), (
            "KRITIS: Bercak cokelat di dalam daun terhapus dari leaf_mask! "
            "Leaf mask harus mencakup seluruh siluet."
        )


class TestDamageSegmentation:
    """Test segmentasi bercak kerusakan."""

    def test_damage_detected_and_strictly_inside_leaf(self):
        """
        Bercak cokelat di dalam daun harus terdeteksi di damage_mask.
        Bercak di luar masker daun tidak boleh masuk ke damage_mask.
        """
        # Kanvas 100x100
        hsv_img = np.zeros((100, 100, 3), dtype=np.uint8)

        # Daun siluet di [20:80, 20:80]
        leaf_mask = np.zeros((100, 100), dtype=np.uint8)
        leaf_mask[20:80, 20:80] = 255

        # Bercak cokelat legal di dalam daun [30:50, 30:50]
        hsv_img[30:50, 30:50] = [15, 120, 120]

        # Noda cokelat ilegal di luar daun [5:15, 5:15]
        hsv_img[5:15, 5:15] = [15, 120, 120]

        damage_ranges = {
            "brown_spot": {
                "h_min": 5, "h_max": 25,
                "s_min": 40, "s_max": 255,
                "v_min": 30, "v_max": 200,
            }
        }

        damage_mask, contours = segment_damage(
            hsv_image=hsv_img,
            leaf_mask=leaf_mask,
            damage_ranges=damage_ranges,
            morph_config={"kernel_size": 1, "open_iterations": 0, "close_iterations": 0},
        )

        # Bercak di dalam daun terdeteksi
        assert np.any(damage_mask[30:50, 30:50] == 255)

        # Noda di luar daun MUTLAK 0
        assert np.all(damage_mask[5:15, 5:15] == 0), (
            "Piksel kerusakan bocor ke luar siluet daun!"
        )

    def test_healthy_control_leaf_has_zero_damage(self):
        """Daun kontrol (seluruhnya hijau) harus menghasilkan damage_mask kosong (0 piksel)."""
        # Citra hijau murni
        hsv_img = np.full((100, 100, 3), [50, 200, 180], dtype=np.uint8)
        leaf_mask = np.full((100, 100), 255, dtype=np.uint8)

        damage_ranges = {
            "brown_spot": {
                "h_min": 5, "h_max": 25,
                "s_min": 40, "s_max": 255,
                "v_min": 30, "v_max": 200,
            },
            "yellowish_spot": {
                "h_min": 20, "h_max": 35,
                "s_min": 40, "s_max": 255,
                "v_min": 80, "v_max": 255,
            },
        }

        damage_mask, contours = segment_damage(
            hsv_image=hsv_img,
            leaf_mask=leaf_mask,
            damage_ranges=damage_ranges,
        )

        assert cv2.countNonZero(damage_mask) == 0
        assert len(contours) == 0


class TestFillMaskHoles:
    """Test pengisian lubang interior masker."""

    def test_fill_center_hole(self):
        """Lubang hitam di tengah kotak putih harus terisi penuh."""
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[5:25, 5:25] = 255
        mask[12:18, 12:18] = 0  # Lubang di tengah

        filled = fill_mask_holes(mask)
        assert filled[15, 15] == 255

