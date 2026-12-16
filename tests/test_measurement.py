"""
test_measurement.py — Unit test untuk modul penghitungan piksel dan persentase.

Menguji:
- Perhitungan luas daun dan kerusakan berbasis piksel (countNonZero)
- Rumus P = (A_rusak / A_daun) * 100%
- Kasus daun sehat / kontrol (kerusakan = 0%)
- Kasus batas (A_rusak == A_daun -> P = 100%)
- Penanganan kegagalan jika masker daun kosong (A_daun = 0)
- Penolakan anomali jika A_rusak > A_daun
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.measurement import count_pixels, calculate_damage_percentage


class TestCountPixels:
    """Test fungsi count_pixels."""

    def test_empty_mask(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        assert count_pixels(mask) == 0

    def test_full_mask(self):
        mask = np.full((50, 50), 255, dtype=np.uint8)
        assert count_pixels(mask) == 2500

    def test_partial_mask(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[0:5, 0:5] = 255
        assert count_pixels(mask) == 25

    def test_none_mask(self):
        assert count_pixels(None) == 0


class TestCalculateDamagePercentage:
    """Test perhitungan persentase kerusakan."""

    def test_normal_calculation(self):
        """Uji perhitungan normal 25% kerusakan."""
        leaf_mask = np.zeros((100, 100), dtype=np.uint8)
        leaf_mask[0:100, 0:100] = 255  # 10,000 px

        damage_mask = np.zeros((100, 100), dtype=np.uint8)
        damage_mask[0:50, 0:50] = 255  # 2,500 px

        res = calculate_damage_percentage(leaf_mask, damage_mask, decimal_places=2)

        assert res["is_valid"] is True
        assert res["leaf_pixels"] == 10000
        assert res["damage_pixels"] == 2500
        assert res["damage_percentage"] == 25.0
        assert res["error_message"] == ""

    def test_zero_damage_control(self):
        """Foto kontrol tanpa kerusakan: P = 0.0%."""
        leaf_mask = np.full((100, 100), 255, dtype=np.uint8)
        damage_mask = np.zeros((100, 100), dtype=np.uint8)

        res = calculate_damage_percentage(leaf_mask, damage_mask)

        assert res["is_valid"] is True
        assert res["leaf_pixels"] == 10000
        assert res["damage_pixels"] == 0
        assert res["damage_percentage"] == 0.0

    def test_full_damage_boundary(self):
        """Batas ekstrim: kerusakan 100%."""
        leaf_mask = np.full((100, 100), 255, dtype=np.uint8)
        damage_mask = np.full((100, 100), 255, dtype=np.uint8)

        res = calculate_damage_percentage(leaf_mask, damage_mask)

        assert res["is_valid"] is True
        assert res["damage_percentage"] == 100.0

    def test_empty_leaf_mask_fails(self):
        """Jika masker daun kosong (A_daun = 0), proses harus gagal."""
        leaf_mask = np.zeros((100, 100), dtype=np.uint8)
        damage_mask = np.zeros((100, 100), dtype=np.uint8)

        res = calculate_damage_percentage(leaf_mask, damage_mask)

        assert res["is_valid"] is False
        assert res["damage_percentage"] is None
        assert "kosong" in res["error_message"]

    def test_damage_exceeds_leaf_fails(self):
        """Jika A_rusak > A_daun, anomali harus ditolak."""
        leaf_mask = np.zeros((100, 100), dtype=np.uint8)
        leaf_mask[0:10, 0:10] = 255  # 100 px

        damage_mask = np.zeros((100, 100), dtype=np.uint8)
        damage_mask[0:20, 0:20] = 255  # 400 px

        res = calculate_damage_percentage(leaf_mask, damage_mask)

        assert res["is_valid"] is False
        assert res["damage_percentage"] is None
        assert "melebihi" in res["error_message"]

    def test_decimal_rounding(self):
        """Uji pembulatan desimal konsisten (1/3 = 33.33%)."""
        leaf_mask = np.zeros((1, 300), dtype=np.uint8)
        leaf_mask[0, :] = 255  # 300 px

        damage_mask = np.zeros((1, 300), dtype=np.uint8)
        damage_mask[0, 0:100] = 255  # 100 px

        res = calculate_damage_percentage(leaf_mask, damage_mask, decimal_places=2)
        assert res["damage_percentage"] == 33.33

