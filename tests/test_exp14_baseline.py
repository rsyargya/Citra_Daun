"""
test_exp14_baseline.py — Unit test komprehensif untuk implementasi Baseline EXP_14.

Menguji kepatuhan terhadap PRD dan spesifikasi FINAL_CONFIGURATION_REVIEW.md:
1. Konfigurasi default terpusat sesuai EXP_14:
   - Brown HSV: H [5, 25], S [45, 255], V [20, 220]
   - Yellow detection: Nonaktif secara default
   - Morfologi: Ellipse 3x3, Opening 1x, Closing 1x
   - Kontur: External contour
   - Pengukuran: cv2.countNonZero pada binary mask
2. Validasi Masker Biner: Hanya bernilai 0 dan 255.
3. Batasan Spasial Mutlak: Damage mask tidak pernah melebihi Leaf mask (0 piksel bocor).
4. Isolasi Latar Belakang: Area background tidak ikut dihitung sebagai daun atau kerusakan.
5. Perhitungan Persentase Kerusakan: Rumus P = (A_rusak / A_daun) * 100% tepat dan tervalidasi.
6. Daun Utuh: Leaf mask mencakup keseluruhan siluet daun termasuk lesi di dalamnya.
"""

import os
import sys
import cv2
import numpy as np
import pytest

# Pastikan root direktori terdaftar pada sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import PipelineConfig, process_image_pipeline
from src.preprocessing import preprocess_image, convert_bgr_to_hsv
from src.segmentation import segment_background, segment_leaf, segment_damage
from src.morphology import get_structuring_element, clean_mask
from src.contours import find_external_contours, get_largest_contour
from src.measurement import count_pixels, calculate_damage_percentage


class TestEXP14ConfigurationDefaults:
    """Uji kepatuhan parameter default terhadap baseline EXP_14."""

    def test_dataclass_default_parameters_match_exp14(self):
        """PipelineConfig default harus identik dengan spesifikasi EXP_14."""
        cfg = PipelineConfig()
        
        # 1. Parameter Brown Spot
        assert cfg.brown_enabled is True
        assert cfg.brown_h_min == 5
        assert cfg.brown_h_max == 25
        assert cfg.brown_s_min == 45
        assert cfg.brown_s_max == 255
        assert cfg.brown_v_min == 20
        assert cfg.brown_v_max == 220

        # 2. Parameter Yellow Spot (Nonaktif secara default)
        assert cfg.enable_yellow_detection is False
        assert cfg.yellow_h_min == 25
        assert cfg.yellow_h_max == 31
        assert cfg.yellow_s_min == 50
        assert cfg.yellow_s_max == 255
        assert cfg.yellow_v_min == 70
        assert cfg.yellow_v_max == 255

        # 3. Parameter Morfologi Kerusakan
        assert cfg.damage_kernel_shape == "ellipse"
        assert cfg.damage_kernel_size == 3
        assert cfg.damage_open_iterations == 1
        assert cfg.damage_close_iterations == 1

        # 4. get_damage_ranges hanya mengembalikan brown_spot saat yellow dinonaktifkan
        ranges = cfg.get_damage_ranges()
        assert "brown_spot" in ranges
        assert "yellowish_spot" not in ranges
        assert len(ranges) == 1

    def test_yaml_config_matches_exp14(self):
        """File config/default_params.yaml harus memuat baseline EXP_14."""
        yaml_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "default_params.yaml")
        assert os.path.exists(yaml_path), f"File {yaml_path} tidak ditemukan!"

        cfg = PipelineConfig.from_yaml(yaml_path)
        assert cfg.brown_enabled is True
        assert cfg.brown_h_min == 5
        assert cfg.brown_h_max == 25
        assert cfg.brown_s_min == 45
        assert cfg.brown_s_max == 255
        assert cfg.brown_v_min == 20
        assert cfg.brown_v_max == 220

        # Yellowish spot harus nonaktif dari YAML
        assert cfg.enable_yellow_detection is False
        ranges = cfg.get_damage_ranges()
        assert "brown_spot" in ranges
        assert "yellowish_spot" not in ranges


class TestBinaryMaskIntegrity:
    """Uji integritas nilai piksel masker biner (hanya 0 dan 255)."""

    def test_masks_contain_only_0_and_255(self):
        """Seluruh masker biner (bg, leaf, damage) hanya boleh berisi nilai 0 atau 255."""
        # Kanvas sintetis: Latar putih (255 BGR) + Daun hijau + Bercak cokelat
        canvas = np.full((120, 120, 3), 255, dtype=np.uint8)
        canvas[20:100, 20:100] = [34, 139, 34]    # Hijau BGR
        canvas[40:60, 40:60] = [19, 69, 139]      # Cokelat BGR

        _, hsv, _ = preprocess_image(canvas)
        cfg = PipelineConfig()

        bg_mask = segment_background(
            hsv,
            cfg.bg_h_min, cfg.bg_h_max,
            cfg.bg_s_min, cfg.bg_s_max,
            cfg.bg_v_min, cfg.bg_v_max,
            include_letterbox_black=True
        )
        leaf_mask, _, _ = segment_leaf(
            hsv, bg_profile=cfg.get_bg_profile(),
            morph_config=cfg.get_leaf_morph_config(),
            contour_config=cfg.get_contour_config()
        )
        damage_mask, _ = segment_damage(
            hsv, leaf_mask, damage_ranges=cfg.get_damage_ranges(),
            morph_config=cfg.get_damage_morph_config()
        )

        for name, mask in [("bg_mask", bg_mask), ("leaf_mask", leaf_mask), ("damage_mask", damage_mask)]:
            unique_vals = set(np.unique(mask))
            assert unique_vals.issubset({0, 255}), f"Masker {name} mengandung nilai selain 0 dan 255: {unique_vals}"


class TestDamageMaskBoundaryConstraint:
    """Uji jaminan spasial: damage_mask selalu di dalam leaf_mask (damage <= leaf)."""

    def test_damage_never_exceeds_leaf_mask(self):
        """Tidak boleh ada satupun piksel kerusakan di luar siluet daun."""
        canvas = np.full((150, 150, 3), 255, dtype=np.uint8)
        canvas[30:120, 30:120] = [34, 139, 34]    # Daun hijau di tengah
        canvas[50:80, 50:80] = [19, 69, 139]      # Bercak cokelat di dalam daun
        canvas[5:20, 5:20] = [19, 69, 139]        # Bercak cokelat di BACKGROUND (noise luar)

        _, hsv, _ = preprocess_image(canvas)
        cfg = PipelineConfig()

        leaf_mask, _, _ = segment_leaf(
            hsv, bg_profile=cfg.get_bg_profile(),
            morph_config=cfg.get_leaf_morph_config(),
            contour_config=cfg.get_contour_config()
        )
        damage_mask, _ = segment_damage(
            hsv, leaf_mask, damage_ranges=cfg.get_damage_ranges(),
            morph_config=cfg.get_damage_morph_config()
        )

        # 1. Verifikasi piksel kerusakan di background luar [5:20, 5:20] bernilai 0
        outside_spot = damage_mask[5:20, 5:20]
        assert np.all(outside_spot == 0), "Bercak di luar siluet daun ikut terdeteksi sebagai kerusakan!"

        # 2. Verifikasi operasi logika: Damage AND (NOT Leaf) == 0 piksel
        leakage = cv2.bitwise_and(damage_mask, cv2.bitwise_not(leaf_mask))
        assert cv2.countNonZero(leakage) == 0, "Ditemukan piksel damage_mask yang bocor keluar leaf_mask!"

        # 3. Verifikasi jumlah piksel non-zero damage <= leaf
        assert cv2.countNonZero(damage_mask) <= cv2.countNonZero(leaf_mask)


class TestBackgroundExclusion:
    """Uji bahwa area background tidak ikut terhitung sebagai daun maupun kerusakan."""

    def test_background_pixels_strictly_excluded(self):
        """Piksel latar belakang putih/hitam tidak boleh terhitung dalam luas daun."""
        canvas = np.full((100, 100, 3), 255, dtype=np.uint8)  # Seluruh kanvas latar putih
        # Letakkan daun 50x50 di tengah (2,500 piksel)
        canvas[25:75, 25:75] = [34, 139, 34]

        _, hsv, _ = preprocess_image(canvas)
        cfg = PipelineConfig()

        bg_mask = segment_background(
            hsv,
            cfg.bg_h_min, cfg.bg_h_max,
            cfg.bg_s_min, cfg.bg_s_max,
            cfg.bg_v_min, cfg.bg_v_max,
            include_letterbox_black=True
        )
        leaf_mask, _, _ = segment_leaf(
            hsv, bg_profile=cfg.get_bg_profile(),
            morph_config=cfg.get_leaf_morph_config(),
            contour_config=cfg.get_contour_config()
        )

        # Area background murni di sudut (0:20, 0:20) harus bernilai 0 pada leaf_mask
        assert np.all(leaf_mask[0:20, 0:20] == 0)
        # Interseksi antara leaf_mask dan bg_mask harus minimal / 0
        overlap = cv2.bitwise_and(leaf_mask, bg_mask)
        assert cv2.countNonZero(overlap) == 0


class TestDamagePercentageCalculation:
    """Uji keakuratan matematis perhitungan persentase kerusakan."""

    def test_percentage_formula_precision(self):
        """Damage Percentage = (Damaged Pixels / Total Leaf Pixels) * 100%."""
        leaf_mask = np.zeros((100, 100), dtype=np.uint8)
        damage_mask = np.zeros((100, 100), dtype=np.uint8)

        # Daun: 10,000 piksel
        leaf_mask[:, :] = 255
        # Kerusakan: 450 piksel (4.50%)
        damage_mask[0:15, 0:30] = 255

        res = calculate_damage_percentage(leaf_mask, damage_mask, decimal_places=2)
        assert res["is_valid"] is True
        assert res["leaf_pixels"] == 10000
        assert res["damage_pixels"] == 450
        assert res["damage_percentage"] == 4.50

    def test_zero_leaf_pixels_fails_gracefully(self):
        """Jika leaf_mask kosong (0 piksel), proses harus gagal secara aman tanpa crash."""
        leaf_mask = np.zeros((100, 100), dtype=np.uint8)
        damage_mask = np.zeros((100, 100), dtype=np.uint8)

        res = calculate_damage_percentage(leaf_mask, damage_mask)
        assert res["is_valid"] is False
        assert res["damage_percentage"] is None
        assert "kosong" in res["error_message"].lower()

    def test_damage_exceeding_leaf_fails_gracefully(self):
        """Jika piksel kerusakan melebihi siluet daun, validasi anomali harus memblokir."""
        leaf_mask = np.zeros((100, 100), dtype=np.uint8)
        damage_mask = np.zeros((100, 100), dtype=np.uint8)

        leaf_mask[40:60, 40:60] = 255    # 400 piksel
        damage_mask[30:70, 30:70] = 255  # 1600 piksel (anomali)

        res = calculate_damage_percentage(leaf_mask, damage_mask)
        assert res["is_valid"] is False
        assert res["damage_percentage"] is None
        assert "anomali" in res["error_message"].lower()


class TestYellowDetectionBehavior:
    """Uji aktivasi dan nonaktivasi deteksi warna kuning."""

    def test_yellow_spot_ignored_when_disabled(self):
        """Saat enable_yellow_detection=False, piksel kuning murni harus diabaikan."""
        # Kanvas latar putih + daun hijau + bercak kuning klorosis (H=28, S=150, V=180)
        canvas = np.full((100, 100, 3), 255, dtype=np.uint8)
        # Daun hijau di [20:80, 20:80]
        canvas[20:80, 20:80] = [34, 139, 34]
        # Bercak kuning terang BGR: B=50, G=220, R=230 (Hue di rentang 26-29)
        canvas[40:60, 40:60] = [50, 220, 230]

        _, hsv, _ = preprocess_image(canvas)
        cfg_exp14 = PipelineConfig(enable_yellow_detection=False)

        leaf_mask, _, _ = segment_leaf(
            hsv, bg_profile=cfg_exp14.get_bg_profile(),
            morph_config=cfg_exp14.get_leaf_morph_config(),
            contour_config=cfg_exp14.get_contour_config()
        )
        damage_mask, _ = segment_damage(
            hsv, leaf_mask, damage_ranges=cfg_exp14.get_damage_ranges(),
            morph_config=cfg_exp14.get_damage_morph_config()
        )

        # Pada EXP_14 default, bercak kuning tidak terdeteksi (0 piksel)
        assert count_pixels(damage_mask) == 0

    def test_yellow_spot_captured_when_enabled(self):
        """Saat enable_yellow_detection=True, bercak kuning harus terdeteksi."""
        canvas = np.full((100, 100, 3), 255, dtype=np.uint8)
        canvas[20:80, 20:80] = [34, 139, 34]
        canvas[40:60, 40:60] = [50, 220, 230]

        _, hsv, _ = preprocess_image(canvas)
        cfg_dual = PipelineConfig(enable_yellow_detection=True)

        leaf_mask, _, _ = segment_leaf(
            hsv, bg_profile=cfg_dual.get_bg_profile(),
            morph_config=cfg_dual.get_leaf_morph_config(),
            contour_config=cfg_dual.get_contour_config()
        )
        damage_mask, _ = segment_damage(
            hsv, leaf_mask, damage_ranges=cfg_dual.get_damage_ranges(),
            morph_config=cfg_dual.get_damage_morph_config()
        )

        # Bercak kuning terdeteksi
        assert count_pixels(damage_mask) > 0


class TestContourAndMorphologyEXP14:
    """Uji operasi morfologi kernel ellipse 3x3 dan deteksi kontur eksternal."""

    def test_structuring_element_ellipse_3x3(self):
        """Kernel morfologi harus bertipe ellipse ukuran 3x3."""
        kernel = get_structuring_element(shape="ellipse", size=3)
        assert kernel.shape == (3, 3)
        # Pada elips 3x3 OpenCV, elemen sudut adalah 0 dan elemen silang adalah 1
        assert kernel[0, 0] == 0
        assert kernel[0, 1] == 1
        assert kernel[1, 1] == 1

    def test_contour_detection_produces_valid_contours(self):
        """Kontur eksternal harus diekstraksi dari masker daun dan kerusakan."""
        canvas = np.full((100, 100, 3), 255, dtype=np.uint8)
        canvas[20:80, 20:80] = [34, 139, 34]
        canvas[40:50, 40:50] = [19, 69, 139]

        _, hsv, _ = preprocess_image(canvas)
        cfg = PipelineConfig()

        leaf_mask, leaf_cnt, _ = segment_leaf(
            hsv, bg_profile=cfg.get_bg_profile(),
            morph_config=cfg.get_leaf_morph_config(),
            contour_config=cfg.get_contour_config()
        )
        damage_mask, damage_cnts = segment_damage(
            hsv, leaf_mask, damage_ranges=cfg.get_damage_ranges(),
            morph_config=cfg.get_damage_morph_config()
        )

        assert leaf_cnt is not None
        assert isinstance(leaf_cnt, np.ndarray)
        assert leaf_cnt.ndim == 3 and leaf_cnt.shape[1] == 1 and leaf_cnt.shape[2] == 2
        assert len(damage_cnts) > 0
        assert isinstance(damage_cnts[0], np.ndarray)
