"""
test_pipeline.py — Unit test integrasi alur end-to-end.

Menguji:
- Alur lengkap dari pembacaan citra, segmentasi siluet, segmentasi bercak,
  hingga penghitungan persentase dan ekspor CSV.
"""

import pytest
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.image_io import load_image
from src.preprocessing import preprocess_image
from src.segmentation import segment_leaf, segment_damage
from src.measurement import calculate_damage_percentage
from src.export import create_single_result_csv


def test_full_pipeline_end_to_end():
    """Uji integrasi seluruh modul dari input citra hingga output CSV."""
    # 1. Buat citra sintetis: latar putih dengan daun hijau + bercak cokelat
    canvas = np.full((200, 200, 3), 255, dtype=np.uint8)  # Putih BGR
    canvas[40:160, 40:160] = [34, 139, 34]  # Forest Green BGR: B=34, G=139, R=34
    canvas[80:120, 80:120] = [19, 69, 139]  # Saddle Brown BGR: B=19, G=69, R=139

    success, encoded = cv2.imencode(".png", canvas)
    assert success
    file_bytes = encoded.tobytes()

    # 2. Load citra
    image, metadata, err = load_image(file_bytes, "pipeline_test.png")
    assert image is not None
    assert err == ""

    # 3. Preprocessing
    resized_bgr, hsv_image, resize_info = preprocess_image(image, max_dimension=1600)
    assert hsv_image.shape == image.shape

    # 4. Segmentasi siluet daun
    bg_profile = {
        "h_min": 0, "h_max": 180,
        "s_min": 0, "s_max": 40,
        "v_min": 200, "v_max": 255,
    }
    leaf_mask, leaf_cnt, warnings = segment_leaf(hsv_image, bg_profile=bg_profile)
    assert leaf_mask is not None
    assert cv2.countNonZero(leaf_mask) > 0

    # 5. Segmentasi bercak
    damage_ranges = {
        "brown_spot": {
            "h_min": 5, "h_max": 25,
            "s_min": 40, "s_max": 255,
            "v_min": 30, "v_max": 200,
        }
    }
    damage_mask, damage_cnts = segment_damage(hsv_image, leaf_mask, damage_ranges=damage_ranges)
    assert damage_mask is not None
    assert cv2.countNonZero(damage_mask) > 0

    # 6. Pengukuran
    res = calculate_damage_percentage(leaf_mask, damage_mask)
    assert res["is_valid"] is True
    assert res["damage_percentage"] > 0.0
    assert res["damage_percentage"] < 100.0

    # 7. Ekspor CSV
    pipeline_record = {
        "processed_width": resized_bgr.shape[1],
        "processed_height": resized_bgr.shape[0],
        "bg_profile_name": "white",
        "kernel_shape": "ellipse",
        "kernel_size": 5,
    }
    csv_out = create_single_result_csv(metadata, res, pipeline_record)
    assert "pipeline_test.png" in csv_out
    assert str(res["damage_percentage"]) in csv_out

