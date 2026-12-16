"""
test_export.py — Pengujian unit untuk modul ekspor (CSV, PNG, ZIP).
"""

import pytest
import numpy as np
import zipfile
import io
import csv

from src.export import (
    create_single_result_csv,
    encode_image_to_png_bytes,
    create_pipeline_visualizations_zip,
)


def test_create_single_result_csv():
    metadata = {
        "file_name": "test_leaf.jpg",
        "original_width": 640,
        "original_height": 640,
    }
    measurement = {
        "leaf_pixels": 100000,
        "damage_pixels": 5000,
        "damage_percentage": 5.0,
        "is_valid": True,
        "error_message": "",
    }
    pipeline_params = {
        "processed_width": 640,
        "processed_height": 640,
        "bg_profile_name": "white",
        "kernel_shape": "ellipse",
        "kernel_size": 5,
    }

    csv_str = create_single_result_csv(metadata, measurement, pipeline_params)
    assert isinstance(csv_str, str)
    assert "test_leaf.jpg" in csv_str
    assert "100000" in csv_str
    assert "5000" in csv_str
    assert "5.0" in csv_str


def test_encode_image_to_png_bytes():
    dummy_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    dummy_rgb[20:80, 20:80] = [0, 255, 0]

    png_bytes = encode_image_to_png_bytes(dummy_rgb)
    assert png_bytes is not None
    assert isinstance(png_bytes, bytes)
    assert len(png_bytes) > 0

    # None and empty handling
    assert encode_image_to_png_bytes(None) is None
    assert encode_image_to_png_bytes(np.array([])) is None


def test_create_pipeline_visualizations_zip():
    dummy = np.zeros((50, 50, 3), dtype=np.uint8)
    visualizations = {
        "vis_original": dummy,
        "vis_hsv_segmentation": dummy,
        "vis_leaf_mask": dummy,
        "vis_damage_mask": dummy,
        "vis_morphological_result": dummy,
        "vis_contour_detection": dummy,
        "vis_final_damage_overlay": dummy,
    }
    csv_report = "col1,col2\nval1,val2\n"
    zip_bytes = create_pipeline_visualizations_zip(visualizations, csv_report, "sample_leaf")

    assert isinstance(zip_bytes, bytes)
    assert len(zip_bytes) > 0

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        namelist = zf.namelist()
        assert "laporan_pengukuran_sample_leaf.csv" in namelist
        assert "1_original_image_sample_leaf.png" in namelist
        assert "7_final_damage_overlay_sample_leaf.png" in namelist
        assert len(namelist) == 8
