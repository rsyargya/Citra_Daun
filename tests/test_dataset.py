"""
test_dataset.py — Unit test untuk modul dataset dan batch processing.

Menguji:
- Pembacaan metadata.csv dengan berbagai kondisi kelengkapan kolom
- Pemrosesan batch item dengan citra valid
- Toleransi error: file rusak dicatat tanpa menghentikan eksekusi
- Pembuatan rekap CSV batch
"""

import pytest
import numpy as np
import cv2
import io
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import (
    load_metadata_csv,
    process_single_batch_item,
    generate_batch_summary_csv,
)


class TestLoadMetadataCSV:
    """Test pembacaan metadata CSV."""

    def test_load_valid_csv_string(self):
        csv_text = (
            "image_id,file_name,plant_type,sampling_group,official_label,split\n"
            "leaf_001,leaf_001.jpg,almond,control_no_target_spot,pending,calibration\n"
        )
        csv_file = io.StringIO(csv_text)
        df, warnings = load_metadata_csv(csv_file)

        assert df is not None
        assert len(df) == 1
        assert df.iloc[0]["image_id"] == "leaf_001"
        assert df.iloc[0]["official_label"] == "pending"

    def test_missing_file_name_column_fails(self):
        csv_text = "image_id,plant_type\nleaf_001,almond\n"
        df, warnings = load_metadata_csv(io.StringIO(csv_text))
        assert df is None
        assert any("file_name" in w for w in warnings)

    def test_non_existent_file(self):
        df, warnings = load_metadata_csv("non_existent_file.csv")
        assert df is None


class TestBatchProcessing:
    """Test pemrosesan satu per satu dalam batch."""

    def test_process_valid_leaf_image(self):
        # Buat citra sintetis: latar putih dengan daun hijau
        img = np.full((100, 100, 3), [255, 255, 255], dtype=np.uint8)  # Putih BGR
        img[20:80, 20:80] = [30, 150, 30]  # Hijau BGR
        _, encoded = cv2.imencode(".png", img)

        pipeline_params = {
            "bg_profile": {
                "h_min": 0, "h_max": 180,
                "s_min": 0, "s_max": 40,
                "v_min": 200, "v_max": 255,
            },
            "damage_ranges": {
                "brown_spot": {
                    "h_min": 5, "h_max": 25,
                    "s_min": 40, "s_max": 255,
                    "v_min": 30, "v_max": 200,
                }
            },
        }

        record = process_single_batch_item(
            file_bytes=encoded.tobytes(),
            file_name="sample_leaf.png",
            pipeline_params=pipeline_params,
        )

        assert record["status"] == "Berhasil"
        assert record["leaf_pixels"] > 0
        assert record["damage_percentage"] == 0.0

    def test_corrupt_file_tolerated(self):
        """File rusak tidak boleh memunculkan unhandled exception."""
        pipeline_params = {
            "bg_profile": {"h_min": 0, "h_max": 180, "s_min": 0, "s_max": 40, "v_min": 200, "v_max": 255},
            "damage_ranges": {},
        }

        record = process_single_batch_item(
            file_bytes=b"corrupt byte stream",
            file_name="corrupt.jpg",
            pipeline_params=pipeline_params,
        )

        assert record["status"] == "Gagal"
        assert "Validasi gagal" in record["error_message"]

    def test_generate_batch_summary_csv(self):
        records = [
            {"file_name": "f1.jpg", "status": "Berhasil", "damage_percentage": 12.5},
            {"file_name": "f2.jpg", "status": "Gagal", "damage_percentage": None},
        ]
        csv_str = generate_batch_summary_csv(records)
        assert "file_name,status,damage_percentage" in csv_str
        assert "f1.jpg,Berhasil,12.5" in csv_str

