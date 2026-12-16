"""
test_hybrid_camera_and_ui.py — Regression tests untuk Kamera Hybrid, Input Adapter,
Kesetaraan Pipeline Upload vs Kamera, Isolasi EXP_CUSTOM, dan Session State.
"""

import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import PipelineConfig
from src.export import create_single_result_csv, create_pipeline_visualizations_zip
from ui.input_adapter import (
    adapt_uploaded_file,
    adapt_camera_frame,
    run_unified_pipeline,
)
from ui.camera import CameraFrameBuffer, make_video_frame_callback


SAMPLE_LEAF_24 = Path("tests/assets/acceptance/valid_leaf_24.jpg")


class _FakeAVFrame:
    """Mock av.VideoFrame minimal untuk menguji callback WebRTC tanpa hardware kamera."""

    def __init__(self, bgr_img: np.ndarray):
        self._bgr = bgr_img

    def to_ndarray(self, format: str = "bgr24") -> np.ndarray:
        assert format == "bgr24"
        return self._bgr


class TestHybridInputAndPipelineEquivalence:
    """Verifikasi bahwa jalur Upload dan Kamera menghasilkan output EXP_14 yang identik."""

    def test_upload_and_camera_produce_identical_exp14_results(self):
        cfg = PipelineConfig.from_yaml("config/default_params.yaml")
        raw_bytes = SAMPLE_LEAF_24.read_bytes()

        # Jalur 1: Upload
        norm_upload = adapt_uploaded_file(raw_bytes, "valid_leaf_24.jpg")
        assert norm_upload.is_valid
        res_upload = run_unified_pipeline(norm_upload, cfg, mode_id="EXP_14")

        # Jalur 2: Kamera (menggunakan citra BGR terdekode yang sama persis)
        bgr_frame = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        norm_cam = adapt_camera_frame(bgr_frame, source_name="camera_leaf_24.png")
        assert norm_cam.is_valid
        res_cam = run_unified_pipeline(norm_cam, cfg, mode_id="EXP_14")

        assert res_upload["measurement"]["leaf_pixels"] == res_cam["measurement"]["leaf_pixels"] == 102204
        assert res_upload["measurement"]["damage_pixels"] == res_cam["measurement"]["damage_pixels"] == 706
        assert res_upload["measurement"]["damage_percentage"] == res_cam["measurement"]["damage_percentage"] == 0.69
        assert res_upload["num_contours"] == res_cam["num_contours"] == 4
        assert res_upload["metadata"]["source_type"] == "upload"
        assert res_cam["metadata"]["source_type"] == "camera"

    def test_camera_buffer_thread_safety_and_callback(self):
        buf = CameraFrameBuffer()
        assert buf.get_frame() is None

        cb = make_video_frame_callback(buf)
        dummy = np.zeros((120, 160, 3), dtype=np.uint8)
        dummy[20:80, 30:100] = (30, 120, 40)

        out_frame = cb(_FakeAVFrame(dummy))
        assert out_frame is not None
        assert buf.get_frame_count() == 1
        frozen = buf.get_frame()
        assert frozen is not None and frozen.shape == (120, 160, 3)

        buf.clear()
        assert buf.get_frame() is None

    def test_camera_error_handling_none_frame(self):
        norm = adapt_camera_frame(None)
        assert not norm.is_valid
        assert "kosong" in norm.error_message.lower() or "gagal" in norm.error_message.lower()

    def test_upload_validation_rejects_corrupt_and_unsupported(self):
        bad_fmt = adapt_uploaded_file(b"123", "doc.pdf")
        assert not bad_fmt.is_valid

        corrupt_jpg = adapt_uploaded_file(b"not-a-valid-jpeg", "broken.jpg")
        assert not corrupt_jpg.is_valid


class TestSessionIsolationAndExports:
    """Verifikasi session state, isolasi EXP_CUSTOM, dan ekspor CSV/ZIP."""

    def test_page_switching_and_exp_custom_isolation(self):
        at = AppTest.from_file("app.py")
        at.run(timeout=20)

        # Pilih sampel & proses di Analisis Daun (EXP_14)
        at.radio(key="input_source_mode").set_value("Sampel Acuan Lokal").run(timeout=20)
        at.button(key="btn_run_exp14_analysis").click().run(timeout=25)
        assert len(at.exception) == 0

        std_res = at.session_state["active_standard_result"]
        assert std_res is not None
        assert std_res["measurement"]["damage_percentage"] == 0.69

        # Pindah ke mode Batch Analysis & kembali ke Satu Gambar — hasil EXP_14 tetap utuh
        at.radio(key="analysis_mode").set_value("Batch Analysis").run(timeout=20)
        assert len(at.exception) == 0

        at.radio(key="analysis_mode").set_value("Satu Gambar").run(timeout=20)
        assert len(at.exception) == 0
        assert at.session_state["active_standard_result"]["measurement"]["damage_percentage"] == 0.69

    def test_camera_fallback_without_stream_shows_clear_error(self):
        at = AppTest.from_file("app.py")
        at.run(timeout=20)
        at.radio(key="input_source_mode").set_value("Kamera Live Preview").run(timeout=20)
        assert len(at.exception) == 0

        capture_btns = [b for b in at.button if b.key == "btn_capture_camera_frame"]
        if capture_btns:
            capture_btns[0].click().run(timeout=20)
            assert len(at.exception) == 0
            assert len(at.error) >= 1
        else:
            # Pada mode headless AppTest tanpa runtime WebRTC browser, error & tombol fallback harus muncul
            assert len(at.error) >= 1
            at.button(key="btn_camera_fallback_upload").click().run(timeout=20)
            assert at.radio(key="input_source_mode").value == "Upload Gambar"

    def test_csv_and_zip_export_from_unified_pipeline(self):
        cfg = PipelineConfig.from_yaml("config/default_params.yaml")
        norm = adapt_uploaded_file(SAMPLE_LEAF_24.read_bytes(), "valid_leaf_24.jpg")
        rb = run_unified_pipeline(norm, cfg, mode_id="EXP_14")

        csv_str = create_single_result_csv(
            {"file_name": rb["file_name"], "original_width": rb["metadata"]["original_width"], "original_height": rb["metadata"]["original_height"]},
            rb["measurement"],
            {"processed_width": rb["metadata"]["processed_width"], "processed_height": rb["metadata"]["processed_height"], "bg_profile_name": "white", "kernel_shape": "ellipse", "kernel_size": 3},
        )
        assert "102204" in csv_str and "0.69" in csv_str

        zbytes = create_pipeline_visualizations_zip(rb["visualizations"], csv_str, "valid_leaf_24")
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            assert len(zf.namelist()) == 8
