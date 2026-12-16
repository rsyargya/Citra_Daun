"""
test_image_renderer.py — Unit & Integration tests untuk memastikan seluruh gambar
(Preview, Original, Final Overlay, dan ketiga mode Inspector 7 Tahap) dirender
sebagai Data URI Base64 yang valid, flush-left (tanpa indentasi code block),
dan tahan rerun / akses IP LAN.
"""

import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import PipelineConfig
from ui.image_renderer import prepare_display_rgb, encode_rgb_to_base64_uri, build_image_data_uri
from ui.input_adapter import adapt_uploaded_file, run_unified_pipeline
from ui.inspector import extract_seven_stages


SAMPLE_JPG = Path("tests/assets/acceptance/valid_leaf_24.jpg")
SAMPLE_PNG = Path("tests/assets/acceptance/valid_leaf_56.png")


class TestImageRendererUnit:
    """Verifikasi konversi BGR/RGB, encoding Base64 PNG, dan penanganan array tidak valid."""

    def test_bgr_and_rgb_produce_valid_base64_png(self):
        bgr = cv2.imread(str(SAMPLE_JPG), cv2.IMREAD_COLOR)
        assert bgr is not None
        uri = build_image_data_uri(bgr, color_format="BGR")
        assert uri is not None and uri.startswith("data:image/jpeg;base64,")

        raw_img = base64.b64decode(uri.split(",", 1)[1])
        decoded = Image.open(io.BytesIO(raw_img))
        assert decoded.format == "JPEG"
        assert decoded.size == (bgr.shape[1], bgr.shape[0])

    def test_grayscale_and_png_upload_rendering(self):
        gray = np.zeros((100, 120), dtype=np.uint8)
        gray[20:80, 30:90] = 255
        uri_gray = build_image_data_uri(gray, color_format="RGB")
        assert uri_gray is not None and uri_gray.startswith("data:image/jpeg;base64,")

        bgr = cv2.imread(str(SAMPLE_PNG), cv2.IMREAD_COLOR)
        assert bgr is not None
        rgb = prepare_display_rgb(bgr, color_format="BGR")
        assert rgb is not None and rgb.dtype == np.uint8 and rgb.shape[2] == 3
        uri = encode_rgb_to_base64_uri(rgb, use_jpeg=False)
        assert uri is not None and uri.startswith("data:image/png;base64,")

    def test_invalid_inputs_return_none_safely(self):
        assert prepare_display_rgb(None) is None
        assert prepare_display_rgb(np.array([])) is None
        assert build_image_data_uri(None) is None


class TestInspectorSevenStagesAllModes:
    """Verifikasi seluruh 7 tahapan Inspector dan ketiga modenya (Large, Compare, Grid 7)."""

    def test_all_seven_stages_non_none_valid_and_convertible(self):
        cfg = PipelineConfig.from_yaml("config/default_params.yaml")
        norm = adapt_uploaded_file(SAMPLE_JPG.read_bytes(), "valid_leaf_24.jpg")
        rb = run_unified_pipeline(norm, cfg, mode_id="EXP_14")
        stages = extract_seven_stages(rb, cfg)

        assert len(stages) == 7
        for stg in stages:
            arr = stg["image"]
            assert arr is not None
            assert isinstance(arr, np.ndarray)
            assert arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8
            uri = build_image_data_uri(arr, color_format="RGB")
            assert uri is not None and uri.startswith("data:image/jpeg;base64,")

    def test_large_viewer_dropdown_all_7_stages_compare_view_and_grid_7(self):
        at = AppTest.from_file("app.py")
        at.run(timeout=20)

        # Pilih sampel & proses EXP_14
        at.radio(key="input_source_mode").set_value("Sampel Acuan Lokal").run(timeout=20)
        at.button(key="btn_run_exp14_analysis").click().run(timeout=25)
        assert len(at.exception) == 0

        # A. Large Image Viewer: Uji setiap tahap 01..07 termasuk 03 — Leaf Mask
        stage_options = at.selectbox(key="main_inspector_inspector_stage_sel").options
        assert len(stage_options) == 7
        for opt in stage_options:
            at.selectbox(key="main_inspector_inspector_stage_sel").set_value(opt).run(timeout=20)
            assert len(at.exception) == 0
            imgs = [m.value for m in at.markdown if "data:image/jpeg;base64," in m.value]
            assert len(imgs) >= 4
            assert all(t.startswith("<figure") for t in imgs)
            assert not any("/media/" in t for t in imgs)

        # B. Compare View
        at.radio(key="main_inspector_inspector_mode").set_value("Compare View").run(timeout=20)
        assert len(at.exception) == 0
        cmp_imgs = [m.value for m in at.markdown if "data:image/jpeg;base64," in m.value]
        assert len(cmp_imgs) >= 5

        # C. Grid 7
        at.radio(key="main_inspector_inspector_mode").set_value("Grid 7").run(timeout=20)
        assert len(at.exception) == 0
        grid_imgs = [m.value for m in at.markdown if "data:image/jpeg;base64," in m.value]
        assert len(grid_imgs) >= 10

        # Rerun / Mode switch preservation
        at.radio(key="analysis_mode").set_value("Batch Analysis").run(timeout=20)
        at.radio(key="analysis_mode").set_value("Satu Gambar").run(timeout=20)
        assert len(at.exception) == 0
        rerun_imgs = [m.value for m in at.markdown if "data:image/jpeg;base64," in m.value]
        assert len(rerun_imgs) >= 3
