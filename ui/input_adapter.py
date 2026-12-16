"""
ui/input_adapter.py — Input Adapter Terpadu (Upload Gambar, Kamera Live, & Sampel Acuan)
serta Eksekutor Pipeline EXP_14 / EXP_CUSTOM.

Menjamin:
- Jalur Upload dan Kamera menghasilkan representasi citra BGR yang identik dan valid.
- Kedua jalur melewati pipeline EXP_14 yang sama persis tanpa duplikasi algoritma.
- Metadata hasil (sumber input, waktu, mode eksperimen, ID konfigurasi, parameter) tercatat rapi.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np

from src.image_io import (
    validate_file_format,
    read_image_from_bytes,
    read_image_from_path,
    validate_image,
    correct_exif_orientation,
)
from src.preprocessing import preprocess_image
from src.segmentation import segment_leaf
from src.measurement import calculate_damage_percentage
from src.pipeline import (
    PipelineConfig,
    stage_4_segment_damage_hsv,
    stage_5_constrain_damage_to_leaf,
    stage_6_morphological_cleanup,
    stage_7_contour_detection,
    generate_pipeline_visualizations,
)


MAX_UPLOAD_MB = 20.0


@dataclass
class NormalizedImageInput:
    """Representasi input citra terstandarisasi untuk pipeline EXP_14."""
    image_bgr: Optional[np.ndarray] = None
    source_type: str = "upload"  # "upload" | "camera" | "sample"
    source_name: str = ""
    width: int = 0
    height: int = 0
    file_size_bytes: int = 0
    is_valid: bool = False
    error_message: str = ""


def adapt_uploaded_file(
    file_bytes: bytes,
    file_name: str,
    max_size_mb: float = MAX_UPLOAD_MB,
) -> NormalizedImageInput:
    """Validasi dan normalisasi berkas unggahan (JPG/JPEG/PNG) ke format BGR terstandar."""
    if not file_bytes:
        return NormalizedImageInput(
            source_type="upload",
            source_name=file_name,
            is_valid=False,
            error_message="Berkas unggahan kosong (0 byte).",
        )

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        return NormalizedImageInput(
            source_type="upload",
            source_name=file_name,
            file_size_bytes=len(file_bytes),
            is_valid=False,
            error_message=f"Ukuran berkas ({size_mb:.1f} MB) melebihi batas maksimum {max_size_mb:.0f} MB.",
        )

    fmt_ok, fmt_msg = validate_file_format(file_name)
    if not fmt_ok:
        return NormalizedImageInput(
            source_type="upload",
            source_name=file_name,
            file_size_bytes=len(file_bytes),
            is_valid=False,
            error_message=fmt_msg,
        )

    img_bgr = read_image_from_bytes(file_bytes)
    if img_bgr is None:
        return NormalizedImageInput(
            source_type="upload",
            source_name=file_name,
            file_size_bytes=len(file_bytes),
            is_valid=False,
            error_message="Berkas tidak dapat didekode sebagai citra. Kemungkinan berkas rusak atau korup.",
        )

    img_bgr = correct_exif_orientation(file_bytes, img_bgr)
    valid_ok, valid_msg = validate_image(img_bgr)
    if not valid_ok:
        return NormalizedImageInput(
            source_type="upload",
            source_name=file_name,
            file_size_bytes=len(file_bytes),
            is_valid=False,
            error_message=valid_msg,
        )

    h, w = img_bgr.shape[:2]
    return NormalizedImageInput(
        image_bgr=img_bgr,
        source_type="upload",
        source_name=file_name,
        width=w,
        height=h,
        file_size_bytes=len(file_bytes),
        is_valid=True,
        error_message="",
    )


def adapt_camera_frame(
    frame_bgr: Optional[np.ndarray],
    source_name: Optional[str] = None,
) -> NormalizedImageInput:
    """Normalisasi frame beku kamera menjadi NormalizedImageInput yang identik dengan upload."""
    if frame_bgr is None:
        return NormalizedImageInput(
            source_type="camera",
            source_name=source_name or "camera_capture.png",
            is_valid=False,
            error_message="Frame kamera kosong atau gagal diambil.",
        )

    arr = np.ascontiguousarray(frame_bgr)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    valid_ok, valid_msg = validate_image(arr)
    if not valid_ok:
        return NormalizedImageInput(
            source_type="camera",
            source_name=source_name or "camera_capture.png",
            is_valid=False,
            error_message=f"Frame kamera tidak valid: {valid_msg}",
        )

    h, w = arr.shape[:2]
    ts_name = source_name or f"camera_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    return NormalizedImageInput(
        image_bgr=arr,
        source_type="camera",
        source_name=ts_name,
        width=w,
        height=h,
        file_size_bytes=int(arr.nbytes),
        is_valid=True,
        error_message="",
    )


def adapt_sample_file(file_path: str, display_name: Optional[str] = None) -> NormalizedImageInput:
    """Normalisasi sampel citra lokal ke NormalizedImageInput."""
    img_bgr = read_image_from_path(file_path)
    valid_ok, valid_msg = validate_image(img_bgr)
    if not valid_ok or img_bgr is None:
        return NormalizedImageInput(
            source_type="sample",
            source_name=display_name or file_path,
            is_valid=False,
            error_message=valid_msg,
        )
    h, w = img_bgr.shape[:2]
    return NormalizedImageInput(
        image_bgr=img_bgr,
        source_type="sample",
        source_name=display_name or file_path.split("\\")[-1].split("/")[-1],
        width=w,
        height=h,
        file_size_bytes=int(img_bgr.nbytes),
        is_valid=True,
        error_message="",
    )


def run_unified_pipeline(
    normalized_input: NormalizedImageInput,
    cfg: PipelineConfig,
    mode_id: str = "EXP_14",
) -> Dict[str, Any]:
    """
    Jalankan pipeline segmentasi HSV & analisis kontur secara deterministik.
    Digunakan bersama oleh jalur Upload, Kamera, Sampel, dan Kalibrasi Eksperimental.
    """
    if not normalized_input.is_valid or normalized_input.image_bgr is None:
        raise ValueError(normalized_input.error_message or "Input citra tidak valid.")

    image_bgr = normalized_input.image_bgr

    resized_bgr, hsv_image, resize_info = preprocess_image(
        image_bgr,
        max_dimension=cfg.max_dimension,
        interpolation=cfg.interpolation,
    )
    leaf_mask, leaf_cnt, leaf_warnings = segment_leaf(
        hsv_image=hsv_image,
        bg_profile=cfg.get_bg_profile(),
        morph_config=cfg.get_leaf_morph_config(),
        contour_config=cfg.get_contour_config(),
    )
    damage_candidate = stage_4_segment_damage_hsv(hsv_image, cfg.get_damage_ranges())
    damage_in_leaf = stage_5_constrain_damage_to_leaf(damage_candidate, leaf_mask)
    damage_morphed = stage_6_morphological_cleanup(
        damage_in_leaf,
        leaf_mask=leaf_mask,
        kernel_shape=cfg.damage_kernel_shape,
        kernel_size=cfg.damage_kernel_size,
        open_iterations=cfg.damage_open_iterations,
        close_iterations=cfg.damage_close_iterations,
    )
    leaf_cnt, dmg_cnts = stage_7_contour_detection(leaf_mask, damage_morphed)
    meas = calculate_damage_percentage(leaf_mask, damage_morphed, cfg.decimal_places)
    vis = generate_pipeline_visualizations(
        resized_bgr=resized_bgr,
        hsv_candidate_damage=damage_candidate,
        leaf_mask=leaf_mask,
        damage_mask_raw=damage_in_leaf,
        damage_mask_morphed=damage_morphed,
        leaf_contour=leaf_cnt,
        damage_contours=dmg_cnts,
        contour_thickness=cfg.contour_thickness,
    )

    metadata = {
        "source_name": normalized_input.source_name,
        "source_type": normalized_input.source_type,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "experiment_mode": mode_id,
        "config_id": mode_id,
        "original_width": normalized_input.width,
        "original_height": normalized_input.height,
        "processed_width": int(resized_bgr.shape[1]),
        "processed_height": int(resized_bgr.shape[0]),
        "parameters": {
            "brown_h": [cfg.brown_h_min, cfg.brown_h_max],
            "brown_s": [cfg.brown_s_min, cfg.brown_s_max],
            "brown_v": [cfg.brown_v_min, cfg.brown_v_max],
            "yellow_enabled": cfg.enable_yellow_detection,
            "kernel": f"{cfg.damage_kernel_shape} {cfg.damage_kernel_size}x{cfg.damage_kernel_size}",
            "open_iter": cfg.damage_open_iterations,
            "close_iter": cfg.damage_close_iterations,
        },
    }

    return {
        "file_name": normalized_input.source_name,
        "source_type": normalized_input.source_type,
        "metadata": metadata,
        "image_bgr": image_bgr,
        "resized_bgr": resized_bgr,
        "hsv_image": hsv_image,
        "leaf_mask": leaf_mask,
        "damage_mask": damage_morphed,
        "damage_candidate": damage_candidate,
        "damage_in_leaf": damage_in_leaf,
        "leaf_contour": leaf_cnt,
        "damage_contours": dmg_cnts,
        "num_contours": len(dmg_cnts),
        "measurement": meas,
        "warnings": leaf_warnings,
        "visualizations": vis,
    }
