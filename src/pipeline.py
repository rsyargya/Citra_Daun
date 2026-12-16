"""
pipeline.py — Pipeline terintegrasi pengolahan citra kerusakan daun sesuai PRD v1.2.

Tahapan:
1. Image loading dan preprocessing (validasi, EXIF, proportional resize).
2. Konversi RGB/BGR ke HSV.
3. Segmentasi keseluruhan objek daun dari background (background detection + inversion + contour filling).
4. Segmentasi area kerusakan berdasarkan karakteristik warna HSV (brown spot & yellowish spot).
5. Pembatasan masker kerusakan agar selalu berada di dalam masker daun (bitwise AND).
6. Morphological Opening dan Closing (noise removal & gap filling).
7. Contour Detection untuk batas daun dan area kerusakan.
8. Pixel Counting untuk menghitung luas daun dan luas kerusakan (cv2.countNonZero).
9. Perhitungan persentase kerusakan: P = (Damaged Pixels / Total Leaf Pixels) * 100%.

Visualisasi yang disediakan:
- Original Image
- HSV Segmentation
- Leaf Mask
- Damage Mask
- Morphological Result
- Contour Detection
- Final Damage Overlay

Semua parameter HSV dan morfologi dapat dikonfigurasi melalui PipelineConfig.
"""

import cv2
import numpy as np
import yaml
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path
from dataclasses import dataclass, field

from src.image_io import load_image, read_image_from_path, validate_image, get_image_metadata
from src.preprocessing import resize_proportional, convert_bgr_to_hsv, convert_bgr_to_rgb
from src.segmentation import segment_background, fill_mask_holes, segment_leaf, segment_damage
from src.morphology import clean_mask, apply_opening, apply_closing, get_structuring_element
from src.contours import (
    find_external_contours,
    get_largest_contour,
    create_mask_from_contour,
    draw_contour_overlay,
    analyze_leaf_contours,
)
from src.measurement import count_pixels, calculate_damage_percentage
from src.visualization import mask_to_rgb, create_highlight_overlay, generate_full_overlay


# ============================================================================
# Konfigurasi Pipeline (Semua parameter dapat dikonfigurasi)
# ============================================================================

@dataclass
class PipelineConfig:
    """Konfigurasi parameter pipeline pengolahan citra.
    
    Nilai di sini adalah nilai awal yang dapat diubah dan diuji pada sampel nyata.
    """
    # 1. Preprocessing
    max_dimension: int = 1600
    interpolation: str = "INTER_AREA"
    
    # 2. Segmentasi Background (Latar matte putih / cerah)
    bg_h_min: int = 0
    bg_h_max: int = 180
    bg_s_min: int = 0
    bg_s_max: int = 50       # Saturation rendah = latar putih/abu cerah
    bg_v_min: int = 160      # Value tinggi = latar terang
    bg_v_max: int = 255
    bg_include_letterbox_black: bool = True  # Margin hitam letterbox Roboflow
    bg_black_v_max: int = 35
    bg_profile_name: str = "white"
    
    # 3. Rentang HSV Kerusakan — Baseline EXP_14 (Brown Spot Murni)
    # Brown spot: Spektrum nekrotik visual kemerahan-kecokelatan (Hue 5-25)
    brown_enabled: bool = True
    brown_h_min: int = 5
    brown_h_max: int = 25
    brown_s_min: int = 45
    brown_s_max: int = 255
    brown_v_min: int = 20
    brown_v_max: int = 220
    
    # Yellowish spot: NONAKTIF secara default pada EXP_14 (belum ada ground truth independen)
    enable_yellow_detection: bool = False
    yellow_h_min: int = 25
    yellow_h_max: int = 31
    yellow_s_min: int = 50
    yellow_s_max: int = 255
    yellow_v_min: int = 70
    yellow_v_max: int = 255
    
    # 4. Morfologi Siluet Daun
    leaf_kernel_shape: str = "ellipse"
    leaf_kernel_size: int = 5
    leaf_open_iterations: int = 1
    leaf_close_iterations: int = 2
    
    # 5. Morfologi Area Kerusakan
    damage_kernel_shape: str = "ellipse"
    damage_kernel_size: int = 3
    damage_open_iterations: int = 1
    damage_close_iterations: int = 1
    
    # 6. Kontur
    min_leaf_area_ratio: float = 0.01
    border_margin: int = 2
    contour_thickness: int = 2
    
    # 7. Pengukuran
    decimal_places: int = 2

    def get_bg_profile(self) -> Dict[str, Any]:
        return {
            "h_min": self.bg_h_min, "h_max": self.bg_h_max,
            "s_min": self.bg_s_min, "s_max": self.bg_s_max,
            "v_min": self.bg_v_min, "v_max": self.bg_v_max,
            "include_letterbox_black": self.bg_include_letterbox_black,
            "black_v_max": self.bg_black_v_max,
        }

    def get_damage_ranges(self) -> Dict[str, Dict[str, Any]]:
        ranges: Dict[str, Dict[str, Any]] = {}
        if self.brown_enabled:
            ranges["brown_spot"] = {
                "h_min": self.brown_h_min, "h_max": self.brown_h_max,
                "s_min": self.brown_s_min, "s_max": self.brown_s_max,
                "v_min": self.brown_v_min, "v_max": self.brown_v_max,
            }
        if self.enable_yellow_detection:
            ranges["yellowish_spot"] = {
                "h_min": self.yellow_h_min, "h_max": self.yellow_h_max,
                "s_min": self.yellow_s_min, "s_max": self.yellow_s_max,
                "v_min": self.yellow_v_min, "v_max": self.yellow_v_max,
            }
        return ranges

    def get_leaf_morph_config(self) -> Dict[str, Any]:
        return {
            "kernel_shape": self.leaf_kernel_shape,
            "kernel_size": self.leaf_kernel_size,
            "open_iterations": self.leaf_open_iterations,
            "close_iterations": self.leaf_close_iterations,
        }

    def get_damage_morph_config(self) -> Dict[str, Any]:
        return {
            "kernel_shape": self.damage_kernel_shape,
            "kernel_size": self.damage_kernel_size,
            "open_iterations": self.damage_open_iterations,
            "close_iterations": self.damage_close_iterations,
        }

    def get_contour_config(self) -> Dict[str, Any]:
        return {
            "min_leaf_area_ratio": self.min_leaf_area_ratio,
            "border_margin": self.border_margin,
        }

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        cfg = cls()
        prep = data.get("preprocessing", {})
        cfg.max_dimension = prep.get("max_dimension", cfg.max_dimension)
        cfg.interpolation = prep.get("interpolation", cfg.interpolation)
        profiles = data.get("background_profiles", {})
        white_bg = profiles.get("white", {})
        cfg.bg_h_min = white_bg.get("h_min", cfg.bg_h_min)
        cfg.bg_h_max = white_bg.get("h_max", cfg.bg_h_max)
        cfg.bg_s_min = white_bg.get("s_min", cfg.bg_s_min)
        cfg.bg_s_max = white_bg.get("s_max", cfg.bg_s_max)
        cfg.bg_v_min = white_bg.get("v_min", cfg.bg_v_min)
        cfg.bg_v_max = white_bg.get("v_max", cfg.bg_v_max)
        dmg = data.get("damage_ranges", {})
        brown = dmg.get("brown_spot", {})
        cfg.brown_enabled = brown.get("enabled", cfg.brown_enabled)
        cfg.brown_h_min = brown.get("h_min", cfg.brown_h_min)
        cfg.brown_h_max = brown.get("h_max", cfg.brown_h_max)
        cfg.brown_s_min = brown.get("s_min", cfg.brown_s_min)
        cfg.brown_s_max = brown.get("s_max", cfg.brown_s_max)
        cfg.brown_v_min = brown.get("v_min", cfg.brown_v_min)
        cfg.brown_v_max = brown.get("v_max", cfg.brown_v_max)
        yellow = dmg.get("yellowish_spot", {})
        cfg.enable_yellow_detection = yellow.get("enabled", cfg.enable_yellow_detection)
        cfg.yellow_h_min = yellow.get("h_min", cfg.yellow_h_min)
        cfg.yellow_h_max = yellow.get("h_max", cfg.yellow_h_max)
        cfg.yellow_s_min = yellow.get("s_min", cfg.yellow_s_min)
        cfg.yellow_s_max = yellow.get("s_max", cfg.yellow_s_max)
        cfg.yellow_v_min = yellow.get("v_min", cfg.yellow_v_min)
        cfg.yellow_v_max = yellow.get("v_max", cfg.yellow_v_max)
        morph = data.get("morphology", {})
        leaf_m = morph.get("leaf_mask", {})
        cfg.leaf_kernel_shape = leaf_m.get("kernel_shape", cfg.leaf_kernel_shape)
        cfg.leaf_kernel_size = leaf_m.get("kernel_size", cfg.leaf_kernel_size)
        cfg.leaf_open_iterations = leaf_m.get("open_iterations", cfg.leaf_open_iterations)
        cfg.leaf_close_iterations = leaf_m.get("close_iterations", cfg.leaf_close_iterations)
        dmg_m = morph.get("damage_mask", {})
        cfg.damage_kernel_shape = dmg_m.get("kernel_shape", cfg.damage_kernel_shape)
        cfg.damage_kernel_size = dmg_m.get("kernel_size", cfg.damage_kernel_size)
        cfg.damage_open_iterations = dmg_m.get("open_iterations", cfg.damage_open_iterations)
        cfg.damage_close_iterations = dmg_m.get("close_iterations", cfg.damage_close_iterations)
        cnt = data.get("contour", {})
        cfg.min_leaf_area_ratio = cnt.get("min_leaf_area_ratio", cfg.min_leaf_area_ratio)
        cfg.contour_thickness = cnt.get("contour_thickness", cfg.contour_thickness)
        meas = data.get("measurement", {})
        cfg.decimal_places = meas.get("decimal_places", cfg.decimal_places)
        return cfg


# ============================================================================
# Dataclass Output Hasil Pipeline
# ============================================================================

@dataclass
class PipelineResult:
    """Hasil pemrosesan lengkap citra."""
    success: bool = False
    error_message: str = ""
    warnings: List[str] = field(default_factory=list)

    file_name: str = ""
    original_width: int = 0
    original_height: int = 0
    processed_width: int = 0
    processed_height: int = 0
    was_resized: bool = False
    scale_factor: float = 1.0

    original_bgr: Optional[np.ndarray] = None
    resized_bgr: Optional[np.ndarray] = None
    hsv_image: Optional[np.ndarray] = None

    bg_mask: Optional[np.ndarray] = None
    fg_candidate: Optional[np.ndarray] = None
    leaf_mask: Optional[np.ndarray] = None
    damage_candidate: Optional[np.ndarray] = None
    damage_in_leaf: Optional[np.ndarray] = None
    damage_mask_morphed: Optional[np.ndarray] = None
    damage_mask: Optional[np.ndarray] = None

    leaf_contour: Optional[np.ndarray] = None
    damage_contours: List[np.ndarray] = field(default_factory=list)

    leaf_pixels: int = 0
    damage_pixels: int = 0
    damage_percentage: Optional[float] = None

    # Visualisasi (Format RGB siap simpan / tampil)
    vis_original: Optional[np.ndarray] = None
    vis_hsv_segmentation: Optional[np.ndarray] = None
    vis_leaf_mask: Optional[np.ndarray] = None
    vis_damage_mask: Optional[np.ndarray] = None
    vis_morphological_result: Optional[np.ndarray] = None
    vis_contour_detection: Optional[np.ndarray] = None
    vis_final_damage_overlay: Optional[np.ndarray] = None


# ============================================================================
# Fungsi Terpisah untuk Setiap Tahap Algoritma
# ============================================================================

def stage_1_load_and_preprocess(
    image_path: str,
    max_dimension: int = 1600,
    interpolation: str = "INTER_AREA",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any], str]:
    """Tahap 1: Pembacaan citra dan preprocessing awal.
    
    - Validasi format dan integritas file.
    - Pembacaan BGR OpenCV.
    - Koreksi orientasi EXIF jika ada.
    - Resize proporsional dengan batasan sisi terpanjang (PRD §7.2).
    """
    image_bgr = read_image_from_path(image_path)
    is_valid, msg = validate_image(image_bgr)
    if not is_valid:
        return None, None, {}, msg

    metadata = get_image_metadata(image_bgr, Path(image_path).name)
    resized_bgr, resize_info = resize_proportional(image_bgr, max_dimension, interpolation)
    metadata.update(resize_info)
    return image_bgr, resized_bgr, metadata, ""


def stage_2_convert_to_hsv(image_bgr: np.ndarray) -> np.ndarray:
    """Tahap 2: Konversi ruang warna BGR ke HSV.
    
    Hue: 0-179, Saturation: 0-255, Value: 0-255.
    """
    return convert_bgr_to_hsv(image_bgr)


def stage_3_segment_leaf(
    hsv_image: np.ndarray,
    bg_profile: Dict[str, Any],
    morph_config: Optional[Dict[str, Any]] = None,
    contour_config: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[str]]:
    """Tahap 3: Segmentasi keseluruhan objek daun dari background.
    
    Prinsip Utama (PRD §7.3):
    - Dilakukan dengan mendeteksi latar belakang (background), kemudian diinversi.
    - BUKAN mendeteksi warna hijau saja!
    - Interior siluet diarsir penuh (fill_mask_holes) agar seluruh bercak nekrotik,
      cokelat, dan kuning di dalam helai daun tetap tercakup dalam masker daun.
    """
    leaf_mask, largest_contour, warnings = segment_leaf(
        hsv_image,
        bg_profile=bg_profile,
        morph_config=morph_config,
        contour_config=contour_config,
    )
    bg_mask = segment_background(
        hsv_image,
        bg_profile.get("h_min", 0), bg_profile.get("h_max", 180),
        bg_profile.get("s_min", 0), bg_profile.get("s_max", 50),
        bg_profile.get("v_min", 160), bg_profile.get("v_max", 255),
        include_letterbox_black=bg_profile.get("include_letterbox_black", False),
        black_v_max=bg_profile.get("black_v_max", 35),
    )
    return bg_mask, leaf_mask, largest_contour, warnings


def stage_4_segment_damage_hsv(
    hsv_image: np.ndarray,
    damage_ranges: Dict[str, Dict[str, Any]],
) -> np.ndarray:
    """Tahap 4: Segmentasi kandidat bercak kerusakan berdasarkan karakteristik warna HSV.
    
    Mencakup rentang warna bercak cokelat (brown_spot) dan kekuningan (yellowish_spot).
    """
    combined_candidate = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    for range_name, params in damage_ranges.items():
        lower = np.array(
            [int(params["h_min"]), int(params["s_min"]), int(params["v_min"])],
            dtype=np.uint8,
        )
        upper = np.array(
            [int(params["h_max"]), int(params["s_max"]), int(params["v_max"])],
            dtype=np.uint8,
        )
        spot_mask = cv2.inRange(hsv_image, lower, upper)
        combined_candidate = cv2.bitwise_or(combined_candidate, spot_mask)
    return combined_candidate


def stage_5_constrain_damage_to_leaf(
    candidate_damage_mask: np.ndarray,
    leaf_mask: np.ndarray,
) -> np.ndarray:
    """Tahap 5: Pembatasan masker kerusakan agar SELALU berada di dalam masker daun.
    
    Operasi: damage_mask = candidate_damage_mask AND leaf_mask.
    Piksel di luar siluet daun tidak boleh dihitung sebagai kerusakan daun.
    """
    if leaf_mask is None or cv2.countNonZero(leaf_mask) == 0:
        return np.zeros_like(candidate_damage_mask)
    return cv2.bitwise_and(candidate_damage_mask, leaf_mask)


def stage_6_morphological_cleanup(
    mask: np.ndarray,
    leaf_mask: Optional[np.ndarray] = None,
    kernel_shape: str = "ellipse",
    kernel_size: int = 3,
    open_iterations: int = 1,
    close_iterations: int = 1,
) -> np.ndarray:
    """Tahap 6: Morphological Opening dan Closing.
    
    - Opening: Menghilangkan noise kecil / piksel terisolasi (erosi lalu dilasi).
    - Closing: Menutup celah kecil pada bercak (dilasi lalu erosi).
    - Jaminan batas: Jika leaf_mask diberikan, hasil kembali di-AND agar tidak bocor keluar daun.
    """
    cleaned = clean_mask(
        mask,
        kernel_shape=kernel_shape,
        kernel_size=kernel_size,
        open_iterations=open_iterations,
        close_iterations=close_iterations,
    )
    if leaf_mask is not None:
        cleaned = cv2.bitwise_and(cleaned, leaf_mask)
    return cleaned


def stage_7_contour_detection(
    leaf_mask: np.ndarray,
    damage_mask: np.ndarray,
) -> Tuple[Optional[np.ndarray], List[np.ndarray]]:
    """Tahap 7: Contour Detection untuk batas siluet daun dan kontur bercak kerusakan."""
    leaf_contours = find_external_contours(leaf_mask)
    leaf_contour = get_largest_contour(leaf_contours)
    damage_contours = find_external_contours(damage_mask)
    return leaf_contour, damage_contours


def stage_8_and_9_pixel_counting(
    leaf_mask: np.ndarray,
    damage_mask: np.ndarray,
    decimal_places: int = 2,
) -> Dict[str, Any]:
    """Tahap 8 & 9: Pixel Counting dan perhitungan persentase kerusakan.
    
    Rumus PRD §7.7:
    Damage Percentage = (Damaged Pixels / Total Leaf Pixels) * 100%
    """
    return calculate_damage_percentage(leaf_mask, damage_mask, decimal_places)


def generate_pipeline_visualizations(
    resized_bgr: np.ndarray,
    hsv_candidate_damage: np.ndarray,
    leaf_mask: np.ndarray,
    damage_mask_raw: np.ndarray,
    damage_mask_morphed: np.ndarray,
    leaf_contour: Optional[np.ndarray],
    damage_contours: List[np.ndarray],
    contour_thickness: int = 2,
) -> Dict[str, np.ndarray]:
    """Generasi 7 visualisasi sesuai spesifikasi tugas (dalam format RGB):
    1. Original Image
    2. HSV Segmentation (Kandidat warna kerusakan HSV sebelum AND daun)
    3. Leaf Mask (Masker siluet daun utuh)
    4. Damage Mask (Masker kerusakan terikat di dalam daun sebelum morfologi)
    5. Morphological Result (Masker kerusakan setelah Opening & Closing)
    6. Contour Detection (Overlay garis batas daun hijau dan bercak merah)
    7. Final Damage Overlay (Arsiran transparan merah + garis batas kontur)
    """
    vis = {}

    # 1. Original Image
    vis["original"] = convert_bgr_to_rgb(resized_bgr)

    # 2. HSV Segmentation (kandidat kerusakan berbasis warna HSV)
    vis["hsv_segmentation"] = mask_to_rgb(hsv_candidate_damage, color_rgb=(255, 140, 0))

    # 3. Leaf Mask
    vis["leaf_mask"] = mask_to_rgb(leaf_mask, color_rgb=(0, 220, 0))

    # 4. Damage Mask (dalam daun sebelum morfologi)
    vis["damage_mask"] = mask_to_rgb(damage_mask_raw, color_rgb=(230, 40, 40))

    # 5. Morphological Result (setelah opening & closing)
    vis["morphological_result"] = mask_to_rgb(damage_mask_morphed, color_rgb=(255, 60, 60))

    # 6. Contour Detection
    contour_canvas = draw_contour_overlay(
        resized_bgr,
        leaf_contour=leaf_contour,
        damage_contours=damage_contours,
        leaf_color=(0, 255, 0),    # BGR Hijau
        damage_color=(0, 0, 255),  # BGR Merah
        thickness=contour_thickness,
    )
    vis["contour_detection"] = convert_bgr_to_rgb(contour_canvas)

    # 7. Final Damage Overlay (highlight transparan + kontur)
    vis["final_damage_overlay"] = generate_full_overlay(
        resized_bgr,
        leaf_contour=leaf_contour,
        damage_contours=damage_contours,
        damage_mask=damage_mask_morphed,
        thickness=contour_thickness,
        highlight_damage=True,
    )

    return vis


# ============================================================================
# Eksekutor Pipeline End-to-End
# ============================================================================

def process_image_pipeline(
    image_path: str,
    config: Optional[PipelineConfig] = None,
) -> PipelineResult:
    """Eksekusi pipeline lengkap dari input path gambar sampai seluruh visualisasi."""
    cfg = config or PipelineConfig()
    result = PipelineResult(file_name=Path(image_path).name)

    # Tahap 1: Load dan Preprocessing
    orig_bgr, resized_bgr, meta, err = stage_1_load_and_preprocess(
        image_path, cfg.max_dimension, cfg.interpolation
    )
    if orig_bgr is None:
        result.error_message = f"Tahap 1 Gagal: {err}"
        return result

    result.original_bgr = orig_bgr
    result.resized_bgr = resized_bgr
    result.original_width = meta.get("original_width", 0)
    result.original_height = meta.get("original_height", 0)
    result.processed_width = meta.get("new_size", (0, 0))[0]
    result.processed_height = meta.get("new_size", (0, 0))[1]
    result.was_resized = meta.get("was_resized", False)
    result.scale_factor = meta.get("scale_factor", 1.0)

    # Tahap 2: BGR -> HSV
    hsv_image = stage_2_convert_to_hsv(resized_bgr)
    result.hsv_image = hsv_image

    # Tahap 3: Segmentasi Daun Keseluruhan (Inversi Background)
    bg_mask, leaf_mask, leaf_contour, warnings = stage_3_segment_leaf(
        hsv_image,
        bg_profile=cfg.get_bg_profile(),
        morph_config=cfg.get_leaf_morph_config(),
        contour_config=cfg.get_contour_config(),
    )
    result.bg_mask = bg_mask
    result.leaf_mask = leaf_mask
    result.leaf_contour = leaf_contour
    result.warnings.extend(warnings)

    if leaf_contour is None or cv2.countNonZero(leaf_mask) == 0:
        result.error_message = "Tahap 3 Gagal: Siluet daun tidak terdeteksi."
        return result

    # Tahap 4: Segmentasi Warna Kerusakan HSV
    damage_candidate = stage_4_segment_damage_hsv(
        hsv_image, cfg.get_damage_ranges()
    )
    result.damage_candidate = damage_candidate

    # Tahap 5: Pembatasan Kerusakan di Dalam Masker Daun
    damage_in_leaf = stage_5_constrain_damage_to_leaf(
        damage_candidate, leaf_mask
    )
    result.damage_in_leaf = damage_in_leaf

    # Tahap 6: Morphological Opening dan Closing
    damage_morphed = stage_6_morphological_cleanup(
        damage_in_leaf,
        leaf_mask=leaf_mask,
        kernel_shape=cfg.damage_kernel_shape,
        kernel_size=cfg.damage_kernel_size,
        open_iterations=cfg.damage_open_iterations,
        close_iterations=cfg.damage_close_iterations,
    )
    result.damage_mask_morphed = damage_morphed
    result.damage_mask = damage_morphed

    # Tahap 7: Contour Detection
    final_leaf_cnt, damage_cnts = stage_7_contour_detection(
        leaf_mask, damage_morphed
    )
    result.leaf_contour = final_leaf_cnt
    result.damage_contours = damage_cnts

    # Tahap 8 & 9: Pixel Counting dan Persentase Kerusakan
    calc = stage_8_and_9_pixel_counting(
        leaf_mask, damage_morphed, cfg.decimal_places
    )
    result.leaf_pixels = calc["leaf_pixels"]
    result.damage_pixels = calc["damage_pixels"]
    result.damage_percentage = calc["damage_percentage"]

    if not calc["is_valid"]:
        result.error_message = f"Tahap 8/9 Gagal: {calc['error_message']}"
        return result

    # Visualisasi
    vis = generate_pipeline_visualizations(
        resized_bgr,
        damage_candidate,
        leaf_mask,
        damage_in_leaf,
        damage_morphed,
        final_leaf_cnt,
        damage_cnts,
        cfg.contour_thickness,
    )
    result.vis_original = vis["original"]
    result.vis_hsv_segmentation = vis["hsv_segmentation"]
    result.vis_leaf_mask = vis["leaf_mask"]
    result.vis_damage_mask = vis["damage_mask"]
    result.vis_morphological_result = vis["morphological_result"]
    result.vis_contour_detection = vis["contour_detection"]
    result.vis_final_damage_overlay = vis["final_damage_overlay"]

    result.success = True
    return result
