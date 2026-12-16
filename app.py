"""
app.py — Leaf Damage Detector
Modern Botanical Research Lab / Scientific Computer Vision Workspace

Penelitian:
"Sistem Pengukuran Persentase Luas Bercak Cokelat pada Daun Almond (Prunus dulcis)
Menggunakan Segmentasi Warna HSV dan Analisis Kontur."

Ketentuan Teknis:
- Murni Traditional Computer Vision (OpenCV + NumPy), tanpa YOLO atau Deep Learning.
- Baseline Terkunci: EXP_14 (Hue 5-25, Saturation 45-255, Value 20-220, Yellow Nonaktif,
  Morfologi Ellipse 3x3 Opening 1x Closing 1x, Kontur Eksternal, Pixel Counting).
- Input Hybrid: Upload Gambar & Kamera Live Preview (streamlit-webrtc) menyatu ke pipeline EXP_14.
- Pengukuran hanya karakteristik visual (tanpa diagnosis biologis hama/penyakit).
"""

import copy
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.contours import find_external_contours
from src.dataset import process_single_batch_item, generate_batch_summary_csv
from src.export import create_single_result_csv, create_pipeline_visualizations_zip
from src.image_io import read_image_from_bytes, validate_image
from src.pipeline import PipelineConfig
from src.preprocessing import convert_bgr_to_rgb

from ui.theme import inject_theme, render_workspace_header
from ui.input_adapter import (
    NormalizedImageInput,
    adapt_uploaded_file,
    adapt_sample_file,
    run_unified_pipeline,
)
from ui.camera import render_hybrid_camera_capture
from ui.inspector import render_inspector_workspace
from ui.image_renderer import render_responsive_image


# ==============================================================================
# Konfigurasi Halaman & Tema
# ==============================================================================
st.set_page_config(
    page_title="Leaf Damage Detector | Botanical Research Lab",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()

NAV_PAGES = [
    "Analisis Daun",
    "Batch Analysis",
    "Kalibrasi Eksperimental",
    "Metodologi & Validasi",
]


# ==============================================================================
# Helper & State Management
# ==============================================================================
def init_session_state():
    """Inisialisasi state sesi secara terisolasi antar sumber input dan mode."""
    defaults = {
        "nav_page": "Analisis Daun",
        "analysis_mode": "Satu Gambar",
        "input_source_mode": "Upload Gambar",
        "upload_input": None,
        "upload_result": None,
        "camera_frozen_input": None,
        "camera_result": None,
        "sample_input": None,
        "sample_result": None,
        "active_standard_result": None,
        "experimental_result": None,
        "batch_results": None,
        "batch_visualizations": {},
        "batch_source_label": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


@st.cache_data
def get_baseline_config() -> PipelineConfig:
    """Muat konfigurasi resmi EXP_14 dari config/default_params.yaml."""
    return PipelineConfig.from_yaml("config/default_params.yaml")


def get_available_sample_images() -> Dict[str, str]:
    """Daftar sampel citra terverifikasi dari dataset lokal."""
    samples = {}
    valid_dir = Path("Dataset/raw/Mites_Project.v9i.coco-segmentation/valid")
    test_dir = Path("Dataset/raw/Mites_Project.v9i.coco-segmentation/test")
    targets = [
        ("leaf_24 (Validasi — Bercak Cokelat ~0.69%)", valid_dir, "*leaf_24_jpg*"),
        ("leaf_75 (Validasi — Bercak Cokelat ~0.30%)", valid_dir, "*leaf_75_jpg*"),
        ("leaf_56 (Validasi — Bercak Cokelat ~0.24%)", valid_dir, "*leaf_56_jpg*"),
        ("leaf_22 (Validasi — Bercak Cokelat ~0.11%)", valid_dir, "*leaf_22_jpg*"),
        ("leaf_82 (Validasi — Bercak Cokelat ~0.06%)", valid_dir, "*leaf_82_jpg*"),
        ("leaf_58 (Validasi — Kontrol ~0.01%)", valid_dir, "*leaf_58_jpg*"),
        ("leaf_36 (Test — Bercak Cokelat ~0.65%)", test_dir, "*leaf_36_jpg*"),
        ("leaf_74 (Test — Bercak Cokelat ~0.33%)", test_dir, "*leaf_74_jpg*"),
    ]
    for label, folder, pattern in targets:
        if folder.exists():
            matched = list(folder.glob(pattern))
            if matched:
                samples[label] = str(matched[0])
    return samples


def switch_to_upload_mode():
    """Callback fallback dari Kamera ke Upload Gambar."""
    st.session_state["input_source_mode"] = "Upload Gambar"


INSIGHT_DISCLAIMER = (
    "Adaptasi skala pembanding visual dari Pedoman Pendaftaran dan Deskripsi Varietas Hortikultura "
    "(Direktorat Perbenihan Hortikultura, Kementerian Pertanian, 2019), bukan ambang pengendalian OPT khusus daun almond. "
    "Persentase berasal dari segmentasi warna HSV; warna cokelat tidak selalu berarti jaringan mati, "
    "sistem tidak mengidentifikasi jenis hama/patogen, dan persentase bukan keputusan otomatis pemetikan."
)


def compute_raw_damage_percentage(
    leaf_pixels: Optional[int],
    damage_pixels: Optional[int],
    fallback_pct: Optional[float] = None,
) -> Optional[float]:
    """Hitung persentase kerusakan mentah (tanpa pembulatan) dari jumlah piksel aktual."""
    if leaf_pixels is not None and leaf_pixels > 0 and damage_pixels is not None:
        return (float(damage_pixels) / float(leaf_pixels)) * 100.0
    if fallback_pct is not None:
        return float(fallback_pct)
    return None


def classify_damage_insight(raw_percentage: Optional[float]) -> Dict[str, str]:
    """Klasifikasikan kategori visual berdasarkan persentase mentah (adaptasi skala Kementan 2019)."""
    if raw_percentage is None:
        return {
            "category": "Tidak valid",
            "badge_cls": "badge-neutral",
            "text": "Pengukuran persentase tidak tersedia karena masker daun tidak valid. Periksa kembali citra masukan.",
        }
    if raw_percentage <= 0.0:
        return {
            "category": "Tidak terdeteksi",
            "badge_cls": "badge-forest",
            "text": "Tidak ditemukan piksel yang memenuhi kriteria bercak cokelat. Tidak perlu memetik daun; lanjutkan pemantauan rutin.",
        }
    if raw_percentage <= 25.0:
        return {
            "category": "Ringan",
            "badge_cls": "badge-forest",
            "text": "Bercak cokelat terdeteksi pada sebagian kecil area daun. Belum perlu memetik daun; dokumentasikan dan pantau perubahan.",
        }
    if raw_percentage <= 50.0:
        return {
            "category": "Sedang",
            "badge_cls": "badge-amber",
            "text": "Area bercak cukup luas. Lakukan pemeriksaan fisik daun atas/bawah serta daun sekitar sebelum menentukan tindakan.",
        }
    if raw_percentage <= 75.0:
        return {
            "category": "Berat",
            "badge_cls": "badge-terracotta",
            "text": "Sebagian besar area daun memenuhi kriteria bercak cokelat. Prioritaskan pemeriksaan fisik; pemetikan dapat dipertimbangkan bila jaringan mengering.",
        }
    return {
        "category": "Sangat berat",
        "badge_cls": "badge-terracotta",
        "text": "Area bercak sangat dominan (>75%). Prioritas pemeriksaan tinggi; verifikasi overlay dan kondisi fisik sebelum mempertimbangkan pemetikan daun individual.",
    }


INSIGHT_CATEGORIES_ORDER = [
    "Tidak terdeteksi",
    "Ringan",
    "Sedang",
    "Berat",
    "Sangat berat",
]


def build_single_image_insight(
    leaf_pixels: Optional[int],
    damage_pixels: Optional[int],
    raw_percentage: Optional[float],
    num_contours: Optional[int] = None,
    display_percentage: Optional[float] = None,
) -> Dict[str, Any]:
    """Bangun Insight 4 bagian: Interpretasi, Evaluasi Hasil, Rekomendasi Tindakan, dan Status Pemetikan."""
    cls_info = classify_damage_insight(raw_percentage)
    cat = cls_info["category"]

    if raw_percentage is None or leaf_pixels is None or leaf_pixels <= 0 or damage_pixels is None:
        return {
            "category": "Tidak valid",
            "badge_cls": "badge-neutral",
            "text": cls_info["text"],
            "interpretation": "Hasil pengukuran tidak dapat ditafsirkan karena masker daun belum terbentuk secara valid.",
            "evaluation": "Kegagalan pembentukan masker biasanya terjadi jika objek daun terpotong atau tidak terpisah jelas dari latar belakang.",
            "actions": [
                "Pastikan foto menampilkan satu helai daun utuh di atas latar belakang polos.",
                "Ambil ulang gambar dengan pencahayaan merata lalu jalankan analisis kembali.",
            ],
            "picking_status": "Perlu pemeriksaan",
            "picking_reason": "Masker daun tidak valid sehingga foto perlu diperiksa dan dianalisis ulang sebelum mengambil keputusan.",
        }

    non_damage_pct = max(0.0, 100.0 - float(raw_percentage))
    region_note = ""
    if num_contours is not None:
        if int(num_contours) == 1:
            region_note = " Area yang terdeteksi membentuk satu wilayah terhubung pada overlay."
        elif int(num_contours) > 1:
            region_note = " Area yang terdeteksi tampak tersebar dalam beberapa wilayah terpisah pada overlay."

    if cat == "Tidak terdeteksi":
        interpretation = (
            "Tidak ditemukan piksel yang memenuhi kriteria warna bercak cokelat pada area daun. "
            "Hasil ini belum tentu berarti daun pasti sehat karena gejala awal di luar spektrum cokelat tidak ikut terdeteksi."
        )
        evaluation = (
            "Seluruh area daun berada di luar rentang warna bercak cokelat yang digunakan sistem. "
            "Tetap perhatikan kesesuaian masker daun dan kondisi pencahayaan agar perubahan warna tipis tidak terlewat."
        )
        actions = [
            "Tidak perlu memetik daun berdasarkan hasil ini.",
            "Lanjutkan pemantauan rutin.",
            "Periksa kondisi visual daun jika terdapat gejala lain di luar warna cokelat.",
        ]
        picking_status = "Tidak perlu"
        picking_reason = "Tidak ada area bercak cokelat yang terdeteksi sehingga daun cukup dipantau secara rutin."
    elif cat == "Ringan":
        interpretation = (
            "Area bercak yang terdeteksi relatif kecil dibandingkan keseluruhan permukaan daun. "
            "Sebagian besar area daun tidak memenuhi kriteria warna bercak, namun bukan berarti seluruh bagian tersebut pasti sehat."
        )
        evaluation = (
            f"Sekitar {non_damage_pct:.2f}% area daun berada di luar kriteria warna bercak.{region_note} "
            "Pastikan penandaan pada overlay sesuai dengan bercak nyata dan bukan bayangan atau pantulan cahaya."
        )
        actions = [
            "Belum perlu memetik daun hanya berdasarkan persentase.",
            "Dokumentasikan dan pantau perubahan bercak pada pengamatan berikutnya.",
            "Periksa kondisi daun lain di sekitarnya.",
        ]
        picking_status = "Tidak perlu"
        picking_reason = "Cakupan bercak masih relatif kecil sehingga belum memerlukan pemetikan daun."
    elif cat == "Sedang":
        interpretation = (
            "Area bercak yang terdeteksi sudah cukup luas pada permukaan daun. "
            "Kondisi ini memerlukan pemeriksaan langsung untuk memastikan penyebab perubahan warna."
        )
        evaluation = (
            f"Masih terdapat sekitar {non_damage_pct:.2f}% area daun di luar kriteria bercak, yang belum tentu seluruhnya jaringan sehat.{region_note} "
            "Periksa kesesuaian masker daun dan batas bercak terhadap foto asli."
        )
        actions = [
            "Lakukan pemeriksaan fisik terhadap daun secara langsung.",
            "Periksa permukaan bawah dan atas daun serta daun di sekitarnya.",
            "Identifikasi kemungkinan penyebab sebelum menentukan pemetikan atau pengendalian.",
        ]
        picking_status = "Perlu pemeriksaan"
        picking_reason = "Cakupan bercak cukup luas sehingga perlu pemeriksaan fisik dan identifikasi penyebab sebelum memutuskan pemetikan."
    elif cat == "Berat":
        interpretation = (
            "Sebagian besar area daun memenuhi kriteria warna bercak cokelat (>50%–75%). "
            "Perubahan warna sudah dominan sehingga kondisi fisik daun perlu segera diperiksa."
        )
        evaluation = (
            f"Tersisa sekitar {non_damage_pct:.2f}% area daun di luar kriteria warna bercak.{region_note} "
            "Pastikan kesesuaian overlay dengan foto asli agar bayangan gelap tidak ikut terbaca sebagai bercak."
        )
        actions = [
            "Prioritaskan pemeriksaan kondisi fisik daun secara langsung.",
            "Jika sebagian besar jaringan telah mengering atau mengalami nekrosis berat, pemetikan daun yang terdampak dapat dipertimbangkan.",
            "Jangan menerapkan perlakuan pestisida atau fungisida sebelum penyebab biologis diketahui.",
        ]
        picking_status = "Dapat dipertimbangkan"
        picking_reason = "Cakupan bercak sudah dominan; pemetikan daun terdampak dapat dipertimbangkan bila pemeriksaan fisik mengonfirmasi jaringan mengering atau nekrosis berat."
    else:
        interpretation = (
            "Area yang terdeteksi sebagai bercak cokelat sangat dominan (>75%) dan mencakup hampir seluruh daun. "
            "Kondisi ini berstatus prioritas pemeriksaan tinggi dan perlu diverifikasi langsung."
        )
        evaluation = (
            "Area daun di luar kriteria bercak sangat sedikit." + region_note + " "
            "Verifikasi hasil overlay terhadap foto asli untuk memastikan bayangan gelap atau latar belakang tidak ikut tersegmentasi."
        )
        actions = [
            "Prioritas pemeriksaan tinggi: verifikasi hasil overlay dan kondisi fisik daun.",
            "Jika sebagian besar jaringan benar-benar mati atau kerusakan infeksius terkonfirmasi, pemetikan daun individual dapat dipertimbangkan sebagai tindakan sanitasi.",
            "Jangan melakukan pemusnahan tanaman atau cabang hanya berdasarkan persentase satu daun.",
        ]
        picking_status = "Dapat dipertimbangkan"
        picking_reason = "Deteksi sangat dominan (>75%); pemetikan daun individual dapat dipertimbangkan sebagai sanitasi hanya setelah overlay dan kondisi fisik diverifikasi."

    return {
        "category": cat,
        "badge_cls": cls_info["badge_cls"],
        "text": cls_info["text"],
        "interpretation": interpretation,
        "evaluation": evaluation,
        "actions": actions,
        "picking_status": picking_status,
        "picking_reason": picking_reason,
    }


def render_insight_panel(insight: Dict[str, Any], show_disclaimer: bool = True) -> None:
    """Render panel Insight 4 bagian menggunakan komponen standar Streamlit."""
    with st.container(border=True):
        st.markdown("**Insight Analisis**")
        st.markdown(f"**1. Interpretasi Kondisi Daun**\n\n{insight.get('interpretation', '')}")
        st.markdown(f"**2. Evaluasi Hasil Segmentasi**\n\n{insight.get('evaluation', '')}")
        actions_md = "\n".join(f"- {item}" for item in insight.get("actions", []))
        st.markdown(f"**3. Rekomendasi Tindakan**\n{actions_md}")
        st.markdown(
            f"**4. Status Pemetikan Daun:** `{insight.get('picking_status', 'Perlu pemeriksaan')}` — {insight.get('picking_reason', '')}"
        )
        if show_disclaimer:
            st.caption(INSIGHT_DISCLAIMER)


def compute_batch_insight_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Hitung ringkasan Insight batch hanya dari citra yang berhasil dan memiliki pengukuran valid."""
    total_count = len(results)
    valid_items: List[Dict[str, Any]] = []
    failed_count = 0
    dist: Dict[str, int] = {k: 0 for k in INSIGHT_CATEGORIES_ORDER}

    for item in results:
        leaf_px = item.get("leaf_pixels")
        dmg_px = item.get("damage_pixels")
        pct_disp = item.get("damage_percentage")
        if item.get("status") == "Berhasil" and leaf_px is not None and int(leaf_px) > 0 and pct_disp is not None:
            raw_pct = compute_raw_damage_percentage(int(leaf_px), int(dmg_px or 0), pct_disp)
            cat = classify_damage_insight(raw_pct)["category"]
            if cat in dist:
                dist[cat] += 1
            valid_items.append(
                {
                    "file_name": item.get("file_name", "-"),
                    "raw_pct": float(raw_pct),
                    "disp_pct": float(pct_disp),
                    "category": cat,
                }
            )
        else:
            failed_count += 1

    if not valid_items:
        return {
            "total_count": total_count,
            "valid_count": 0,
            "failed_count": failed_count,
            "mean_pct": None,
            "median_pct": None,
            "max_item": None,
            "min_item": None,
            "distribution": dist,
            "top3": [],
        }

    pct_series = pd.Series([x["disp_pct"] for x in valid_items], dtype=float)
    sorted_desc = sorted(valid_items, key=lambda x: x["raw_pct"], reverse=True)
    return {
        "total_count": total_count,
        "valid_count": len(valid_items),
        "failed_count": failed_count,
        "mean_pct": round(float(pct_series.mean()), 2),
        "median_pct": round(float(pct_series.median()), 2),
        "max_item": sorted_desc[0],
        "min_item": sorted_desc[-1],
        "distribution": dist,
        "top3": sorted_desc[:3],
    }


init_session_state()


# ==============================================================================
# Sidebar Navigasi & Status Baseline EXP_14
# ==============================================================================
def render_sidebar(cfg: PipelineConfig) -> None:
    """Render sidebar ringkas dengan identitas aplikasi dan parameter baseline EXP_14."""
    st.sidebar.markdown(
        """
        <div class="lab-sb-brand">
            <div class="lab-sb-title">Leaf Damage Detector</div>
            <div class="lab-sb-sub">Single-Page Research Workspace</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("**Baseline Terkunci: EXP_14**")
    st.sidebar.markdown(
        f"""
        <ul class="kv-list">
            <li class="kv-row"><span class="kv-k">Hue Cokelat</span><span class="kv-v">[{cfg.brown_h_min}, {cfg.brown_h_max}]</span></li>
            <li class="kv-row"><span class="kv-k">Saturation</span><span class="kv-v">[{cfg.brown_s_min}, {cfg.brown_s_max}]</span></li>
            <li class="kv-row"><span class="kv-k">Value</span><span class="kv-v">[{cfg.brown_v_min}, {cfg.brown_v_max}]</span></li>
            <li class="kv-row"><span class="kv-k">Yellow Spot</span><span class="kv-v">Nonaktif</span></li>
            <li class="kv-row"><span class="kv-k">Morfologi</span><span class="kv-v">{cfg.damage_kernel_shape.title()} {cfg.damage_kernel_size}x{cfg.damage_kernel_size}</span></li>
            <li class="kv-row"><span class="kv-k">Open / Close</span><span class="kv-v">{cfg.damage_open_iterations}x / {cfg.damage_close_iterations}x</span></li>
        </ul>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Ruang Lingkup:\n"
        "- Satu helai daun almond (*Prunus dulcis*)\n"
        "- Traditional CV (OpenCV + NumPy)\n"
        "- Mengukur luas visual bercak cokelat, bukan diagnosis patologis atau hama."
    )


# ==============================================================================
# HALAMAN A: ANALISIS DAUN (HALAMAN UTAMA)
# ==============================================================================
def render_analysis_page(cfg: PipelineConfig):
    """Halaman utama Analisis Daun (Single-Page Research Workspace) dengan 2 mode."""
    render_workspace_header(
        eyebrow="Leaf Damage Detector / Analisis Daun",
        title="Analisis Bercak Cokelat Daun Almond",
        description="Unggah citra daun almond (satu gambar atau batch) untuk mengukur luas daun, luas bercak cokelat, dan persentase kerusakan menggunakan pipeline EXP_14.",
        badges=[
            ("EXP_14 Terkunci", "badge-forest"),
            ("Traditional CV", "badge-neutral"),
        ],
    )

    analysis_mode = st.radio(
        "Mode Analisis",
        ["Satu Gambar", "Batch Analysis"],
        horizontal=True,
        key="analysis_mode",
    )

    if analysis_mode == "Batch Analysis":
        render_batch_mode_body(cfg)
        return

    # Desktop: 3-panel workspace (Input | Preview Utama | Hasil Pengukuran)
    # Mobile: Streamlit menumpuk kolom secara vertikal satu per satu sesuai urutan!
    col_input, col_preview, col_result = st.columns([1.05, 1.25, 1.15], gap="large")

    active_input: Optional[NormalizedImageInput] = None
    result_key = "upload_result"

    with col_input:
        st.markdown('<div class="ws-section" style="margin-top:0;">1. Sumber Input Citra</div>', unsafe_allow_html=True)
        src_mode = st.radio(
            "Metode Input:",
            ["Upload Gambar", "Kamera Live Preview", "Sampel Acuan Lokal"],
            key="input_source_mode",
        )

        if src_mode == "Upload Gambar":
            result_key = "upload_result"
            uploaded = st.file_uploader(
                "Unggah Foto Daun (JPG, JPEG, PNG — maks. 20 MB)",
                type=["jpg", "jpeg", "png"],
                key="leaf_file_uploader",
            )
            if uploaded is not None:
                norm_up = adapt_uploaded_file(uploaded.getvalue(), uploaded.name)
                if not norm_up.is_valid:
                    st.error(norm_up.error_message)
                else:
                    st.session_state["upload_input"] = norm_up
            active_input = st.session_state.get("upload_input")

        elif src_mode == "Kamera Live Preview":
            result_key = "camera_result"
            active_input = render_hybrid_camera_capture(on_fallback_upload=switch_to_upload_mode)

        else:
            result_key = "sample_result"
            samples = get_available_sample_images()
            if samples:
                chosen = st.selectbox("Pilih Sampel Terverifikasi:", list(samples.keys()), key="sample_select")
                norm_smp = adapt_sample_file(samples[chosen])
                if norm_smp.is_valid:
                    st.session_state["sample_input"] = norm_smp
                active_input = st.session_state.get("sample_input")
            else:
                st.warning("Direktori dataset lokal tidak ditemukan. Silakan gunakan Upload Gambar atau Kamera.")

    with col_preview:
        st.markdown('<div class="ws-section" style="margin-top:0;">2. Preview Citra & Eksekusi</div>', unsafe_allow_html=True)
        if active_input is not None and active_input.is_valid and active_input.image_bgr is not None:
            with st.container(border=True):
                render_responsive_image(
                    active_input.image_bgr,
                    caption=f"Sumber: {active_input.source_type.upper()} — {active_input.source_name}",
                    alt_text=f"Preview {active_input.source_name}",
                    color_format="BGR",
                )
                st.markdown(
                    f"""
                    <ul class="kv-list">
                        <li class="kv-row"><span class="kv-k">Nama Sumber</span><span class="kv-v">{active_input.source_name}</span></li>
                        <li class="kv-row"><span class="kv-k">Resolusi Asli</span><span class="kv-v">{active_input.width} x {active_input.height} px</span></li>
                        <li class="kv-row"><span class="kv-k">Jalur Input</span><span class="kv-v">{active_input.source_type}</span></li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )
            btn_analyze = st.button(
                "Proses Analisis (Pipeline EXP_14)",
                type="primary",
                use_container_width=True,
                key="btn_run_exp14_analysis",
            )
            if btn_analyze:
                with st.spinner("Menjalankan segmentasi HSV, morfologi 3x3, dan analisis kontur..."):
                    res_bundle = run_unified_pipeline(active_input, cfg, mode_id="EXP_14")
                    st.session_state[result_key] = res_bundle
                    st.session_state["active_standard_result"] = res_bundle
        else:
            st.markdown(
                """
                <div class="ws-empty">
                    <div class="ws-empty-title">Menunggu Citra Masukan</div>
                    <div class="ws-empty-desc">
                        Unggah foto daun, ambil satu frame melalui Kamera Live Preview, atau pilih Sampel Acuan Lokal pada bagian <b>1. Sumber Input Citra</b> untuk menampilkan preview di area ini.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    current_mode_res = st.session_state.get(result_key)

    with col_result:
        st.markdown('<div class="ws-section" style="margin-top:0;">3. Hasil Pengukuran (EXP_14)</div>', unsafe_allow_html=True)
        if current_mode_res is not None:
            meas = current_mode_res["measurement"]
            meta = current_mode_res["metadata"]
            num_cnt = current_mode_res["num_contours"]

            st.markdown(
                f"""
                <div class="damage-hero">
                    <div class="damage-hero-lbl">Persentase Bercak Cokelat</div>
                    <div class="damage-hero-val">{meas['damage_percentage']}%</div>
                    <div class="damage-hero-desc">
                        Rasio piksel bercak cokelat terhadap luas keseluruhan siluet daun
                        (<code>(A_cokelat / A_daun) x 100%</code>).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.container(border=True):
                status_text = "Berhasil (0 px bocor keluar daun)" if meas["is_valid"] else f"Gagal ({meas['error_message']})"
                st.markdown(
                    f"""
                    <ul class="kv-list">
                        <li class="kv-row"><span class="kv-k">Luas keseluruhan daun</span><span class="kv-v">{meas['leaf_pixels']:,} piksel</span></li>
                        <li class="kv-row"><span class="kv-k">Luas bercak cokelat</span><span class="kv-v" style="color:#B85335;">{meas['damage_pixels']:,} piksel</span></li>
                        <li class="kv-row"><span class="kv-k">Jumlah kontur terdeteksi</span><span class="kv-v">{num_cnt}</span></li>
                        <li class="kv-row"><span class="kv-k">Status pemrosesan</span><span class="kv-v">{status_text}</span></li>
                        <li class="kv-row"><span class="kv-k">Sumber / Mode</span><span class="kv-v">{meta['source_type']} / {meta['config_id']}</span></li>
                        <li class="kv-row"><span class="kv-k">Waktu analisis</span><span class="kv-v">{meta['timestamp']}</span></li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )

            if current_mode_res["warnings"]:
                for w in current_mode_res["warnings"]:
                    st.warning(w)

            raw_pct = (
                compute_raw_damage_percentage(
                    meas.get("leaf_pixels"),
                    meas.get("damage_pixels"),
                    meas.get("damage_percentage"),
                )
                if meas.get("is_valid")
                else None
            )
            single_insight = build_single_image_insight(
                leaf_pixels=meas.get("leaf_pixels"),
                damage_pixels=meas.get("damage_pixels"),
                raw_percentage=raw_pct,
                num_contours=num_cnt if meas.get("is_valid") else None,
                display_percentage=meas.get("damage_percentage"),
            )
            render_insight_panel(single_insight, show_disclaimer=True)

            # Ekspor CSV & ZIP
            base_name = Path(current_mode_res["file_name"]).stem
            meta_rec = {
                "file_name": current_mode_res["file_name"],
                "original_width": meta["original_width"],
                "original_height": meta["original_height"],
            }
            pipe_rec = {
                "processed_width": meta["processed_width"],
                "processed_height": meta["processed_height"],
                "bg_profile_name": "white",
                "kernel_shape": cfg.damage_kernel_shape,
                "kernel_size": cfg.damage_kernel_size,
            }
            csv_str = create_single_result_csv(meta_rec, meas, pipe_rec)
            zip_dat = create_pipeline_visualizations_zip(current_mode_res["visualizations"], csv_str, base_name)

            d1, d2 = st.columns(2)
            with d1:
                st.download_button("Unduh CSV", csv_str, f"exp14_{base_name}.csv", "text/csv", use_container_width=True)
            with d2:
                st.download_button("Unduh ZIP", zip_dat, f"exp14_{base_name}.zip", "application/zip", type="primary", use_container_width=True)
        else:
            st.markdown(
                """
                <div class="ws-empty">
                    <div class="ws-empty-title">Hasil Belum Tersedia</div>
                    <div class="ws-empty-desc">
                        Setelah citra dimuat atau diambil dari kamera, tekan <b>Proses Analisis (Pipeline EXP_14)</b> untuk menghitung luas daun, bercak cokelat, dan kontur terdeteksi.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- Bagian Bawah: Perbandingan Original vs Overlay + Inspector 7 Tahap ---
    display_res = current_mode_res or st.session_state.get("active_standard_result")
    if display_res is not None:
        st.markdown('<div class="ws-section">Perbandingan Citra Asli & Final Damage Overlay</div>', unsafe_allow_html=True)
        c_orig, c_ov = st.columns(2, gap="large")
        with c_orig:
            with st.container(border=True):
                st.markdown("**Original Image**")
                render_responsive_image(
                    display_res["visualizations"]["original"],
                    alt_text="Original Image",
                    color_format="RGB",
                )
        with c_ov:
            with st.container(border=True):
                st.markdown(f"**Final Damage Overlay ({display_res['measurement']['damage_percentage']}%)**")
                render_responsive_image(
                    display_res["visualizations"]["final_damage_overlay"],
                    alt_text="Final Damage Overlay",
                    color_format="RGB",
                )

        st.markdown('<div class="ws-section">Inspector 7 Tahap Pengolahan Citra</div>', unsafe_allow_html=True)
        render_inspector_workspace(display_res, cfg, key_prefix="main_inspector")


# ==============================================================================
# MODE B: BATCH ANALYSIS (DI DALAM HALAMAN UTAMA)
# ==============================================================================
def render_batch_mode_body(cfg: PipelineConfig):
    """Konten mode Batch Analysis di dalam halaman utama Analisis Daun."""
    with st.container(border=True):
        batch_src = st.radio(
            "Sumber Citra Batch:",
            [
                "Upload Beberapa Gambar (Batch Baru)",
                "Dataset Validasi Lokal (7 Sampel Acuan)",
                "Dataset Test Lokal (4 Sampel Acuan)",
            ],
            horizontal=True,
            key="batch_source_radio",
        )

        files_queue: List[Tuple[str, bytes]] = []
        valid_queue: List[Tuple[str, bytes]] = []
        invalid_names: List[str] = []
        source_tag = "Batch Upload Baru"

        if batch_src == "Upload Beberapa Gambar (Batch Baru)":
            uploaded_multi = st.file_uploader(
                "Pilih Banyak Gambar (JPG, JPEG, PNG):",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="batch_multi_uploader",
            )
            if uploaded_multi:
                for uf in uploaded_multi:
                    raw_b = uf.getvalue()
                    files_queue.append((uf.name, raw_b))
                    img_tmp = read_image_from_bytes(raw_b)
                    if img_tmp is not None and validate_image(img_tmp)[0]:
                        valid_queue.append((uf.name, raw_b))
                    else:
                        invalid_names.append(uf.name)
                st.caption(
                    f"Total berkas: {len(files_queue)} | Valid: {len(valid_queue)} | Tidak valid / rusak: {len(invalid_names)}"
                )
        elif batch_src == "Dataset Validasi Lokal (7 Sampel Acuan)":
            source_tag = "Benchmark Validasi Lama"
            folder = Path("Dataset/raw/Mites_Project.v9i.coco-segmentation/valid")
            names = [
                "Copy-of-leaf_82_jpg.rf.f7052640043b9966046b8d39f90e5ec6.jpg",
                "Copy-of-leaf_58_jpg.rf.5e31913c6253649c304ab603cc2e37ff.jpg",
                "Copy-of-leaf_24_jpg.rf.bfc1352f90449f53eac783488a7fdf93.jpg",
                "Copy-of-leaf_22_jpg.rf.a8d793443b923a12c5c344d314e74311.jpg",
                "Copy-of-leaf_116_jpg.rf.9291e331fe50473ecb55e067a1261264.jpg",
                "Copy-of-leaf_56_jpg.rf.635549f63f410a0946d1ce5b10be550c.jpg",
                "Copy-of-leaf_75_jpg.rf.c0acf028f7dd83b7742605026519141e.jpg",
            ]
            for fn in names:
                fp = folder / fn
                if fp.exists():
                    raw_b = fp.read_bytes()
                    files_queue.append((fn, raw_b))
                    valid_queue.append((fn, raw_b))
            st.caption(f"Data acuan validasi lama ({len(files_queue)} citra valid).")
        else:
            source_tag = "Benchmark Test Lama"
            folder = Path("Dataset/raw/Mites_Project.v9i.coco-segmentation/test")
            names = [
                "Copy-of-leaf_36_jpg.rf.7e642a5b484418737541e01447a59f7b.jpg",
                "Copy-of-leaf_74_jpg.rf.a4ff277579f15049b4be4899557fcff6.jpg",
                "Copy-of-leaf_106_jpg.rf.0e4a77df1f38fa4d9282563f684a0d9b.jpg",
                "Copy-of-leaf_108_jpg.rf.7c75bf744b76c8c4adfa8f5c351f3350.jpg",
            ]
            for fn in names:
                fp = folder / fn
                if fp.exists():
                    raw_b = fp.read_bytes()
                    files_queue.append((fn, raw_b))
                    valid_queue.append((fn, raw_b))
            st.caption(f"Data acuan test set lama ({len(files_queue)} citra valid).")

    if files_queue:
        if st.button("Proses Seluruh Batch (EXP_14)", type="primary", key="btn_run_batch"):
            prog = st.progress(0.0)
            status_el = st.empty()
            pipe_dict = {
                "bg_profile": cfg.get_bg_profile(),
                "damage_ranges": cfg.get_damage_ranges(),
                "morph_config": cfg.get_damage_morph_config(),
            }
            results = []
            batch_vis: Dict[int, Dict[str, Any]] = {}
            for idx, (fname, fbytes) in enumerate(files_queue):
                status_el.caption(f"Memproses {idx + 1}/{len(files_queue)}: {fname}")
                item = process_single_batch_item(
                    file_bytes=fbytes,
                    file_name=fname,
                    pipeline_params=pipe_dict,
                    max_dimension=cfg.max_dimension,
                    decimal_places=cfg.decimal_places,
                )
                # Hitung jumlah kontur & simpan visualisasi yang sudah dihasilkan tanpa proses ulang
                num_contours = 0
                if item.get("status") == "Berhasil":
                    norm_tmp = adapt_uploaded_file(fbytes, fname)
                    if norm_tmp.is_valid:
                        rb_tmp = run_unified_pipeline(norm_tmp, cfg, mode_id="EXP_14")
                        num_contours = rb_tmp["num_contours"]
                        vis_tmp = rb_tmp.get("visualizations") or {}
                        batch_vis[idx] = {
                            "original": vis_tmp.get("original"),
                            "final_damage_overlay": vis_tmp.get("final_damage_overlay"),
                        }
                item["num_contours"] = num_contours
                results.append(item)
                prog.progress((idx + 1) / len(files_queue))

            status_el.caption("Pemrosesan batch selesai.")
            st.session_state["batch_results"] = results
            st.session_state["batch_visualizations"] = batch_vis
            st.session_state["batch_source_label"] = source_tag

    saved = st.session_state.get("batch_results")
    if saved:
        df_b = pd.DataFrame(saved)
        lbl_src = st.session_state.get("batch_source_label") or "Batch"
        batch_ins = compute_batch_insight_summary(saved)
        st.markdown(f'<div class="ws-section">Ringkasan Batch Insight ({lbl_src})</div>', unsafe_allow_html=True)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Gambar", batch_ins["total_count"])
        s2.metric("Berhasil / Gagal", f"{batch_ins['valid_count']} / {batch_ins['failed_count']}")
        s3.metric("Rata-rata Kerusakan", f"{batch_ins['mean_pct']:.2f}%" if batch_ins["mean_pct"] is not None else "-")
        s4.metric("Median Kerusakan", f"{batch_ins['median_pct']:.2f}%" if batch_ins["median_pct"] is not None else "-")

        if batch_ins["valid_count"] > 0:
            hi = batch_ins["max_item"]
            lo = batch_ins["min_item"]
            dist_str = " | ".join(f"{k}: {v}" for k, v in batch_ins["distribution"].items())
            top3_li = "".join(
                f"<li><b>{it['file_name']}</b> — {it['disp_pct']:.2f}% ({it['category']})</li>"
                for it in batch_ins["top3"]
            )
            with st.container(border=True):
                st.markdown(
                    f"""
                    <ul class="kv-list" style="margin-bottom:0.5rem;">
                        <li class="kv-row"><span class="kv-k">Persentase tertinggi</span><span class="kv-v">{hi['disp_pct']:.2f}% ({hi['file_name']})</span></li>
                        <li class="kv-row"><span class="kv-k">Persentase terendah</span><span class="kv-v">{lo['disp_pct']:.2f}% ({lo['file_name']})</span></li>
                        <li class="kv-row"><span class="kv-k">Distribusi 5 kategori</span><span class="kv-v">{dist_str}</span></li>
                    </ul>
                    <div style="font-size:0.85rem; color:#16382B; line-height:1.45;">
                        <b>Prioritas Pemeriksaan (Top 3 Tertinggi):</b>
                        <ol style="margin:0.2rem 0 0 1.15rem; padding:0;">{top3_li}</ol>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.caption("Catatan: Rata-rata, median, nilai ekstrem, distribusi kategori, dan prioritas pemeriksaan hanya dihitung dari gambar yang berhasil diproses dan memiliki hasil pengukuran valid.")

        st.markdown('<div class="ws-section">Tabel Hasil per Gambar</div>', unsafe_allow_html=True)
        df_b["Kategori"] = df_b.apply(
            lambda r: classify_damage_insight(
                compute_raw_damage_percentage(
                    r.get("leaf_pixels"),
                    r.get("damage_pixels"),
                    r.get("damage_percentage"),
                )
            )["category"]
            if r.get("status") == "Berhasil"
            else "Tidak valid",
            axis=1,
        )
        display_df = df_b.rename(
            columns={
                "file_name": "Nama file",
                "leaf_pixels": "Luas daun (piksel)",
                "damage_pixels": "Luas bercak cokelat (piksel)",
                "damage_percentage": "Persentase kerusakan (%)",
                "num_contours": "Jumlah kontur terdeteksi",
                "status": "Status",
            }
        )
        cols = [
            c for c in [
                "Nama file",
                "Status",
                "Luas daun (piksel)",
                "Luas bercak cokelat (piksel)",
                "Persentase kerusakan (%)",
                "Kategori",
                "Jumlah kontur terdeteksi",
            ]
            if c in display_df.columns
        ]
        st.dataframe(display_df[cols], use_container_width=True, hide_index=True)
        st.caption(INSIGHT_DISCLAIMER)

        csv_str = generate_batch_summary_csv(saved)
        st.download_button(
            "Ekspor Tabel Batch (CSV)",
            csv_str,
            "batch_exp14_results.csv",
            "text/csv",
            type="primary",
        )

        st.markdown('<div class="ws-section">Detail & Pratinjau per Gambar</div>', unsafe_allow_html=True)
        batch_vis_map = st.session_state.get("batch_visualizations") or {}
        for idx, item in enumerate(saved):
            fname = item.get("file_name", f"Gambar {idx + 1}")
            if item.get("status") != "Berhasil":
                st.warning(f"**{fname}** — Gagal diproses ({item.get('error_message') or 'File tidak valid'}).")
                continue

            leaf_px = int(item.get("leaf_pixels") or 0)
            dmg_px = int(item.get("damage_pixels") or 0)
            pct_disp = item.get("damage_percentage")
            num_cnt_item = item.get("num_contours")
            raw_pct = compute_raw_damage_percentage(leaf_px, dmg_px, pct_disp)
            insight = build_single_image_insight(
                leaf_pixels=leaf_px,
                damage_pixels=dmg_px,
                raw_percentage=raw_pct,
                num_contours=num_cnt_item,
                display_percentage=pct_disp,
            )
            vis_item = batch_vis_map.get(idx) or {}
            orig_img = vis_item.get("original")
            overlay_img = vis_item.get("final_damage_overlay")

            with st.container(border=True):
                c_thumb, c_info = st.columns([0.9, 2.1], gap="medium")
                with c_thumb:
                    if orig_img is not None:
                        render_responsive_image(
                            orig_img,
                            caption="Thumbnail Citra Asli",
                            alt_text=f"Thumbnail {fname}",
                            color_format="RGB",
                            max_display_dim=320,
                        )
                    else:
                        st.caption("Thumbnail citra asli tidak tersedia.")
                with c_info:
                    st.markdown(
                        f"""
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:0.4rem;">
                            <span style="font-weight:700; color:#16382B; font-size:0.95rem; word-break:break-word;">{fname}</span>
                            <span class="badge {insight['badge_cls']}">{insight['category']}</span>
                        </div>
                        <ul class="kv-list">
                            <li class="kv-row"><span class="kv-k">Piksel daun</span><span class="kv-v">{leaf_px:,} px</span></li>
                            <li class="kv-row"><span class="kv-k">Piksel bercak</span><span class="kv-v" style="color:#B85335;">{dmg_px:,} px</span></li>
                            <li class="kv-row"><span class="kv-k">Persentase kerusakan</span><span class="kv-v">{pct_disp}%</span></li>
                        </ul>
                        """,
                        unsafe_allow_html=True,
                    )

                with st.expander(f"Lihat Detail Segmentasi & Insight — {fname}"):
                    d_orig, d_ov = st.columns(2, gap="medium")
                    with d_orig:
                        st.markdown("**Citra Asli**")
                        if orig_img is not None:
                            render_responsive_image(orig_img, alt_text=f"Citra Asli {fname}", color_format="RGB")
                        else:
                            st.caption("Citra asli tidak tersedia.")
                    with d_ov:
                        st.markdown("**Hasil Overlay Segmentasi**")
                        if overlay_img is not None:
                            render_responsive_image(overlay_img, alt_text=f"Overlay {fname}", color_format="RGB")
                        else:
                            st.caption("Visualisasi overlay belum tersedia.")

                    render_insight_panel(insight, show_disclaimer=True)


def render_batch_page(cfg: PipelineConfig):
    """Wrapper kompatibilitas untuk fungsi Batch Analysis."""
    render_workspace_header(
        eyebrow="Leaf Damage Detector / Batch Analysis",
        title="Batch Analysis",
        description="Unggah beberapa citra daun atau evaluasi ulang kumpulan dataset terverifikasi menggunakan pipeline EXP_14.",
        badges=[("EXP_14 Terkunci", "badge-forest"), ("Ekspor CSV", "badge-neutral")],
    )
    render_batch_mode_body(cfg)


# ==============================================================================
# HALAMAN C: KALIBRASI EKSPERIMENTAL (EXP_CUSTOM)
# ==============================================================================
def render_calibration_page(cfg: PipelineConfig):
    """Halaman Kalibrasi Eksperimental terisolasi (EXP_CUSTOM), tidak menimpa EXP_14."""
    render_workspace_header(
        eyebrow="Scientific Computer Vision Workspace / Mode Eksperimental",
        title="Kalibrasi Eksperimental (EXP_CUSTOM)",
        description="Uji parameter HSV dan morfologi alternatif secara terpisah tanpa mengubah atau menimpa hasil baseline EXP_14.",
        badges=[
            ("Mode: EXP_CUSTOM", "badge-amber"),
            ("Baseline EXP_14 Terlindungi", "badge-forest"),
        ],
    )

    st.warning(
        "Hasil pada halaman ini berstatus **EXP_CUSTOM (Eksperimental)** dan tidak menggantikan hasil standar **EXP_14**. "
        "Sistem tidak memberikan klasifikasi tingkat keparahan (Low/Moderate/Severe) maupun diagnosis biologis."
    )

    col_ctrl, col_out = st.columns([1, 1.3], gap="large")

    with col_ctrl:
        st.markdown('<div class="ws-section" style="margin-top:0;">Parameter EXP_CUSTOM</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.caption("Referensi Baseline EXP_14 (Read-Only): H[5,25], S[45,255], V[20,220], Yellow=Nonaktif, Ellipse 3x3 (Open 1x, Close 1x)")

            h_range = st.slider("Hue Cokelat (H)", 0, 179, (cfg.brown_h_min, cfg.brown_h_max), key="exp_h")
            s_range = st.slider("Saturation Cokelat (S)", 0, 255, (cfg.brown_s_min, cfg.brown_s_max), key="exp_s")
            v_range = st.slider("Value Cokelat (V)", 0, 255, (cfg.brown_v_min, cfg.brown_v_max), key="exp_v")
            enable_yellow = st.checkbox("Aktifkan Yellowish Spot (Eksperimental)", value=False, key="exp_yellow")
            k_size = st.selectbox("Ukuran Kernel Elips", [3, 5, 7], index=0, key="exp_ksize")
            open_it = st.number_input("Opening Iterasi", 0, 5, cfg.damage_open_iterations, key="exp_open")
            close_it = st.number_input("Closing Iterasi", 0, 5, cfg.damage_close_iterations, key="exp_close")

        # Pilih citra uji (pakai input aktif atau sampel)
        samples = get_available_sample_images()
        active_std = st.session_state.get("active_standard_result")
        chosen_input: Optional[NormalizedImageInput] = None

        if active_std is not None:
            st.caption(f"Menggunakan citra aktif dari Analisis Daun: `{active_std['file_name']}`")
            chosen_input = NormalizedImageInput(
                image_bgr=active_std["image_bgr"],
                source_type=active_std["source_type"],
                source_name=active_std["file_name"],
                width=active_std["metadata"]["original_width"],
                height=active_std["metadata"]["original_height"],
                is_valid=True,
            )
        elif samples:
            lbl = st.selectbox("Pilih Sampel Uji:", list(samples.keys()), key="exp_sample_sel")
            chosen_input = adapt_sample_file(samples[lbl])

        if chosen_input is not None and chosen_input.is_valid:
            if st.button("Jalankan Uji EXP_CUSTOM", type="primary", use_container_width=True, key="btn_run_exp_custom"):
                custom_cfg = copy.deepcopy(cfg)
                custom_cfg.brown_h_min, custom_cfg.brown_h_max = h_range
                custom_cfg.brown_s_min, custom_cfg.brown_s_max = s_range
                custom_cfg.brown_v_min, custom_cfg.brown_v_max = v_range
                custom_cfg.enable_yellow_detection = enable_yellow
                custom_cfg.damage_kernel_size = int(k_size)
                custom_cfg.damage_open_iterations = int(open_it)
                custom_cfg.damage_close_iterations = int(close_it)

                exp_res = run_unified_pipeline(chosen_input, custom_cfg, mode_id="EXP_CUSTOM")
                st.session_state["experimental_result"] = exp_res

    with col_out:
        st.markdown('<div class="ws-section" style="margin-top:0;">Hasil Eksperimen (EXP_CUSTOM)</div>', unsafe_allow_html=True)
        exp_res = st.session_state.get("experimental_result")
        if exp_res is not None:
            meas = exp_res["measurement"]
            st.markdown(
                f"""
                <div class="exp-hero">
                    <div class="damage-hero-lbl" style="color:#F5CE86;">EXP_CUSTOM — Persentase Area Terdeteksi</div>
                    <div class="exp-hero-val">{meas['damage_percentage']}%</div>
                    <div class="damage-hero-desc">
                        Luas daun: <b>{meas['leaf_pixels']:,} px</b> |
                        Luas bercak: <b>{meas['damage_pixels']:,} px</b> |
                        Jumlah kontur terdeteksi: <b>{exp_res['num_contours']}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            render_responsive_image(
                exp_res["visualizations"]["final_damage_overlay"],
                caption=f"Overlay EXP_CUSTOM ({exp_res['file_name']})",
                alt_text="Overlay EXP_CUSTOM",
                color_format="RGB",
            )

            # Ekspor CSV dengan identitas EXP_CUSTOM yang jelas
            meta_rec = {
                "file_name": f"EXP_CUSTOM_{exp_res['file_name']}",
                "original_width": exp_res["metadata"]["original_width"],
                "original_height": exp_res["metadata"]["original_height"],
            }
            pipe_rec = {
                "processed_width": exp_res["metadata"]["processed_width"],
                "processed_height": exp_res["metadata"]["processed_height"],
                "bg_profile_name": "white_EXP_CUSTOM",
                "kernel_shape": "ellipse",
                "kernel_size": exp_res["metadata"]["parameters"]["kernel"],
            }
            exp_csv = create_single_result_csv(meta_rec, meas, pipe_rec)
            st.download_button(
                "Ekspor Hasil EXP_CUSTOM (CSV)",
                exp_csv,
                f"EXP_CUSTOM_{Path(exp_res['file_name']).stem}.csv",
                "text/csv",
                use_container_width=True,
            )
        else:
            st.markdown(
                """
                <div class="ws-empty">
                    <div class="ws-empty-title">Belum Ada Hasil Uji EXP_CUSTOM</div>
                    <div class="ws-empty-desc">
                        Atur parameter pada panel kiri dan klik <b>Jalankan Uji EXP_CUSTOM</b> untuk melihat perbandingan tanpa memengaruhi hasil standar EXP_14.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==============================================================================
# HALAMAN D: METODOLOGI & VALIDASI
# ==============================================================================
def render_methodology_page(cfg: PipelineConfig):
    """Halaman Metodologi & Validasi berbasis data laporan pengujian aktual."""
    render_workspace_header(
        eyebrow="Scientific Computer Vision Workspace / Dokumentasi & Validasi",
        title="Metodologi & Validasi Penelitian",
        description="Sistem Pengukuran Persentase Luas Bercak Cokelat pada Daun Almond (Prunus dulcis) Menggunakan Segmentasi Warna HSV dan Analisis Kontur.",
        badges=[("EXP_14 Baseline", "badge-forest"), ("Traditional CV", "badge-neutral")],
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("#### Urutan Pipeline Pengolahan Citra (7 Tahap)")
            st.markdown(
                """
                1. **Original Image & Preprocessing:** Validasi 3 kanal BGR, koreksi orientasi EXIF, dan resize proporsional (maks. 1600 px, `INTER_AREA`).
                2. **Konversi Ruang Warna HSV:** Memisahkan informasi warna murni (*Hue*) dari kepekatan (*Saturation*) dan pencahayaan (*Value*).
                3. **Segmentasi Siluet Daun (Leaf Mask):** Deteksi latar belakang polos lalu inversi masker dan penutupan lubang internal (`fill_mask_holes`) agar bercak cokelat di dalam daun tetap masuk luas daun.
                4. **Segmentasi Bercak Cokelat (Brown Damage Mask):** Thresholding HSV `H[5,25], S[45,255], V[20,220]` disertai pembatasan spasial `Damage AND Leaf Mask`.
                5. **Operasi Morfologi (Morphological Result):** Kernel elips `3x3` (Opening `1x` untuk eliminasi noise, Closing `1x` untuk merapatkan celah bercak).
                6. **Contour Detection:** Ekstraksi kontur eksternal (`cv2.RETR_EXTERNAL`) untuk batas daun dan komponen bercak.
                7. **Pixel Counting & Overlay:** Penghitungan piksel biner deterministik dengan `cv2.countNonZero()`.
                """
            )
            st.latex(r"\text{Persentase kerusakan} = \left(\frac{\text{Jumlah piksel bercak cokelat}}{\text{Jumlah piksel keseluruhan daun}}\right) \times 100\%")

    with c2:
        with st.container(border=True):
            st.markdown("#### Dataset, Keterbatasan & Validasi Aktual")
            st.markdown(
                """
                - **Dataset Acuan:** Roboflow *Mites_Project* (anotasi `damage_brown_spot` untuk bercak visual; kelas `mite_damage_zone` dan `hole` dipisahkan/dikecualikan pada revalidasi ground truth).
                - **Batasan Ruang Lingkup:**
                  - Objek: Satu helai daun almond (*Prunus dulcis*) per citra di atas alas polos matte.
                  - Deteksi kekuningan (`yellowish_spot`) dinonaktifkan pada EXP_14 karena belum tersedia ground truth klorosis independen.
                  - Sistem hanya mengukur karakteristik visual dan **tidak** memberikan diagnosis patologis, jenis hama, atau penyebab biologis.
                """
            )

            st.markdown("**Hasil Evaluasi Terverifikasi (FINAL_CONFIGURATION_REVIEW.md):**")
            val_df = pd.DataFrame(
                [
                    {"Split": "Validation Set (7 citra orisinal)", "Pooled IoU": "53.71%", "Pooled Dice": "69.89%", "MAE (% poin)": "0.0760%"},
                    {"Split": "Test Set (4 citra evaluasi)", "Pooled IoU": "44.62%", "Pooled Dice": "61.70%", "MAE (% poin)": "0.1191%"},
                ]
            )
            st.dataframe(val_df, use_container_width=True, hide_index=True)


# ==============================================================================
# Main Router
# ==============================================================================
def main():
    cfg = get_baseline_config()
    render_sidebar(cfg)
    render_analysis_page(cfg)


if __name__ == "__main__":
    main()
