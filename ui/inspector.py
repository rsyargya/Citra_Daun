"""
ui/inspector.py — Inspector 7 Tahap untuk Computer Vision Workspace.

Menampilkan 7 tahapan keluaran aktual dari hasil pipeline yang sudah dijalankan
(tanpa menjalankan ulang algoritma segmentasi secara terpisah):
1. Original Image
2. HSV Image
3. Leaf Mask
4. Brown Damage Mask
5. Morphological Result
6. Contour Detection
7. Final Damage Overlay

Mode tampilan:
- Large Image Viewer (tampilan utama satu tahap berukuran besar)
- Compare View (perbandingan dua tahap berdampingan)
- Grid 7 (tampilan ringkas 7 tahap untuk presentasi/dokumentasi)
"""

from typing import Dict, Any, List, Tuple
import cv2
import numpy as np
import streamlit as st

from src.pipeline import PipelineConfig
from ui.image_renderer import render_responsive_image


def extract_seven_stages(result_bundle: Dict[str, Any], cfg: PipelineConfig) -> List[Dict[str, Any]]:
    """Susun daftar 7 tahapan aktual dari result_bundle tanpa komputasi ulang segmentasi."""
    vis = result_bundle["visualizations"]
    meas = result_bundle["measurement"]
    hsv_display = cv2.cvtColor(result_bundle["hsv_image"], cv2.COLOR_HSV2RGB)
    num_contours = result_bundle.get("num_contours", len(result_bundle.get("damage_contours", [])))
    proc_w = result_bundle["resized_bgr"].shape[1]
    proc_h = result_bundle["resized_bgr"].shape[0]

    return [
        {
            "num": "01",
            "title": "Original Image",
            "image": vis["original"],
            "summary": "Citra masukan RGB setelah validasi dan resize proporsional.",
            "process": "Normalisasi dimensi maksimum 1600 px dengan interpolasi INTER_AREA tanpa mengubah rasio aspek daun.",
            "params": f"Resolusi diproses: {proc_w} x {proc_h} px",
        },
        {
            "num": "02",
            "title": "HSV Image",
            "image": hsv_display,
            "summary": "Representasi citra pada ruang warna Hue, Saturation, dan Value.",
            "process": "Konversi BGR ke HSV memisahkan informasi kromatik (Hue) dari intensitas pencahayaan (Value).",
            "params": "cv2.COLOR_BGR2HSV | Hue [0-179], Sat/Val [0-255]",
        },
        {
            "num": "03",
            "title": "Leaf Mask",
            "image": vis["leaf_mask"],
            "summary": "Siluet keseluruhan daun hasil inversi latar belakang dan hole filling.",
            "process": "Mendeteksi latar polos lalu menginversinya dan menutup lubang internal agar area bercak cokelat tetap masuk luas daun.",
            "params": f"Luas daun: {meas['leaf_pixels']:,} px | Kernel daun: {cfg.leaf_kernel_shape} {cfg.leaf_kernel_size}x{cfg.leaf_kernel_size}",
        },
        {
            "num": "04",
            "title": "Brown Damage Mask",
            "image": vis["damage_mask"],
            "summary": "Kandidat piksel bercak cokelat di dalam batas siluet daun.",
            "process": "Thresholding HSV bercak cokelat dan pembatasan spasial bitwise AND dengan Leaf Mask (0 piksel bocor keluar).",
            "params": f"H[{cfg.brown_h_min},{cfg.brown_h_max}] S[{cfg.brown_s_min},{cfg.brown_s_max}] V[{cfg.brown_v_min},{cfg.brown_v_max}] | Yellow: Nonaktif",
        },
        {
            "num": "05",
            "title": "Morphological Result",
            "image": vis["morphological_result"],
            "summary": "Masker bercak cokelat final setelah pembersihan noise morfologi.",
            "process": "Opening menghilangkan bintik noise terisolasi, sedangkan Closing merapatkan celah mikro di dalam area bercak.",
            "params": f"Kernel {cfg.damage_kernel_shape} {cfg.damage_kernel_size}x{cfg.damage_kernel_size} (Open {cfg.damage_open_iterations}x, Close {cfg.damage_close_iterations}x) | Luas: {meas['damage_pixels']:,} px",
        },
        {
            "num": "06",
            "title": "Contour Detection",
            "image": vis["contour_detection"],
            "summary": "Visualisasi batas eksternal siluet daun dan komponen bercak.",
            "process": "Ekstraksi kontur eksternal untuk batas luar daun (hijau) dan tiap komponen area bercak cokelat (merah).",
            "params": f"cv2.RETR_EXTERNAL | Jumlah kontur terdeteksi: {num_contours}",
        },
        {
            "num": "07",
            "title": "Final Damage Overlay",
            "image": vis["final_damage_overlay"],
            "summary": "Visualisasi akhir area bercak cokelat di atas citra asli daun.",
            "process": "Komposit overlay semi-transparan dan garis kontur disertai perhitungan rasio piksel cv2.countNonZero.",
            "params": f"Persentase bercak cokelat: {meas['damage_percentage']}% ({meas['damage_pixels']:,} / {meas['leaf_pixels']:,} px)",
        },
    ]


def render_inspector_workspace(
    result_bundle: Dict[str, Any],
    cfg: PipelineConfig,
    key_prefix: str = "std",
):
    """Render Inspector 7 Tahap dengan Large Image Viewer, Compare View, dan Grid 7."""
    stages = extract_seven_stages(result_bundle, cfg)
    stage_labels = [f"{s['num']} — {s['title']}" for s in stages]

    mode = st.radio(
        "Mode Tampilan Inspector",
        ["Large Image Viewer", "Compare View", "Grid 7"],
        horizontal=True,
        key=f"{key_prefix}_inspector_mode",
    )

    if mode == "Large Image Viewer":
        chosen_label = st.selectbox(
            "Pilih Tahap Pengolahan Citra:",
            stage_labels,
            key=f"{key_prefix}_inspector_stage_sel",
        )
        idx = stage_labels.index(chosen_label)
        stg = stages[idx]

        col_img, col_info = st.columns([1.65, 1], gap="large")
        with col_img:
            render_responsive_image(
                stg["image"],
                alt_text=f"{stg['num']} {stg['title']}",
                color_format="RGB",
            )
        with col_info:
            with st.container(border=True):
                st.markdown(
                    f'<span class="badge badge-forest">Tahap {stg["num"]} dari 07</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"### {stg['title']}")
                st.markdown(f"**Ringkasan:** {stg['summary']}")
                st.markdown(f"**Proses:** {stg['process']}")
                st.markdown("**Parameter Terkait:**")
                st.code(stg["params"], language=None)

    elif mode == "Compare View":
        c_sel1, c_sel2 = st.columns(2)
        with c_sel1:
            lbl_a = st.selectbox("Tahap Kiri (A):", stage_labels, index=0, key=f"{key_prefix}_cmp_a")
        with c_sel2:
            lbl_b = st.selectbox("Tahap Kanan (B):", stage_labels, index=6, key=f"{key_prefix}_cmp_b")

        stg_a = stages[stage_labels.index(lbl_a)]
        stg_b = stages[stage_labels.index(lbl_b)]

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            with st.container(border=True):
                st.markdown(f"**{stg_a['num']} — {stg_a['title']}**")
                render_responsive_image(
                    stg_a["image"],
                    alt_text=f"{stg_a['num']} {stg_a['title']}",
                    color_format="RGB",
                )
                st.caption(stg_a["summary"])
                st.caption(f"Parameter: `{stg_a['params']}`")
        with col_b:
            with st.container(border=True):
                st.markdown(f"**{stg_b['num']} — {stg_b['title']}**")
                render_responsive_image(
                    stg_b["image"],
                    alt_text=f"{stg_b['num']} {stg_b['title']}",
                    color_format="RGB",
                )
                st.caption(stg_b["summary"])
                st.caption(f"Parameter: `{stg_b['params']}`")

    else:  # Grid 7 (2 kolom proporsional agar nyaman pada desktop & rapi pada mobile)
        st.caption("Tampilan dokumentasi 7 tahap keluaran aktual pipeline. Pada layar smartphone, tiap kartu tersusun satu kolom vertikal.")
        for row_start in range(0, len(stages), 2):
            cols = st.columns(2, gap="medium")
            for offset in range(2):
                idx = row_start + offset
                if idx < len(stages):
                    stg = stages[idx]
                    with cols[offset]:
                        with st.container(border=True):
                            st.markdown(f"**{stg['num']} — {stg['title']}**")
                            render_responsive_image(
                                stg["image"],
                                alt_text=f"{stg['num']} {stg['title']}",
                                color_format="RGB",
                            )
                            st.caption(stg["summary"])
