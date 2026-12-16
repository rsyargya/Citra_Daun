"""
ui/image_renderer.py — Renderer Citra Responsif Berbasis Data URI Base64.

Menggantikan ketergantungan pada endpoint /media/ Streamlit (MemoryMediaFileStorage)
yang rentan menghasilkan broken image (alt="0") ketika diakses melalui IP LAN
(misal http://192.168.1.48:8501) pada browser mobile akibat siklus WebSocket atau
eviksi sesi media.

Fitur:
- Validasi ketat array NumPy (None, empty, ndim, dtype -> uint8, contiguous).
- Konversi aman BGR/Grayscale/RGBA -> RGB.
- Downscale proporsional khusus tampilan web (tanpa menyentuh input pipeline EXP_14).
- Encoding PNG -> Base64 Data URI valid yang tahan rerun, tanpa file temporer,
  dan responsif di desktop maupun smartphone.
"""

import base64
import html
import io
from typing import Optional

import cv2
import numpy as np
from PIL import Image
import streamlit as st


def prepare_display_rgb(
    image_array: Optional[np.ndarray],
    color_format: str = "RGB",
    max_display_dim: int = 1280,
) -> Optional[np.ndarray]:
    """Validasi dan konversi array citra menjadi RGB uint8 siap tampil."""
    if image_array is None or not isinstance(image_array, np.ndarray) or image_array.size == 0:
        return None

    arr = np.ascontiguousarray(image_array)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3:
        channels = arr.shape[2]
        fmt = color_format.upper()
        if channels == 3:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if fmt == "BGR" else arr
        elif channels == 4:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB if fmt == "BGR" else cv2.COLOR_RGBA2RGB)
        else:
            return None
    else:
        return None

    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return None

    if max_display_dim > 0 and max(h, w) > max_display_dim:
        scale = max_display_dim / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return np.ascontiguousarray(rgb)


def encode_rgb_to_base64_uri(rgb_image: Optional[np.ndarray], use_jpeg: bool = True) -> Optional[str]:
    """Encode array RGB uint8 menjadi Data URI Base64 (JPEG ringan atau PNG) yang valid."""
    if rgb_image is None or rgb_image.size == 0:
        return None

    pil_img = Image.fromarray(rgb_image, mode="RGB")
    buf = io.BytesIO()
    if use_jpeg:
        pil_img.save(buf, format="JPEG", quality=88, optimize=True)
        mime = "image/jpeg"
    else:
        pil_img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64_str}"


def build_image_data_uri(
    image_array: Optional[np.ndarray],
    color_format: str = "RGB",
    max_display_dim: int = 1280,
) -> Optional[str]:
    """Helper terpadu: validasi + konversi RGB + encode Base64 Data URI."""
    rgb = prepare_display_rgb(image_array, color_format=color_format, max_display_dim=max_display_dim)
    if rgb is None:
        return None
    return encode_rgb_to_base64_uri(rgb, use_jpeg=True)


def render_responsive_image(
    image_array: Optional[np.ndarray],
    caption: str = "",
    alt_text: str = "Citra Daun",
    color_format: str = "RGB",
    max_display_dim: int = 1280,
) -> bool:
    """
    Render citra secara responsif menggunakan Data URI Base64 flush-left
    agar tahan akses IP LAN (http://192.168.1.48:8501) tanpa bergantung pada /media/.
    """
    data_uri = build_image_data_uri(
        image_array=image_array,
        color_format=color_format,
        max_display_dim=max_display_dim,
    )
    if not data_uri:
        st.warning(f"Citra '{alt_text}' tidak valid atau gagal disiapkan untuk tampilan.")
        return False

    safe_alt = html.escape(alt_text or "Citra Daun", quote=True)
    caption_html = ""
    if caption:
        safe_cap = html.escape(caption)
        caption_html = (
            f'<figcaption style="font-size:0.8rem; color:#B8B5AA; '
            f'margin-top:0.45rem; line-height:1.4;">{safe_cap}</figcaption>'
        )

    html_block = (
        f'<figure style="margin:0; width:100%;">'
        f'<img src="{data_uri}" alt="{safe_alt}" '
        f'style="width:100%; height:auto; max-width:100%; display:block; border-radius:6px; object-fit:contain;" />'
        f'{caption_html}'
        f'</figure>'
    )
    st.markdown(html_block, unsafe_allow_html=True)
    return True
