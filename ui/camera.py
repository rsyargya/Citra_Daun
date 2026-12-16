"""
ui/camera.py — Modul Kamera Hybrid (Live Preview + Freeze Frame) berbasis streamlit-webrtc.

Prinsip Desain & Thread Safety:
- Kamera HANYA berfungsi sebagai live preview; pipeline EXP_14 TIDAK dijalankan per frame.
- Callback WebRTC hanya menyalin frame terbaru ke CameraFrameBuffer yang dilindungi threading.Lock().
- Tidak ada pemanggilan st.* di dalam video_frame_callback.
- Pengukuran final hanya berjalan setelah pengguna menekan 'Ambil Gambar' untuk membekukan satu frame,
  lalu menekan 'Proses Analisis'.
"""

import threading
from typing import Optional, Callable
import numpy as np
import streamlit as st

from ui.input_adapter import NormalizedImageInput, adapt_camera_frame

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
    HAS_WEBRTC = True
except Exception:
    HAS_WEBRTC = False


class CameraFrameBuffer:
    """Buffer thread-safe untuk menyimpan frame video terbaru dari thread WebRTC."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._frame_count: int = 0

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._latest_bgr = frame_bgr.copy()
            self._frame_count += 1

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._latest_bgr is None:
                return None
            return self._latest_bgr.copy()

    def get_frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    def clear(self) -> None:
        with self._lock:
            self._latest_bgr = None
            self._frame_count = 0


def get_camera_buffer() -> CameraFrameBuffer:
    """Ambil atau inisialisasi CameraFrameBuffer pada session state."""
    if "camera_frame_buffer" not in st.session_state:
        st.session_state["camera_frame_buffer"] = CameraFrameBuffer()
    return st.session_state["camera_frame_buffer"]


def make_video_frame_callback(frame_buffer: CameraFrameBuffer):
    """Buat callback ringan untuk menerima frame WebRTC tanpa operasi berat atau st.*."""
    def _video_frame_callback(frame):
        img_bgr = frame.to_ndarray(format="bgr24")
        frame_buffer.set_frame(img_bgr)
        return frame

    return _video_frame_callback


def render_camera_error_guidance(on_fallback_upload: Optional[Callable[[], None]] = None):
    """Tampilkan panduan pemecahan masalah kamera dan opsi kembali ke Upload Gambar."""
    with st.expander("Panduan Kendala Kamera & Persyaratan Akses", expanded=False):
        st.markdown(
            """
            Jika live preview kamera tidak muncul atau frame gagal diambil, periksa kondisi berikut:
            - **Izin Browser:** Pastikan Anda telah menekan *Allow / Izinkan* saat browser meminta akses kamera.
            - **Secure Context (HTTPS):** Pada akses melalui jaringan/ponsel, browser modern mewajibkan alamat **HTTPS** (atau `localhost` pada perangkat lokal).
            - **Kamera Tidak Ditemukan / Dipakai Aplikasi Lain:** Pastikan perangkat memiliki kamera aktif dan tidak sedang dipakai oleh aplikasi konferensi video lain.
            - **Koneksi Tidak Stabil / Stream Terputus:** Muat ulang halaman atau klik tombol **START** ulang pada pemutar kamera.
            - **Browser Tidak Mendukung WebRTC:** Gunakan Chrome, Edge, atau Safari versi terbaru (iOS/Android).
            """
        )
        if on_fallback_upload is not None:
            st.button(
                "Kembali ke Mode Upload Gambar",
                key="btn_camera_fallback_upload",
                on_click=on_fallback_upload,
                use_container_width=True,
            )


def render_hybrid_camera_capture(
    on_fallback_upload: Optional[Callable[[], None]] = None,
) -> Optional[NormalizedImageInput]:
    """
    Render antarmuka Kamera Live Preview, tombol Ambil Gambar (freeze frame),
    dan kembalikan NormalizedImageInput apabila frame sudah dibekukan.
    """
    if not HAS_WEBRTC:
        st.error(
            "Komponen `streamlit-webrtc` tidak tersedia pada lingkungan ini. "
            "Silakan gunakan mode **Upload Gambar** untuk menganalisis citra daun."
        )
        render_camera_error_guidance(on_fallback_upload)
        return None

    st.info(
        "Arahkan kamera ke **satu helai daun almond** di atas alas polos matte (biru/putih) dengan pencahayaan merata, "
        "lalu tekan **Ambil Gambar** untuk membekukan satu frame."
    )

    frame_buffer = get_camera_buffer()
    rtc_config = RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )

    try:
        ctx = webrtc_streamer(
            key="leaf-camera-live",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_config,
            media_stream_constraints={
                "video": {"facingMode": "environment"},
                "audio": False,
            },
            video_frame_callback=make_video_frame_callback(frame_buffer),
            async_processing=True,
        )
    except Exception as exc:
        st.error(f"Gagal menginisialisasi streaming kamera WebRTC: {exc}")
        render_camera_error_guidance(on_fallback_upload)
        return st.session_state.get("camera_frozen_input")

    # Indikator status streaming
    is_playing = bool(getattr(ctx, "state", None) and ctx.state.playing)
    if is_playing:
        st.caption("Status Kamera: Streaming aktif — siap mengambil frame.")
    else:
        st.caption("Status Kamera: Menunggu izin akses atau tombol START ditekan.")

    col_cap, col_clr = st.columns([2, 1])
    with col_cap:
        capture_clicked = st.button(
            "Ambil Gambar (Bekukan Frame)",
            type="primary",
            use_container_width=True,
            key="btn_capture_camera_frame",
        )
    with col_clr:
        clear_clicked = st.button(
            "Hapus Frame",
            use_container_width=True,
            key="btn_clear_camera_frame",
        )

    if clear_clicked:
        st.session_state["camera_frozen_input"] = None
        frame_buffer.clear()

    if capture_clicked:
        latest_bgr = frame_buffer.get_frame()
        if latest_bgr is None:
            st.error(
                "Frame gagal diambil karena stream kamera belum aktif atau tidak mengirimkan gambar. "
                "Pastikan izin kamera sudah diberikan dan tombol START sudah ditekan, atau gunakan Upload Gambar."
            )
        else:
            norm_cam = adapt_camera_frame(latest_bgr)
            if not norm_cam.is_valid:
                st.error(norm_cam.error_message)
            else:
                st.session_state["camera_frozen_input"] = norm_cam

    render_camera_error_guidance(on_fallback_upload)

    return st.session_state.get("camera_frozen_input")
