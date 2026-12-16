"""
test_frontend_smoke.py — Smoke test untuk antarmuka Single-Page Research Workspace (app.py).

Menguji:
1. Halaman utama default adalah 'Analisis Daun' dengan mode default 'Satu Gambar'.
2. Pergantian ke mode 'Batch Analysis' dan kembali ke 'Satu Gambar' berjalan tanpa exception.
3. Tidak ada navigasi sidebar multi-halaman (Kalibrasi Eksperimental & Metodologi & Validasi disembunyikan).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamlit.testing.v1 import AppTest


class TestStreamlitFrontendSmoke:
    """Smoke test untuk memverifikasi antarmuka Single-Page 2-Mode."""

    def test_app_initial_render_analisis_daun(self):
        """Halaman utama default (Satu Gambar) harus berhasil di-render tanpa exception."""
        at = AppTest.from_file("app.py")
        at.run(timeout=20)
        assert len(at.exception) == 0, f"Exception on initial render: {at.exception}"
        assert at.radio(key="analysis_mode").value == "Satu Gambar"
        assert len([r for r in at.sidebar.radio if r.key == "nav_page"]) == 0

    def test_switch_to_batch_analysis_mode(self):
        """Pergantian ke mode Batch Analysis dan kembali ke Satu Gambar harus berjalan lancar."""
        at = AppTest.from_file("app.py")
        at.run(timeout=20)
        at.radio(key="analysis_mode").set_value("Batch Analysis").run(timeout=20)
        assert len(at.exception) == 0, f"Exception on Batch Analysis mode: {at.exception}"
        assert at.radio(key="analysis_mode").value == "Batch Analysis"

        at.radio(key="analysis_mode").set_value("Satu Gambar").run(timeout=20)
        assert len(at.exception) == 0, f"Exception returning to Satu Gambar mode: {at.exception}"
        assert at.radio(key="analysis_mode").value == "Satu Gambar"
