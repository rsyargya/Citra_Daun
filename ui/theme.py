"""
ui/theme.py — Design System: Single-Page Research Workspace (Final Presentation Edition).

Palet Warna:
- Background Terang & Netral: #F6F7F4 (canvas), #FFFFFF (surface), #EEF2ED (sidebar/subtle)
- Hijau Tua (Identitas): #1F4E3D, #16382B, #2A6B52
- Teks Kontras Tinggi (Desktop & Proyektor): #1B241F, #5A665E
- Aksen Bercak Cokelat: #B85335, #FDF6F3
"""

import streamlit as st
from typing import List, Tuple, Optional


SCIENTIFIC_CSS = """
<style>
    /* Base Typography & Responsive Layout */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #1B241F;
    }

    .stApp {
        background-color: #F6F7F4;
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.25rem;
        max-width: 1320px;
    }

    /* Sidebar Styling (Clean Light Neutral + Dark Green Accent) */
    [data-testid="stSidebar"] {
        background-color: #EEF2ED;
        border-right: 1px solid #D5DDD4;
    }

    /* Touch-friendly Buttons (Desktop & Mobile) */
    .stButton > button, .stDownloadButton > button {
        min-height: 44px;
        border-radius: 6px;
        font-weight: 600;
    }

    /* Brand Header in Sidebar */
    .lab-sb-brand {
        padding-bottom: 0.75rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid #CFD8CE;
    }
    .lab-sb-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #16382B;
        letter-spacing: -0.01em;
        margin: 0;
    }
    .lab-sb-sub {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #1F4E3D;
        margin-top: 2px;
    }

    /* Workspace Header */
    .ws-header {
        background-color: #FFFFFF;
        border: 1px solid #DCE2DC;
        border-left: 5px solid #1F4E3D;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .ws-header-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        margin-bottom: 0.25rem;
    }
    .ws-eyebrow {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #1F4E3D;
    }
    .ws-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #16382B;
        letter-spacing: -0.02em;
        line-height: 1.2;
        margin: 0 0 0.25rem 0;
    }
    .ws-desc {
        font-size: 0.92rem;
        color: #4D5951;
        line-height: 1.45;
        margin: 0;
    }

    /* Status Badges */
    .ws-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
    }
    .badge {
        display: inline-block;
        font-size: 0.73rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 4px;
        letter-spacing: 0.02em;
    }
    .badge-forest {
        background-color: #E4EFE9;
        color: #16382B;
        border: 1px solid #B6CFC2;
    }
    .badge-terracotta {
        background-color: #FDF2EE;
        color: #9E3F24;
        border: 1px solid #E5B4A4;
    }
    .badge-amber {
        background-color: #FEF8EB;
        color: #8A5A08;
        border: 1px solid #E8C984;
    }
    .badge-neutral {
        background-color: #EFF2EF;
        color: #3B473F;
        border: 1px solid #D3DBD4;
    }

    /* Section Headings */
    .ws-section {
        font-size: 0.98rem;
        font-weight: 700;
        color: #16382B;
        margin: 1rem 0 0.6rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid #DCE2DC;
    }

    /* Primary Damage Result Card */
    .damage-hero {
        background-color: #FDF6F3;
        border: 1px solid #E8C5B8;
        border-left: 5px solid #B85335;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .damage-hero-lbl {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #8F381E;
    }
    .damage-hero-val {
        font-family: 'JetBrains Mono', 'Consolas', monospace;
        font-size: 2.35rem;
        font-weight: 700;
        color: #B85335;
        line-height: 1.1;
        margin: 0.2rem 0 0.35rem 0;
    }
    .damage-hero-desc {
        font-size: 0.84rem;
        color: #4D5951;
        line-height: 1.45;
    }

    /* Experimental Hero Override */
    .exp-hero {
        background-color: #FEF9EE;
        border: 1px solid #E6D09B;
        border-left: 4px solid #C2821A;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .exp-hero-val {
        font-family: 'JetBrains Mono', 'Consolas', monospace;
        font-size: 2rem;
        font-weight: 700;
        color: #9B640E;
        line-height: 1.15;
        margin: 0.2rem 0 0.35rem 0;
    }

    /* Key-Value Metadata List */
    .kv-list {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    .kv-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 0.38rem 0;
        border-bottom: 1px solid #E6EBE6;
        font-size: 0.86rem;
        gap: 0.75rem;
    }
    .kv-row:last-child {
        border-bottom: none;
    }
    .kv-k {
        color: #5A665E;
    }
    .kv-v {
        font-family: 'JetBrains Mono', 'Consolas', monospace;
        color: #1B241F;
        font-weight: 600;
        text-align: right;
        word-break: break-word;
    }

    /* Empty / Info Surface */
    .ws-empty {
        background-color: #FFFFFF;
        border: 1px dashed #B8C7BC;
        border-radius: 8px;
        padding: 1.05rem;
        margin-bottom: 0.75rem;
    }
    .ws-empty-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #16382B;
        margin-bottom: 0.25rem;
    }
    .ws-empty-desc {
        font-size: 0.86rem;
        color: #4D5951;
        line-height: 1.5;
    }

    /* Compact & Light File Uploader */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF;
        border: 1px dashed #B8C7BC;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        color: #1B241F;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span {
        color: #4D5951;
    }

    /* Selectable Radio Rows for Input Source & Mode */
    .stMain [data-testid="stRadio"] > div[role="radiogroup"] {
        gap: 0.4rem;
    }
    .stMain [data-testid="stRadio"] label {
        background-color: #FFFFFF;
        border: 1px solid #D5DDD4;
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        color: #1B241F;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    .stMain [data-testid="stRadio"] label p {
        color: #1B241F !important;
        font-size: 0.9rem;
    }
    .stMain [data-testid="stRadio"] label:has(input:checked) {
        background-color: #E8F1EC;
        border-color: #1F4E3D;
        font-weight: 600;
    }

    /* Mobile Responsiveness (<= 768px) */
    @media (max-width: 768px) {
        .stApp, .main, .block-container {
            max-width: 100%;
            overflow-x: hidden;
        }
        .block-container {
            padding-left: 0.8rem;
            padding-right: 0.8rem;
            padding-top: 2.2rem;
            padding-bottom: 1.5rem;
        }
        .ws-header {
            padding: 0.8rem 0.95rem;
            margin-bottom: 0.75rem;
        }
        .ws-title {
            font-size: 1.25rem;
            line-height: 1.25;
            word-break: break-word;
        }
        .ws-desc {
            font-size: 0.84rem;
        }
        .ws-section {
            margin: 0.65rem 0 0.45rem 0;
            font-size: 0.94rem;
        }
        .stMain [data-testid="stHorizontalBlock"] {
            gap: 0.65rem !important;
        }
        .stMain [data-testid="stRadio"] > div[role="radiogroup"] {
            flex-direction: column;
            align-items: stretch;
        }
        .stMain [data-testid="stRadio"] label {
            width: 100%;
            min-height: 44px;
            display: flex;
            align-items: center;
        }
        [data-testid="stFileUploaderDropzone"] {
            padding: 0.65rem 0.75rem;
        }
        .damage-hero {
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.65rem;
        }
        .damage-hero-val, .exp-hero-val {
            font-size: 1.75rem;
        }
    }
</style>
"""


def inject_theme():
    """Terapkan CSS design system Botanical Research Lab."""
    st.markdown(SCIENTIFIC_CSS, unsafe_allow_html=True)


def render_workspace_header(
    eyebrow: str,
    title: str,
    description: str,
    badges: Optional[List[Tuple[str, str]]] = None,
):
    """Render header ilmiah konsisten dengan eyebrow, judul, deskripsi, dan status badge."""
    badges_html = ""
    if badges:
        pills = "".join(f'<span class="badge {cls}">{txt}</span>' for txt, cls in badges)
        badges_html = f'<div class="ws-badges">{pills}</div>'

    st.markdown(
        f"""
        <div class="ws-header">
            <div class="ws-header-top">
                <span class="ws-eyebrow">{eyebrow}</span>
                {badges_html}
            </div>
            <h1 class="ws-title">{title}</h1>
            <p class="ws-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
