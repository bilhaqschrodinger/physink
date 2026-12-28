from __future__ import annotations

import html
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import joblib
import pandas as pd
import streamlit as st
import tldextract
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from src.features import (
        FEATURE_ORDER as DEFAULT_FEATURE_ORDER,
        extract_features,
        is_shortener,
        normalize_url,
    )
    from src.brand_guard import BrandCheckResult, check_brand_impersonation
except ModuleNotFoundError:
    st.error(
        "Modul `src.features` atau `src.brand_guard` tidak ditemukan. Pastikan folder `src/` lengkap."
    )
    st.stop()

MAX_URL_LENGTH = 2048
MAX_BATCH_URLS = 100
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_NGRAM_FEATURE_NAME = "skor_char_ngram_x1000"

DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/phishing-detector/models")
LOCAL_MODELS_DIR = BASE_DIR / "models"
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=None)

FEATURE_LABELS_ID: Dict[str, str] = {
    "panjang_url": "Panjang URL (karakter)",
    "jumlah_titik": "Jumlah titik (.)",
    "jumlah_tanda_hubung": "Jumlah tanda hubung (-)",
    "jumlah_garis_miring": "Jumlah garis miring (/)",
    "alamat_ip": "Alamat IPv4 literal (0/1)",
    "panjang_domain": "Panjang domain registrable",
    "jumlah_subdomain": "Jumlah subdomain (tldextract)",
    "panjang_path": "Panjang path",
    "jumlah_tanda_tanya": "Jumlah tanda tanya (?)",
    "kata_kunci_sensitif": "Kecocokan kata kunci sensitif",
    "panjang_host": "Panjang hostname",
    "panjang_tld": "Panjang TLD/suffix",
    "tld_berisiko": "TLD berisiko tinggi (0/1)",
    "tld_tepercaya": "TLD institusi/resmi (0/1)",
    "jumlah_angka_url": "Jumlah digit angka pada URL",
    "jumlah_angka_host": "Jumlah digit angka pada host",
    "rasio_angka_url_x100": "Rasio angka URL (%)",
    "jumlah_karakter_khusus": "Jumlah karakter khusus (@ _ = & % ; ~ + $)",
    "ada_simbol_at": "Mengandung simbol @ (0/1)",
    "panjang_query": "Panjang query string",
    "jumlah_parameter_query": "Jumlah parameter query",
    "jumlah_segmen_path": "Jumlah segmen path",
    "entropi_url_x100": "Entropi Shannon URL (x100)",
    "entropi_host_x100": "Entropi Shannon host (x100)",
    "panjang_token_maks": "Panjang token alfanumerik terpanjang",
    "ada_ekstensi_berisiko": "Ekstensi file berisiko (.php/.apk/.exe/dll) (0/1)",
    "jumlah_strip_host": "Jumlah tanda hubung (-) pada host",
    "rasio_vokal_host_x100": "Rasio huruf vokal pada domain (%)",
    "skor_char_ngram_x1000": "Skor pola teks URL AI (Char N-Gram, 0–1000)",
}

FEATURE_CATEGORIES: Dict[str, str] = {
    "panjang_url": "Struktur URL",
    "jumlah_titik": "Struktur URL",
    "jumlah_tanda_hubung": "Struktur URL",
    "jumlah_garis_miring": "Struktur URL",
    "panjang_path": "Struktur URL",
    "jumlah_tanda_tanya": "Struktur URL",
    "panjang_query": "Struktur URL",
    "jumlah_parameter_query": "Struktur URL",
    "jumlah_segmen_path": "Struktur URL",
    "ada_ekstensi_berisiko": "Struktur URL",
    "alamat_ip": "Host & Domain",
    "panjang_domain": "Host & Domain",
    "jumlah_subdomain": "Host & Domain",
    "panjang_host": "Host & Domain",
    "panjang_tld": "Host & Domain",
    "tld_berisiko": "Host & Domain",
    "tld_tepercaya": "Host & Domain",
    "jumlah_angka_host": "Host & Domain",
    "jumlah_strip_host": "Host & Domain",
    "rasio_vokal_host_x100": "Host & Domain",
    "jumlah_angka_url": "Karakter & Entropi",
    "rasio_angka_url_x100": "Karakter & Entropi",
    "jumlah_karakter_khusus": "Karakter & Entropi",
    "ada_simbol_at": "Karakter & Entropi",
    "entropi_url_x100": "Karakter & Entropi",
    "entropi_host_x100": "Karakter & Entropi",
    "panjang_token_maks": "Karakter & Entropi",
    "kata_kunci_sensitif": "Kata Kunci",
    "skor_char_ngram_x1000": "Pola Teks AI",
}

BATCH_SAMPLE_TEXT = "\n".join(
    [
        "https://www.bca.co.id/id/personal",
        "http://login.verify.bca-secure.co.id/update",
        "https://www.tokopedla.com/promo",
        "https://bit.ly/3xYzAbC",
        "https://www.pajak.go.id/id/layanan",
    ]
)


def _sanitize_url_input(raw_url: str) -> Tuple[str, Optional[str]]:
    """Strip control characters and enforce MAX_URL_LENGTH to prevent DoS/ReDoS."""
    if not isinstance(raw_url, str):
        return "", "Input tautan tidak valid."
    cleaned = _CTRL_CHARS_RE.sub("", raw_url).strip()
    if not cleaned:
        return "", "Tempel URL terlebih dahulu sebelum memulai pemeriksaan."
    if len(cleaned) > MAX_URL_LENGTH:
        return "", f"URL terlalu panjang (maksimal {MAX_URL_LENGTH} karakter)."
    return cleaned, None


def _sanitize_csv_cell(val: Any) -> Any:
    """Neutralize Excel/Sheets CSV formula injection (=, +, -, @, tab, CR)."""
    if isinstance(val, str) and val.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + val
    return val


def _safe_csv_bytes(df: pd.DataFrame) -> bytes:
    safe_df = df.copy()
    for col in safe_df.columns:
        if pd.api.types.is_string_dtype(safe_df[col]) or safe_df[col].dtype == object:
            safe_df[col] = safe_df[col].map(_sanitize_csv_cell)
    return safe_df.to_csv(index=False).encode("utf-8")


def _url_to_scheme_invariant_text(normalized_url: str) -> str:
    """Ekstrak host + path + query tanpa skema http/https agar bebas bias skema."""
    if not normalized_url:
        return ""
    parsed = urlparse(normalized_url)
    host = (parsed.hostname or "").strip(".")
    path = parsed.path or ""
    query = parsed.query or ""
    return f"{host}{path}?{query}" if query else f"{host}{path}"


def _physink_logo_svg(is_night: bool, size: int = 44) -> str:
    bg1 = "#0B1324" if is_night else "#0F172A"
    bg2 = "#102A4C" if is_night else "#1E3A8A"
    ring = "#38BDF8" if is_night else "#60A5FA"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 64 64" fill="none">'
        "<defs>"
        '<linearGradient id="psBg" x1="6" y1="4" x2="58" y2="60" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{bg1}"/><stop offset="100%" stop-color="{bg2}"/>'
        "</linearGradient>"
        '<linearGradient id="psLink" x1="18" y1="12" x2="46" y2="44" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#38BDF8"/><stop offset="100%" stop-color="#3B82F6"/>'
        "</linearGradient>"
        '<linearGradient id="psWave" x1="10" y1="42" x2="54" y2="54" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#22D3EE"/><stop offset="100%" stop-color="#60A5FA"/>'
        "</linearGradient>"
        "</defs>"
        f'<rect x="3" y="3" width="58" height="58" rx="15" fill="url(#psBg)" stroke="{ring}" stroke-opacity="0.45" stroke-width="1.6"/>'
        '<path d="M26 24.5L31.5 19C34.5 16 39.5 16 42.5 19C45.5 22 45.5 27 42.5 30L37 35.5" stroke="url(#psLink)" stroke-width="4.2" stroke-linecap="round"/>'
        '<path d="M35 28L27 36C24.5 38.5 24.5 42.5 27 45" stroke="#BAE6FD" stroke-width="4.2" stroke-linecap="round" opacity="0.92"/>'
        '<path d="M32 32V47M32 47L27.5 42.5M32 47L36.5 42.5" stroke="#38BDF8" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M11 43C15.5 39.5 20 39.5 24.5 43C29 46.5 35 46.5 39.5 43C44 39.5 48.5 39.5 53 43" stroke="url(#psWave)" stroke-width="3" stroke-linecap="round"/>'
        '<path d="M15 50.5C19 48 23 48 27 50.5C31 53 33 53 37 50.5C41 48 45 48 49 50.5" stroke="#38BDF8" stroke-opacity="0.55" stroke-width="2.2" stroke-linecap="round"/>'
        "</svg>"
    )


def _theme_css(mode: str) -> str:
    is_night = mode == "night"
    if is_night:
        t = {
            "app_bg": "#060B14",
            "spotlight": "radial-gradient(ellipse 75% 45% at 50% -8%, rgba(56, 189, 248, 0.16), transparent 72%)",
            "sidebar_bg": "#0A1120",
            "surface": "rgba(15, 23, 42, 0.86)",
            "surface_solid": "#0F172A",
            "surface_elev": "#131F36",
            "border": "rgba(148, 163, 184, 0.22)",
            "border_strong": "rgba(56, 189, 248, 0.35)",
            "text": "#F1F5F9",
            "text_muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_btn": "#0284C7",
            "accent_btn_hover": "#0369A1",
            "input_bg": "#0B1324",
            "pill_bg": "rgba(15, 23, 42, 0.9)",
            "pill_strong": "#38BDF8",
            "phish_bg": "rgba(127, 29, 29, 0.28)",
            "phish_border": "rgba(248, 113, 113, 0.6)",
            "phish_text": "#FCA5A5",
            "legit_bg": "rgba(6, 78, 59, 0.28)",
            "legit_border": "rgba(52, 211, 153, 0.55)",
            "legit_text": "#6EE7B7",
            "amber_bg": "rgba(120, 53, 15, 0.32)",
            "amber_border": "rgba(251, 191, 36, 0.55)",
            "amber_text": "#FDE68A",
            "bar_track": "rgba(148, 163, 184, 0.2)",
            "bar_marker": "#F8FAFC",
            "part_scheme_bg": "#111C33", "part_scheme_bd": "#334155", "part_scheme_tx": "#CBD5E1",
            "part_sub_bg": "rgba(120, 53, 15, 0.35)", "part_sub_bd": "#F59E0B", "part_sub_tx": "#FDE68A",
            "part_dom_bg": "rgba(29, 78, 216, 0.28)", "part_dom_bd": "#38BDF8", "part_dom_tx": "#BAE6FD",
            "part_path_bg": "#111C33", "part_path_bd": "#475569", "part_path_tx": "#E2E8F0",
            "part_query_bg": "rgba(131, 24, 67, 0.32)", "part_query_bd": "#F472B6", "part_query_tx": "#FBCFE8",
            "sig_red_bg": "rgba(127, 29, 29, 0.22)", "sig_red_bd": "rgba(248, 113, 113, 0.38)",
            "sig_amb_bg": "rgba(120, 53, 15, 0.22)", "sig_amb_bd": "rgba(251, 191, 36, 0.38)",
            "sig_grn_bg": "rgba(6, 78, 59, 0.22)", "sig_grn_bd": "rgba(52, 211, 153, 0.38)",
            "btn_bg": "#111C33",
            "btn_text": "#E2E8F0",
            "btn_border": "rgba(148, 163, 184, 0.28)",
            "btn_hover_bg": "#1B2A4A",
            "tab_bg": "rgba(15, 23, 42, 0.7)",
        }
    else:
        t = {
            "app_bg": "#F4F7FB",
            "spotlight": "radial-gradient(ellipse 75% 45% at 50% -8%, rgba(37, 99, 235, 0.11), transparent 72%)",
            "sidebar_bg": "#FFFFFF",
            "surface": "rgba(255, 255, 255, 0.94)",
            "surface_solid": "#FFFFFF",
            "surface_elev": "#F8FAFC",
            "border": "#CBD5E1",
            "border_strong": "#2563EB",
            "text": "#0F172A",
            "text_muted": "#475569",
            "accent": "#1D4ED8",
            "accent_btn": "#1D4ED8",
            "accent_btn_hover": "#1E40AF",
            "input_bg": "#F8FAFC",
            "pill_bg": "#F8FAFC",
            "pill_strong": "#1D4ED8",
            "phish_bg": "#FEF2F2",
            "phish_border": "#F87171",
            "phish_text": "#DC2626",
            "legit_bg": "#ECFDF5",
            "legit_border": "#34D399",
            "legit_text": "#059669",
            "amber_bg": "#FFFBEB",
            "amber_border": "#F59E0B",
            "amber_text": "#92400E",
            "bar_track": "#E2E8F0",
            "bar_marker": "#0F172A",
            "part_scheme_bg": "#F8FAFC", "part_scheme_bd": "#CBD5E1", "part_scheme_tx": "#475569",
            "part_sub_bg": "#FFFBEB", "part_sub_bd": "#F59E0B", "part_sub_tx": "#92400E",
            "part_dom_bg": "#EFF6FF", "part_dom_bd": "#2563EB", "part_dom_tx": "#1E3A8A",
            "part_path_bg": "#F8FAFC", "part_path_bd": "#94A3B8", "part_path_tx": "#1E293B",
            "part_query_bg": "#FDF2F8", "part_query_bd": "#EC4899", "part_query_tx": "#9D174D",
            "sig_red_bg": "#FEF2F2", "sig_red_bd": "#FECACA",
            "sig_amb_bg": "#FFFBEB", "sig_amb_bd": "#FDE68A",
            "sig_grn_bg": "#ECFDF5", "sig_grn_bd": "#A7F3D0",
            "btn_bg": "#FFFFFF",
            "btn_text": "#0F172A",
            "btn_border": "#CBD5E1",
            "btn_hover_bg": "#F1F5F9",
            "tab_bg": "#FFFFFF",
        }

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: {t['text']};
}}

.stApp {{
    background-color: {t['app_bg']};
    background-image: {t['spotlight']};
    color: {t['text']};
}}

[data-testid="stHeader"] {{
    background: transparent !important;
}}

[data-testid="stSidebar"] {{
    background-color: {t['sidebar_bg']} !important;
    border-right: 1px solid {t['border']};
}}
[data-testid="stSidebar"] * {{
    color: {t['text']};
}}

.block-container {{
    max-width: 1060px;
    padding-top: 1.5rem;
    padding-bottom: 3.5rem;
}}

.ps-nav {{
    background: {t['surface']};
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid {t['border']};
    border-radius: 16px;
    padding: 1.15rem 1.45rem;
    margin-bottom: 1.1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
}}
.ps-brand {{
    display: flex;
    align-items: center;
    gap: 0.85rem;
}}
.ps-brand-name {{
    font-size: 1.7rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: {t['text']};
    margin: 0;
    line-height: 1.1;
}}
.ps-brand-tag {{
    font-size: 0.9rem;
    color: {t['text_muted']};
    margin: 0.22rem 0 0 0;
}}
.ps-pills {{
    display: flex;
    gap: 0.45rem;
    flex-wrap: wrap;
}}
.ps-pill {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 500;
    color: {t['text_muted']};
    background: {t['pill_bg']};
    border: 1px solid {t['border']};
    border-radius: 999px;
    padding: 0.32rem 0.74rem;
}}
.ps-pill strong {{
    color: {t['pill_strong']};
}}

[data-testid="stForm"] {{
    background: {t['surface']};
    backdrop-filter: blur(12px);
    border: 1px solid {t['border']};
    border-radius: 16px;
    padding: 1.2rem 1.35rem 1.05rem 1.35rem;
    box-shadow: 0 10px 30px -15px rgba(2, 6, 23, 0.26);
}}
[data-testid="stTextInput"] label p,
[data-testid="stTextArea"] label p {{
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    color: {t['text']} !important;
}}
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.9rem !important;
    background-color: {t['input_bg']} !important;
    border: 1.5px solid {t['border']} !important;
    border-radius: 10px !important;
    color: {t['text']} !important;
}}
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {{
    border-color: {t['border_strong']} !important;
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.16) !important;
}}

.stButton > button {{
    background-color: {t['btn_bg']} !important;
    color: {t['btn_text']} !important;
    border: 1px solid {t['btn_border']} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: border-color 0.15s ease, background-color 0.15s ease !important;
}}
.stButton > button:hover {{
    background-color: {t['btn_hover_bg']} !important;
    border-color: {t['border_strong']} !important;
}}
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button {{
    background-color: {t['accent_btn']} !important;
    color: #FFFFFF !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}}
.stFormSubmitButton > button:hover {{
    background-color: {t['accent_btn_hover']} !important;
}}

.ps-quick-label {{
    font-size: 0.85rem;
    font-weight: 600;
    color: {t['text_muted']};
    margin: 0.95rem 0 0.45rem 0;
}}

.ps-verdict {{
    border-radius: 16px;
    padding: 1.45rem 1.6rem;
    margin: 1.2rem 0 0.95rem 0;
    border: 1.5px solid;
    backdrop-filter: blur(12px);
}}
.ps-verdict-phish {{
    background: {t['phish_bg']};
    border-color: {t['phish_border']};
}}
.ps-verdict-legit {{
    background: {t['legit_bg']};
    border-color: {t['legit_border']};
}}
.ps-verdict-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1.25rem;
    flex-wrap: wrap;
}}
.ps-badge {{
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    padding: 0.26rem 0.78rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}}
.ps-badge-phish {{ background: #DC2626; color: #FFFFFF; }}
.ps-badge-legit {{ background: #059669; color: #FFFFFF; }}
.ps-verdict-heading {{
    font-size: 1.38rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    color: {t['text']};
    line-height: 1.25;
}}
.ps-verdict-reason {{
    font-size: 0.92rem;
    color: {t['text_muted']};
    margin: 0.38rem 0 0 0;
    max-width: 66ch;
}}
.ps-score-box {{
    background: {t['surface_solid']};
    border: 1px solid {t['border']};
    border-radius: 12px;
    padding: 0.72rem 1.12rem;
    text-align: right;
    min-width: 155px;
}}
.ps-score-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.05rem;
    font-weight: 700;
    line-height: 1.05;
}}
.ps-score-phish {{ color: {t['phish_text']}; }}
.ps-score-legit {{ color: {t['legit_text']}; }}
.ps-score-caption {{
    font-size: 0.78rem;
    font-weight: 500;
    color: {t['text_muted']};
    margin-top: 0.2rem;
}}

.ps-bar-wrap {{ margin-top: 1.1rem; }}
.ps-bar-track {{
    position: relative;
    height: 11px;
    background: {t['bar_track']};
    border-radius: 999px;
    overflow: visible;
}}
.ps-bar-fill {{
    height: 100%;
    border-radius: 999px;
}}
.ps-bar-marker {{
    position: absolute;
    top: -4px;
    width: 3px;
    height: 19px;
    background: {t['bar_marker']};
    border-radius: 2px;
}}
.ps-bar-legend {{
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.77rem;
    color: {t['text_muted']};
    margin-top: 0.48rem;
    flex-wrap: wrap;
    gap: 0.5rem;
}}

.ps-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 0.72rem;
    margin-top: 0.95rem;
}}
.ps-kpi-card {{
    background: {t['surface_solid']};
    border: 1px solid {t['border']};
    border-radius: 11px;
    padding: 0.72rem 0.92rem;
}}
.ps-kpi-label {{
    font-size: 0.77rem;
    font-weight: 500;
    color: {t['text_muted']};
    margin: 0;
}}
.ps-kpi-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.08rem;
    font-weight: 700;
    color: {t['text']};
    margin: 0.2rem 0 0 0;
}}

/* Alert banners */
.ps-alert-red {{
    background: {t['phish_bg']};
    border: 1.5px solid {t['phish_border']};
    color: {t['phish_text']};
    border-radius: 12px;
    padding: 0.9rem 1.15rem;
    font-size: 0.91rem;
    margin-bottom: 0.95rem;
}}
.ps-alert-green {{
    background: {t['legit_bg']};
    border: 1px solid {t['legit_border']};
    color: {t['legit_text']};
    border-radius: 12px;
    padding: 0.78rem 1.1rem;
    font-size: 0.89rem;
    margin-bottom: 0.95rem;
}}
.ps-alert-amber {{
    background: {t['amber_bg']};
    border: 1.5px solid {t['amber_border']};
    color: {t['amber_text']};
    border-radius: 12px;
    padding: 0.88rem 1.12rem;
    font-size: 0.9rem;
    margin-bottom: 0.95rem;
}}

.ps-panel {{
    background: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: 16px;
    padding: 1.12rem 1.32rem;
    margin-bottom: 1.05rem;
}}
.ps-panel-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: {t['text']};
    margin: 0 0 0.22rem 0;
}}
.ps-panel-sub {{
    font-size: 0.84rem;
    color: {t['text_muted']};
    margin: 0 0 0.82rem 0;
}}
.ps-anatomy-grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.58rem;
    align-items: stretch;
}}
.ps-anat-part {{
    border-radius: 10px;
    padding: 0.44rem 0.76rem;
    border: 1.5px solid;
    max-width: 100%;
}}
.ps-anat-lbl {{
    font-size: 0.7rem;
    font-weight: 600;
    margin-bottom: 0.14rem;
    opacity: 0.88;
}}
.ps-anat-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.87rem;
    font-weight: 600;
    word-break: break-all;
}}
.ps-part-scheme {{ background: {t['part_scheme_bg']}; border-color: {t['part_scheme_bd']}; color: {t['part_scheme_tx']}; }}
.ps-part-sub {{ background: {t['part_sub_bg']}; border-color: {t['part_sub_bd']}; color: {t['part_sub_tx']}; }}
.ps-part-dom {{ background: {t['part_dom_bg']}; border-color: {t['part_dom_bd']}; color: {t['part_dom_tx']}; }}
.ps-part-path {{ background: {t['part_path_bg']}; border-color: {t['part_path_bd']}; color: {t['part_path_tx']}; }}
.ps-part-query {{ background: {t['part_query_bg']}; border-color: {t['part_query_bd']}; color: {t['part_query_tx']}; }}

.ps-signal-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 0.72rem;
}}
.ps-signal {{
    display: flex;
    align-items: flex-start;
    gap: 0.7rem;
    border-radius: 12px;
    padding: 0.82rem 0.98rem;
    border: 1px solid;
}}
.ps-sig-red {{ background: {t['sig_red_bg']}; border-color: {t['sig_red_bd']}; }}
.ps-sig-amber {{ background: {t['sig_amb_bg']}; border-color: {t['sig_amb_bd']}; }}
.ps-sig-green {{ background: {t['sig_grn_bg']}; border-color: {t['sig_grn_bd']}; }}
.ps-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-top: 0.35rem;
    flex-shrink: 0;
}}
.ps-dot-red {{ background: #EF4444; }}
.ps-dot-amber {{ background: #F59E0B; }}
.ps-dot-green {{ background: #10B981; }}
.ps-sig-title {{
    font-size: 0.9rem;
    font-weight: 700;
    color: {t['text']};
    margin: 0;
}}
.ps-sig-desc {{
    font-size: 0.83rem;
    color: {t['text_muted']};
    margin: 0.2rem 0 0 0;
    line-height: 1.44;
}}

/* SHAP explainability bars */
.ps-shap-list {{
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
}}
.ps-shap-row {{
    background: {t['surface_solid']};
    border: 1px solid {t['border']};
    border-radius: 10px;
    padding: 0.72rem 0.95rem;
}}
.ps-shap-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.4rem;
    flex-wrap: wrap;
}}
.ps-shap-name {{
    font-size: 0.88rem;
    font-weight: 700;
    color: {t['text']};
}}
.ps-shap-meta {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
}}
.ps-shap-track {{
    width: 100%;
    height: 8px;
    background: {t['bar_track']};
    border-radius: 999px;
    overflow: hidden;
}}
.ps-shap-bar-phish {{
    height: 100%;
    background: #EF4444;
    border-radius: 999px;
}}
.ps-shap-bar-legit {{
    height: 100%;
    background: #10B981;
    border-radius: 999px;
}}
.ps-shap-dir-phish {{ color: {t['phish_text']}; }}
.ps-shap-dir-legit {{ color: {t['legit_text']}; }}

.ps-guide-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.82rem;
    margin: 1.2rem 0 0.5rem 0;
}}
.ps-guide-card {{
    background: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: 14px;
    padding: 1.02rem 1.18rem;
}}
.ps-guide-title {{
    font-size: 0.92rem;
    font-weight: 700;
    color: {t['text']};
    margin: 0 0 0.3rem 0;
}}
.ps-guide-desc {{
    font-size: 0.84rem;
    color: {t['text_muted']};
    margin: 0;
    line-height: 1.46;
}}

.ps-side-card {{
    background: {t['surface_elev']};
    border: 1px solid {t['border']};
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin: 0.6rem 0 1rem 0;
    font-size: 0.84rem;
}}
.ps-side-row {{
    display: flex;
    justify-content: space-between;
    padding: 0.28rem 0;
    border-bottom: 1px dashed {t['border']};
}}
.ps-side-row:last-child {{ border-bottom: none; }}
.ps-side-val {{
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    color: {t['accent']};
}}

.stTabs [data-baseweb="tab-list"] {{
    gap: 0.45rem;
}}
.stTabs [data-baseweb="tab"] {{
    background: {t['tab_bg']};
    border: 1px solid {t['border']};
    border-radius: 9px 9px 0 0;
    color: {t['text_muted']} !important;
    padding: 0.45rem 1rem;
    font-weight: 600;
}}
.stTabs [aria-selected="true"] {{
    color: {t['accent']} !important;
    border-color: {t['border_strong']} !important;
}}
hr {{
    border-color: {t['border']} !important;
}}
</style>
"""


def resolve_artifact_paths(
    custom_models_dir: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path], str]:
    candidates: List[Tuple[str, Path]] = []
    if custom_models_dir and custom_models_dir.strip():
        p = Path(custom_models_dir.strip())
        candidates.append(("Custom", p))
    candidates.append(("Google Drive", DRIVE_MODELS_DIR))
    candidates.append(("Lokal", LOCAL_MODELS_DIR))

    for source_label, folder in candidates:
        model_path = folder / "xgb_phishing.pkl"
        meta_path = folder / "metadata.json"
        if model_path.exists():
            return model_path, meta_path if meta_path.exists() else None, source_label

    return None, None, "Tidak ditemukan"


@st.cache_resource(show_spinner=False)
def load_model_and_metadata(
    model_path_str: str,
    meta_path_str: Optional[str],
    mtime_ns: int,
    ngram_mtime_ns: int = 0,
) -> Tuple[Any, Dict[str, Any], Optional[Any]]:
    _ = (mtime_ns, ngram_mtime_ns)
    model_path = Path(model_path_str)
    model = joblib.load(model_path_str)

    metadata: Dict[str, Any] = {
        "feature_order": DEFAULT_FEATURE_ORDER,
        "threshold_phishing": 0.40,
        "label_mapping": {"0": "phishing", "1": "legitimate"},
    }
    if meta_path_str and Path(meta_path_str).exists():
        loaded_meta = json.loads(Path(meta_path_str).read_text(encoding="utf-8"))
        metadata.update(loaded_meta)

    ngram_pipeline: Optional[Any] = None
    ngram_artifact = metadata.get("ngram_artifact")
    if isinstance(ngram_artifact, str) and "/" not in ngram_artifact and "\\" not in ngram_artifact:
        ngram_path = model_path.parent / ngram_artifact
        if ngram_path.exists():
            ngram_pipeline = joblib.load(str(ngram_path))

    try:
        model.set_params(device="cpu")
    except Exception:
        pass

    return model, metadata, ngram_pipeline


def _compute_shap_top(
    model: Any,
    X_input: pd.DataFrame,
    ordered_cols: List[str],
    row_values: Dict[str, int],
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    try:
        dmat = xgb.DMatrix(X_input, feature_names=ordered_cols)
        contribs = model.get_booster().predict(dmat, pred_contribs=True)[0][:-1]
        items: List[Dict[str, Any]] = []
        for col, raw_val in zip(ordered_cols, contribs):
            # In binary:logistic with label 0=phishing, 1=legitimate,
            # margin = logit(P(y=1)). Flip sign so positive = pushes toward PHISHING.
            phish_impact = float(-raw_val)
            items.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS_ID.get(col, col),
                    "value": int(row_values.get(col, 0)),
                    "impact": phish_impact,
                }
            )
        items.sort(key=lambda x: abs(x["impact"]), reverse=True)
        return items[:top_k]
    except Exception:
        return []


def predict_url(
    url: str,
    model: Any,
    feature_order: List[str],
    threshold_phishing: float,
    ngram_pipeline: Optional[Any] = None,
    include_shap: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    normalized = normalize_url(url)
    shortener_flag = is_shortener(url)
    brand_check = check_brand_impersonation(normalized)
    feats = extract_features(url)

    ordered_cols = feature_order if feature_order else DEFAULT_FEATURE_ORDER
    if ngram_pipeline is not None and _NGRAM_FEATURE_NAME in ordered_cols:
        text = _url_to_scheme_invariant_text(normalized)
        ng_prob_phish = float(ngram_pipeline.predict_proba([text])[0, 0])
        feats[_NGRAM_FEATURE_NAME] = int(round(ng_prob_phish * 1000))

    row = {col: int(feats.get(col, 0)) for col in ordered_cols}
    X_input = pd.DataFrame([row])[ordered_cols]

    proba = model.predict_proba(X_input)[0]
    proba_phishing = float(proba[0])
    proba_legit = float(proba[1]) if len(proba) > 1 else float(1.0 - proba_phishing)

    is_phishing = proba_phishing >= threshold_phishing
    verdict = "PHISHING" if is_phishing else "LEGITIMATE"
    shap_top = _compute_shap_top(model, X_input, ordered_cols, row, top_k=6) if include_shap else []
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "input_url": url.strip(),
        "normalized_url": normalized,
        "is_shortener": shortener_flag,
        "brand_check": brand_check,
        "proba_phishing": proba_phishing,
        "proba_legit": proba_legit,
        "threshold_phishing": threshold_phishing,
        "verdict": verdict,
        "is_phishing": is_phishing,
        "latency_ms": latency_ms,
        "features": row,
        "shap_top": shap_top,
    }


def _build_signals(
    features: Dict[str, int],
    shortener_flag: bool,
    brand_check: BrandCheckResult,
) -> List[Tuple[str, str, str]]:
    signals: List[Tuple[str, str, str]] = []

    if brand_check.status == "impersonation":
        signals.append(("red", f"Meniru merek {brand_check.brand_name}", brand_check.detail))
    elif brand_check.status == "typosquatting":
        signals.append(("red", f"Indikasi typosquatting {brand_check.brand_name}", brand_check.detail))
    elif brand_check.status == "official":
        signals.append(("green", f"Domain resmi {brand_check.brand_name}", brand_check.detail))

    if features.get("alamat_ip", 0) == 1:
        signals.append(("red", "Menggunakan alamat IP langsung", "Host berupa IPv4 literal, bukan nama domain resmi."))
    if features.get("ada_simbol_at", 0) == 1:
        signals.append(("red", "Mengandung simbol '@'", "Trik pengalihan untuk menyamarkan domain tujuan sebenarnya."))
    if features.get("kata_kunci_sensitif", 0) >= 2:
        n_kw = features["kata_kunci_sensitif"]
        signals.append(("red", f"{n_kw} kata kunci sensitif terdeteksi", "Kombinasi kata umpan seperti login, verify, update, klaim, atau otp."))
    elif features.get("kata_kunci_sensitif", 0) == 1:
        signals.append(("amber", "1 kata kunci sensitif terdeteksi", "Pastikan halaman login atau verifikasi benar berasal dari domain resmi."))
    if features.get("tld_berisiko", 0) == 1:
        signals.append(("red", "Ekstensi domain (TLD) berisiko tinggi", "Suffix domain ini sering dimanfaatkan dalam kampanye phishing."))
    if features.get("ada_ekstensi_berisiko", 0) == 1:
        signals.append(("red", "Ekstensi berkas berisiko", "Path berakhir dengan .php, .apk, .exe, atau berkas eksekusi."))
    if features.get("jumlah_subdomain", 0) >= 2:
        signals.append(("red", f"Subdomain bertingkat ({features['jumlah_subdomain']} level)", "Sering dipakai meniru nama merek di depan domain palsu."))
    if features.get("jumlah_strip_host", 0) >= 1:
        signals.append(("amber", f"Tanda hubung pada host ({features['jumlah_strip_host']})", "Domain tiruan kerap menggabungkan nama merek dengan tanda hubung."))
    if features.get("entropi_url_x100", 0) >= 430:
        signals.append(("amber", f"Entropi karakter tinggi ({features['entropi_url_x100'] / 100:.2f})", "Susunan karakter URL terlihat acak atau disamarkan."))
    if shortener_flag:
        signals.append(("amber", "Layanan pemendek tautan (shortener)", "Tujuan akhir tersembunyi; cek sumber pengirim sebelum membuka."))

    if (
        features.get("tld_tepercaya", 0) == 1
        and features.get("jumlah_strip_host", 0) == 0
        and features.get("jumlah_subdomain", 0) <= 1
    ):
        signals.append(("green", "TLD resmi dengan struktur host bersih", "Memakai suffix institusi/resmi (.co.id/.go.id/.ac.id/.edu/.gov) tanpa pola tiruan."))
    if features.get("kata_kunci_sensitif", 0) == 0:
        signals.append(("green", "Bebas kata kunci umpan phishing", "Tidak ditemukan kata pancingan sensitif pada host maupun path."))
    if features.get("alamat_ip", 0) == 0 and features.get("ada_simbol_at", 0) == 0:
        signals.append(("green", "Format host standar", "Bukan alamat IP mentah dan tidak memakai simbol '@' pengalih host."))

    return signals


def _render_brand_banner(brand_check: BrandCheckResult) -> str:
    if brand_check.status == "impersonation":
        return (
            '<div class="ps-alert-red">'
            f'<strong>Peringatan tiruan merek ({html.escape(brand_check.brand_name or "")}):</strong> '
            f'{html.escape(brand_check.detail)}'
            "</div>"
        )
    if brand_check.status == "typosquatting":
        return (
            '<div class="ps-alert-red">'
            f'<strong>Peringatan typosquatting ({html.escape(brand_check.brand_name or "")}):</strong> '
            f'{html.escape(brand_check.detail)}'
            "</div>"
        )
    if brand_check.status == "official":
        return (
            '<div class="ps-alert-green">'
            f'<strong>Domain resmi terverifikasi ({html.escape(brand_check.brand_name or "")}):</strong> '
            f'{html.escape(brand_check.detail)}'
            "</div>"
        )
    return ""


def _render_url_anatomy(normalized_url: str) -> str:
    parsed = urlparse(normalized_url)
    host = (parsed.hostname or "").strip(".")
    ext = _TLD_EXTRACTOR(host)
    scheme = parsed.scheme or "http"

    parts: List[Tuple[str, str, str]] = [("ps-part-scheme", "Skema", f"{scheme}://")]
    if ext.subdomain:
        parts.append(("ps-part-sub", "Subdomain", ext.subdomain))
    if ext.domain and ext.suffix:
        parts.append(("ps-part-dom", "Domain utama (tujuan asli)", f"{ext.domain}.{ext.suffix}"))
    elif host:
        parts.append(("ps-part-dom", "Host tujuan", host))
    if parsed.path and parsed.path != "/":
        parts.append(("ps-part-path", "Path", parsed.path))
    if parsed.query:
        parts.append(("ps-part-query", "Query", f"?{parsed.query}"))

    cards_html = "".join(
        f'<div class="ps-anat-part {cls}">'
        f'<div class="ps-anat-lbl">{html.escape(lbl)}</div>'
        f'<div class="ps-anat-val">{html.escape(val)}</div>'
        f"</div>"
        for cls, lbl, val in parts
    )

    return (
        '<div class="ps-panel">'
        '<div class="ps-panel-title">Anatomi tautan</div>'
        '<div class="ps-panel-sub">Periksa kotak biru untuk melihat domain tujuan sebenarnya, bukan hanya nama yang terlihat di subdomain.</div>'
        f'<div class="ps-anatomy-grid">{cards_html}</div>'
        "</div>"
    )


def _render_shap_panel(shap_top: List[Dict[str, Any]]) -> str:
    if not shap_top:
        return '<div class="ps-panel"><div class="ps-panel-sub">Penjelasan AI (SHAP) tidak tersedia untuk model ini.</div></div>'

    max_abs = max((abs(item["impact"]) for item in shap_top), default=1.0) or 1.0
    rows_html: List[str] = []
    for item in shap_top:
        impact = float(item["impact"])
        pct = min(max((abs(impact) / max_abs) * 100.0, 4.0), 100.0)
        is_push_phish = impact >= 0
        bar_cls = "ps-shap-bar-phish" if is_push_phish else "ps-shap-bar-legit"
        dir_cls = "ps-shap-dir-phish" if is_push_phish else "ps-shap-dir-legit"
        direction_txt = "→ PHISHING" if is_push_phish else "→ AMAN"
        sign_txt = f"{impact:+.2f}"
        rows_html.append(
            '<div class="ps-shap-row">'
            '<div class="ps-shap-head">'
            f'<span class="ps-shap-name">{html.escape(item["label"])} <span style="opacity:0.7;">(nilai: {item["value"]})</span></span>'
            f'<span class="ps-shap-meta {dir_cls}">{sign_txt} log-odds {direction_txt}</span>'
            "</div>"
            f'<div class="ps-shap-track"><div class="{bar_cls}" style="width:{pct:.1f}%;"></div></div>'
            "</div>"
        )

    return (
        '<div class="ps-panel">'
        '<div class="ps-panel-title">Faktor paling berpengaruh menurut XGBoost (TreeSHAP)</div>'
        '<div class="ps-panel-sub">Batang merah mendorong skor naik ke arah PHISHING; batang hijau mendorong skor turun ke arah AMAN.</div>'
        f'<div class="ps-shap-list">{"".join(rows_html)}</div>'
        "</div>"
    )


def _brand_label(bc: BrandCheckResult) -> str:
    if bc.status == "impersonation":
        return f"Tiruan {bc.brand_name}"
    if bc.status == "typosquatting":
        return f"Typo {bc.brand_name}"
    if bc.status == "official":
        return f"Resmi ({bc.brand_name})"
    return "-"


def main() -> None:
    st.set_page_config(
        page_title="Physink — Tenggelamkan Tautan Phishing",
        page_icon="⚓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "scan_history" not in st.session_state:
        st.session_state.scan_history = []
    if "url_input_value" not in st.session_state:
        st.session_state.url_input_value = ""
    if "batch_input_value" not in st.session_state:
        st.session_state.batch_input_value = ""
    if "theme_mode" not in st.session_state:
        st.session_state.theme_mode = "night"

    is_night = st.session_state.theme_mode == "night"
    st.markdown(_theme_css(st.session_state.theme_mode), unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### Tampilan & Pengaturan")
        theme_cols = st.columns(2)
        if theme_cols[0].button("🌙 Night", width="stretch", disabled=is_night):
            st.session_state.theme_mode = "night"
            st.rerun()
        if theme_cols[1].button("☀️ Day", width="stretch", disabled=not is_night):
            st.session_state.theme_mode = "day"
            st.rerun()

        st.markdown("---")
        # Path model hanya dibaca dari env server / folder terpercaya (bukan input browser)
        env_dir = os.environ.get("PHISHING_MODELS_DIR", "")
        model_path, meta_path, source_label = resolve_artifact_paths(env_dir)
        if model_path is None:
            st.error("Artefak model tidak tersedia di server. Hubungi administrator.")
            st.stop()

        mtime_ns = model_path.stat().st_mtime_ns
        ngram_candidate = model_path.parent / "char_ngram_pipeline.pkl"
        ngram_mtime_ns = ngram_candidate.stat().st_mtime_ns if ngram_candidate.exists() else 0
        model, metadata, ngram_pipeline = load_model_and_metadata(
            str(model_path),
            str(meta_path) if meta_path else None,
            mtime_ns,
            ngram_mtime_ns,
        )

        default_th = float(metadata.get("threshold_phishing", 0.40))
        default_th = min(max(default_th, 0.05), 0.95)
        threshold_phishing = st.slider(
            "Batas waspada phishing",
            min_value=0.05,
            max_value=0.95,
            value=default_th,
            step=0.01,
            help="Tautan dengan skor risiko >= batas ini akan ditenggelamkan sebagai PHISHING.",
        )

        m_eval = metadata.get("metrics_at_threshold", {})
        split_info = metadata.get("split_info", {})
        roc_auc = metadata.get("roc_auc_phishing")
        n_feats = len(metadata.get("feature_order", DEFAULT_FEATURE_ORDER))
        is_hybrid = ngram_pipeline is not None and metadata.get("architecture") == "hybrid_ngram_xgb"
        arch_label = "Hybrid AI" if is_hybrid else "XGBoost"

        st.markdown(
            f"""
            <div class="ps-side-card">
                <div style="font-weight:700; margin-bottom:0.45rem;">Performa uji (domain baru)</div>
                <div class="ps-side-row"><span>Arsitektur</span><span class="ps-side-val">{arch_label}</span></div>
                <div class="ps-side-row"><span>ROC-AUC</span><span class="ps-side-val">{f"{roc_auc*100:.2f}%" if isinstance(roc_auc, (int, float)) else "-"}</span></div>
                <div class="ps-side-row"><span>Recall phishing</span><span class="ps-side-val">{f"{m_eval['recall_phishing']*100:.2f}%" if 'recall_phishing' in m_eval else "-"}</span></div>
                <div class="ps-side-row"><span>Akurasi overall</span><span class="ps-side-val">{f"{m_eval['accuracy']*100:.2f}%" if 'accuracy' in m_eval else "-"}</span></div>
                <div class="ps-side-row"><span>Overlap domain</span><span class="ps-side-val">{split_info.get("domain_overlap", 0)}</span></div>
                <div class="ps-side-row"><span>Fitur aktif</span><span class="ps-side-val">{n_feats} fitur</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(f"Sumber model: `{source_label}` (terverifikasi)")
        with st.expander("Ringkasan model", expanded=False):
            safe_meta = {
                "model_type": metadata.get("model_type"),
                "features_count": n_feats,
                "threshold_phishing": metadata.get("threshold_phishing"),
                "roc_auc_phishing": metadata.get("roc_auc_phishing"),
                "metrics_at_threshold": m_eval,
                "trained_at_utc": metadata.get("trained_at_utc"),
            }
            st.json(safe_meta)

        if st.button("Hapus riwayat sesi", width="stretch"):
            st.session_state.scan_history = []
            st.rerun()

    feature_order = metadata.get("feature_order", DEFAULT_FEATURE_ORDER)
    roc_auc_text = f"{roc_auc*100:.1f}%" if isinstance(roc_auc, (int, float)) else "-"
    rec_text = f"{m_eval['recall_phishing']*100:.1f}%" if "recall_phishing" in m_eval else "-"

    # Top Header + Quick Day/Night Toggle button
    top_left, top_right = st.columns([5.2, 1.1], vertical_alignment="center")
    with top_left:
        st.markdown(
            f"""
            <div class="ps-nav">
                <div class="ps-brand">
                    {_physink_logo_svg(is_night=is_night, size=46)}
                    <div>
                        <h1 class="ps-brand-name">Physink</h1>
                        <p class="ps-brand-tag">Deteksi dan tenggelamkan tautan phishing sebelum sempat dibuka.</p>
                    </div>
                </div>
                <div class="ps-pills">
                    <span class="ps-pill">{arch_label} <strong>{len(feature_order)} fitur</strong></span>
                    <span class="ps-pill">Recall <strong>{rec_text}</strong></span>
                    <span class="ps-pill">AUC <strong>{roc_auc_text}</strong></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_right:
        toggle_label = "☀️ Mode Day" if is_night else "🌙 Mode Night"
        if st.button(toggle_label, key="header_theme_toggle", width="stretch"):
            st.session_state.theme_mode = "day" if is_night else "night"
            st.rerun()

    # Mode Tabs: Single vs Batch
    tab_single, tab_batch = st.tabs(["🔍 Cek satu tautan", "📋 Cek banyak tautan (Batch)"])

    with tab_single:
        with st.form("url_scan_form", clear_on_submit=False):
            col_input, col_btn = st.columns([4.8, 1.3], vertical_alignment="bottom")
            with col_input:
                url_input = st.text_input(
                    "Tempel tautan (URL) untuk diperiksa",
                    value=st.session_state.url_input_value,
                    placeholder="https://www.bca.co.id/id/personal atau http://login.verify.bca-secure.co.id/update",
                )
            with col_btn:
                submitted = st.form_submit_button("Periksa tautan", type="primary", width="stretch")

        st.markdown('<div class="ps-quick-label">Uji cepat dengan contoh tautan</div>', unsafe_allow_html=True)
        ex_cols = st.columns(4)
        examples = [
            ("Shortener (bit.ly)", "https://bit.ly/3xYzAbC"),
            ("Phishing tiruan bank", "http://login.verify.bca-secure.co.id/update"),
            ("Typosquatting (tokopedla)", "https://www.tokopedla.com/promo"),
            ("Situs resmi (.co.id)", "https://www.bca.co.id/id/personal"),
        ]
        selected_example: Optional[str] = None
        for idx, (label, sample_url) in enumerate(examples):
            if ex_cols[idx].button(label, width="stretch"):
                selected_example = sample_url
                st.session_state.url_input_value = sample_url

        target_url = selected_example or (url_input if submitted else "")

        if target_url:
            cleaned_url, validation_err = _sanitize_url_input(target_url)
            if validation_err:
                st.warning(validation_err)
            else:
                result = predict_url(
                    cleaned_url,
                    model,
                    feature_order,
                    threshold_phishing,
                    ngram_pipeline=ngram_pipeline,
                    include_shap=True,
                )
                brand_check: BrandCheckResult = result["brand_check"]
                signals = _build_signals(result["features"], result["is_shortener"], brand_check)

                proba_pct = result["proba_phishing"] * 100.0
                legit_pct = result["proba_legit"] * 100.0
                th_pct = result["threshold_phishing"] * 100.0
                red_signals = [s[1] for s in signals if s[0] == "red"]

                if result["is_phishing"]:
                    reason_text = (
                        "Pemicu utama: " + ", ".join(red_signals[:3]) + "."
                        if red_signals
                        else "Pola struktur tautan dan distribusi karakternya menyerupai tautan phishing pada data latih."
                    )
                    verdict_cls = "ps-verdict-phish"
                    badge_cls = "ps-badge-phish"
                    score_cls = "ps-score-phish"
                    bar_color = "#EF4444"
                    badge_text = "TENGGELAMKAN · PHISHING"
                    heading_text = "Tautan berbahaya — hindari membuka atau mengisi data"
                else:
                    reason_text = (
                        "Struktur domain, pola teks AI, dan karakter berada di bawah batas waspada phishing aktif."
                    )
                    verdict_cls = "ps-verdict-legit"
                    badge_cls = "ps-badge-legit"
                    score_cls = "ps-score-legit"
                    bar_color = "#10B981"
                    badge_text = "AMAN · LEGITIMATE"
                    heading_text = "Tautan tampak aman berdasarkan analisis AI & leksikal"

                st.markdown(
                    f"""
                    <div class="ps-verdict {verdict_cls}">
                        <div class="ps-verdict-top">
                            <div>
                                <span class="ps-badge {badge_cls}">{badge_text}</span>
                                <h2 class="ps-verdict-heading">{heading_text}</h2>
                                <p class="ps-verdict-reason">{html.escape(reason_text)}</p>
                            </div>
                            <div class="ps-score-box">
                                <div class="ps-score-num {score_cls}">{proba_pct:.1f}%</div>
                                <div class="ps-score-caption">Skor risiko phishing</div>
                            </div>
                        </div>
                        <div class="ps-bar-wrap">
                            <div class="ps-bar-track">
                                <div class="ps-bar-fill" style="width:{min(max(proba_pct, 1.5), 100.0):.1f}%; background:{bar_color};"></div>
                                <div class="ps-bar-marker" style="left:{th_pct:.1f}%;"></div>
                            </div>
                            <div class="ps-bar-legend">
                                <span>0% Aman</span>
                                <span>Garis batas aktif: {th_pct:.0f}%</span>
                                <span>100% Phishing</span>
                            </div>
                        </div>
                        <div class="ps-kpi-grid">
                            <div class="ps-kpi-card">
                                <p class="ps-kpi-label">Vonis</p>
                                <p class="ps-kpi-val">{result['verdict']}</p>
                            </div>
                            <div class="ps-kpi-card">
                                <p class="ps-kpi-label">Risiko phishing</p>
                                <p class="ps-kpi-val">{proba_pct:.1f}%</p>
                            </div>
                            <div class="ps-kpi-card">
                                <p class="ps-kpi-label">Peluang aman</p>
                                <p class="ps-kpi-val">{legit_pct:.1f}%</p>
                            </div>
                            <div class="ps-kpi-card">
                                <p class="ps-kpi-label">Waktu analisis</p>
                                <p class="ps-kpi-val">{result['latency_ms']:.1f} ms</p>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                brand_html = _render_brand_banner(brand_check)
                if brand_html:
                    st.markdown(brand_html, unsafe_allow_html=True)

                if result["is_shortener"]:
                    st.markdown(
                        """
                        <div class="ps-alert-amber">
                            <strong>Peringatan pemendek URL:</strong> Tautan ini menggunakan layanan pemendek tautan.
                            Alamat tujuan aslinya disembunyikan—pastikan pengirimnya tepercaya sebelum mengklik.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown(_render_url_anatomy(result["normalized_url"]), unsafe_allow_html=True)

                sub_sig, sub_shap, sub_feat = st.tabs(
                    [
                        "Sinyal analisis",
                        "Penjelasan AI (SHAP)",
                        f"Detail {len(result['features'])} fitur",
                    ]
                )

                with sub_sig:
                    items_html = []
                    for level, title, desc in signals:
                        sig_cls = "ps-sig-red" if level == "red" else "ps-sig-amber" if level == "amber" else "ps-sig-green"
                        dot_cls = "ps-dot-red" if level == "red" else "ps-dot-amber" if level == "amber" else "ps-dot-green"
                        items_html.append(
                            f'<div class="ps-signal {sig_cls}">'
                            f'<span class="ps-dot {dot_cls}"></span>'
                            f'<div><p class="ps-sig-title">{html.escape(title)}</p>'
                            f'<p class="ps-sig-desc">{html.escape(desc)}</p></div>'
                            f"</div>"
                        )
                    st.markdown(
                        f'<div class="ps-signal-grid">{"".join(items_html)}</div>',
                        unsafe_allow_html=True,
                    )

                with sub_shap:
                    st.markdown(_render_shap_panel(result["shap_top"]), unsafe_allow_html=True)

                with sub_feat:
                    feat_rows = [
                        {
                            "Kategori": FEATURE_CATEGORIES.get(key, "Lainnya"),
                            "Fitur": key,
                            "Deskripsi": FEATURE_LABELS_ID.get(key, key),
                            "Nilai": val,
                        }
                        for key, val in result["features"].items()
                    ]
                    st.dataframe(pd.DataFrame(feat_rows), width="stretch", hide_index=True)

                entry = {
                    "Waktu": datetime.now().strftime("%H:%M:%S"),
                    "URL": result["input_url"],
                    "Vonis": result["verdict"],
                    "Risiko (%)": round(proba_pct, 1),
                    "Merek": _brand_label(brand_check),
                    "Shortener": "Ya" if result["is_shortener"] else "Tidak",
                    "Latensi (ms)": round(result["latency_ms"], 1),
                }
                history = st.session_state.scan_history
                if not history or history[0]["URL"] != entry["URL"] or history[0]["Vonis"] != entry["Vonis"]:
                    history.insert(0, entry)
                    st.session_state.scan_history = history[:50]
        else:
            st.markdown(
                """
                <div class="ps-guide-grid">
                    <div class="ps-guide-card">
                        <p class="ps-guide-title">1. Hybrid AI + 29 fitur</p>
                        <p class="ps-guide-desc">Menggabungkan skor pola karakter N-Gram (3–5 huruf) dengan 28 fitur leksikal secara offline.</p>
                    </div>
                    <div class="ps-guide-card">
                        <p class="ps-guide-title">2. Brand Guard & Typosquatting</p>
                        <p class="ps-guide-desc">Mendeteksi domain palsu yang meniru bank, e-wallet, dan layanan populer Indonesia & global.</p>
                    </div>
                    <div class="ps-guide-card">
                        <p class="ps-guide-title">3. Penjelasan AI (TreeSHAP)</p>
                        <p class="ps-guide-desc">Lihat persis faktor mana yang mendorong skor naik ke phishing atau turun ke aman.</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_batch:
        if st.button("Muat 5 contoh campuran", key="load_batch_samples"):
            st.session_state.batch_input_value = BATCH_SAMPLE_TEXT
            st.rerun()

        with st.form("batch_scan_form", clear_on_submit=False):
            batch_raw = st.text_area(
                f"Tempel daftar URL (1 baris = 1 URL, maksimal {MAX_BATCH_URLS} tautan)",
                value=st.session_state.batch_input_value,
                height=160,
                placeholder="https://www.bca.co.id/id/personal\nhttp://login.verify.bca-secure.co.id/update\nhttps://www.tokopedla.com/promo",
            )
            batch_submit = st.form_submit_button("Periksa semua tautan", type="primary", width="stretch")

        if batch_submit:
            st.session_state.batch_input_value = batch_raw
            raw_lines = [line for line in batch_raw.splitlines() if line.strip()]
            if not raw_lines:
                st.warning("Tempel minimal 1 URL untuk pemeriksaan batch.")
            else:
                if len(raw_lines) > MAX_BATCH_URLS:
                    st.warning(f"Jumlah tautan melebihi batas; hanya {MAX_BATCH_URLS} baris pertama yang diperiksa.")
                    raw_lines = raw_lines[:MAX_BATCH_URLS]

                rows: List[Dict[str, Any]] = []
                skipped = 0
                phish_count = 0
                total_ms = 0.0
                for line in raw_lines:
                    cleaned, err = _sanitize_url_input(line)
                    if err:
                        skipped += 1
                        continue
                    res = predict_url(
                        cleaned,
                        model,
                        feature_order,
                        threshold_phishing,
                        ngram_pipeline=ngram_pipeline,
                        include_shap=False,
                    )
                    if res["is_phishing"]:
                        phish_count += 1
                    total_ms += res["latency_ms"]
                    rows.append(
                        {
                            "URL": res["input_url"],
                            "Vonis": res["verdict"],
                            "Risiko (%)": round(res["proba_phishing"] * 100.0, 1),
                            "Peringatan Merek": _brand_label(res["brand_check"]),
                            "Shortener": "Ya" if res["is_shortener"] else "Tidak",
                            "Latensi (ms)": round(res["latency_ms"], 1),
                        }
                    )

                if rows:
                    batch_df = pd.DataFrame(rows)
                    legit_count = len(rows) - phish_count
                    avg_ms = total_ms / len(rows)
                    st.markdown(
                        f"""
                        <div class="ps-kpi-grid" style="margin-bottom:1rem;">
                            <div class="ps-kpi-card">
                                <p class="ps-kpi-label">Total diperiksa</p>
                                <p class="ps-kpi-val">{len(rows)}</p>
                            </div>
                            <div class="ps-kpi-card">
                                <p class="ps-kpi-label">Tenggelamkan (Phishing)</p>
                                <p class="ps-kpi-val" style="color:#EF4444;">{phish_count}</p>
                            </div>
                            <div class="ps-kpi-card">
                                <p class="ps-kpi-label">Aman (Legitimate)</p>
                                <p class="ps-kpi-val" style="color:#10B981;">{legit_count}</p>
                            </div>
                            <div class="ps-kpi-card">
                                <p class="ps-kpi-label">Rata-rata latensi</p>
                                <p class="ps-kpi-val">{avg_ms:.1f} ms</p>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if skipped:
                        st.caption(f"{skipped} baris dilewati karena tidak valid atau melebihi {MAX_URL_LENGTH} karakter.")
                    st.dataframe(batch_df, width="stretch", hide_index=True)
                    st.download_button(
                        "Unduh hasil batch CSV",
                        data=_safe_csv_bytes(batch_df),
                        file_name="physink_batch.csv",
                        mime="text/csv",
                        width="stretch",
                    )

    # Riwayat sesi
    st.markdown("---")
    h_col1, h_col2 = st.columns([4, 1], vertical_alignment="center")
    with h_col1:
        st.markdown("#### Riwayat pemeriksaan sesi")
    if st.session_state.scan_history:
        hist_df = pd.DataFrame(st.session_state.scan_history)
        with h_col2:
            st.download_button(
                "Unduh CSV",
                data=_safe_csv_bytes(hist_df),
                file_name="physink_riwayat.csv",
                mime="text/csv",
                width="stretch",
            )
        st.dataframe(hist_df, width="stretch", hide_index=True)
    else:
        st.caption("Belum ada tautan yang diperiksa pada sesi ini.")


if __name__ == "__main__":
    main()
