import base64
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from html import escape, unescape
import io
import os
from pathlib import Path
import re
import unicodedata

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from persistence import SupabaseRequestError, SupabaseStore


BASE_DIR = Path(__file__).resolve().parent
OLD_DATA_PATH = BASE_DIR / "data" / "Label_sentimen_transformer.csv"
NEW_LABELS_PATH = BASE_DIR / "data" / "mbg_sentimen_rapi.csv"
MODEL_PATH = BASE_DIR / "model_terbaik_indobert"
BRAND_ICON_PATH = BASE_DIR / "assets" / "favicon-32.png"

SENTIMENTS = ("negatif", "netral", "positif")
DISPLAY_LABELS = {
    "negatif": "Negative",
    "netral": "Neutral",
    "positif": "Positive",
}
SENTIMENT_SYMBOLS = {
    "negatif": "☹",
    "netral": "−",
    "positif": "☺",
}
DISPLAY_LABELS_WITH_ICONS = {
    DISPLAY_LABELS[sentiment]: f"{SENTIMENT_SYMBOLS[sentiment]} {DISPLAY_LABELS[sentiment]}"
    for sentiment in SENTIMENTS
}
COLORS = {
    "negatif": "#D64545",
    "netral": "#C9922B",
    "positif": "#1F9D6B",
}
ACCENT_COLOR = "#2F80ED"
EXPECTED_ID2LABEL = {0: "negatif", 1: "netral", 2: "positif"}
# Match the existing local inference settings in test_model.py.
MAX_LENGTH = 128
MAX_SESSION_HISTORY = 500


def configured_supabase_store() -> SupabaseStore | None:
    try:
        settings = st.secrets.get("supabase", {})
    except StreamlitSecretNotFoundError:
        settings = {}
    if not isinstance(settings, Mapping):
        raise ValueError("The [supabase] settings must be a TOML table.")

    url = os.environ.get("SUPABASE_URL") or settings.get("url")
    anon_key = os.environ.get("SUPABASE_ANON_KEY") or settings.get("anon_key")
    if not url and not anon_key:
        return None
    if not url or not anon_key:
        raise ValueError("Both Supabase URL and anon key must be configured.")
    return SupabaseStore(url, anon_key)


def persist_analysis_records(records: list[dict]) -> None:
    try:
        store = configured_supabase_store()
    except ValueError as error:
        st.error(f"Analyses were not saved to the shared dashboard: {error}")
        return

    if store is None:
        st.warning(
            "Supabase is not configured. This analysis is available only in "
            "your current session."
        )
        return

    try:
        store.save_analyses(records)
    except SupabaseRequestError as error:
        st.error(f"Could not save analyses to the shared dashboard: {error}")


st.set_page_config(
    page_title="MBG Insight - Sentiment Analysis",
    page_icon=str(BRAND_ICON_PATH),
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --sidebar: #0F2A47;
            --bg: #F5F7FA;
            --card: #FFFFFF;
            --border: #E3E8EF;
            --accent: #2F80ED;
            --text-primary: #1A2433;
            --text-secondary: #5B6B80;
            --positive: #1F9D6B;
            --negative: #D64545;
            --neutral: #C9922B;
            --sidebar-text-secondary: #B8C4D6;
            --positive-soft: #EAF6F0;
            --negative-soft: #FCEDEE;
            --neutral-soft: #FBF3E7;
            --accent-soft: #EAF2FE;
            --deep-navy: var(--sidebar);
            --primary-navy: var(--sidebar);
            --secondary-blue: var(--accent);
            --accent-blue: var(--accent);
            --background: var(--bg);
            --light-blue: var(--accent-soft);
            --main-text: var(--text-primary);
            --secondary-text: var(--text-secondary);
        }

        html, body, [class*="css"] {
            font-family: "Plus Jakarta Sans", "Segoe UI", sans-serif;
        }

        .stApp {
            background: var(--background);
            color: var(--main-text);
        }
        #MainMenu, footer, [data-testid="stHeader"] {
            display: none;
        }

        [data-testid="stSidebar"] {
            width: 220px !important;
            min-width: 220px !important;
            background: var(--deep-navy);
            border-right: 1px solid rgba(255,255,255,.08);
        }
        [data-testid="stSidebar"] > div:first-child {
            width: 220px;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding: 1.1rem .75rem 1rem;
        }
        [data-testid="stSidebarContent"] {
            display: flex;
            flex-direction: column;
        }
        [data-testid="stSidebarUserContent"] {
            display: flex;
            flex: 1 1 auto;
            min-height: 0;
            padding-bottom: 0 !important;
        }
        [data-testid="stSidebarUserContent"] > div:first-child {
            display: flex;
            flex: 1 1 auto;
            flex-direction: column;
        }
        [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {
            flex: 1 1 auto;
        }
        [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"]
        > [data-testid="stElementContainer"]:last-child {
            margin-top: auto;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
            color: #FFFFFF;
        }
        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 12px;
            margin: 0 0 1.35rem;
        }
        .brand-mark {
            display: grid;
            width: 31px;
            height: 31px;
            place-items: center;
            border-radius: 8px;
            color: #FFFFFF;
            background: var(--accent-blue);
            font-size: 17px;
            font-weight: 800;
        }
        .brand-name {
            color: #FFFFFF;
            font-size: 17px;
            font-weight: 800;
            letter-spacing: .045em;
        }
        .brand-caption {
            margin-top: 2px;
            color: var(--sidebar-text-secondary);
            font-size: 12px;
        }
        .nav-caption {
            margin: 0 0 .5rem .75rem;
            color: var(--sidebar-text-secondary);
            font-size: 12px;
            font-weight: 500;
            letter-spacing: .04em;
            text-transform: uppercase;
        }
        div[data-testid="stSegmentedControl"] {
            width: fit-content;
            max-width: 100%;
            padding: 4px;
            border: 1px solid var(--border);
            border-radius: 10px;
            background: #FFFFFF;
        }
        div[data-testid="stSegmentedControl"] button {
            min-height: 36px;
            border-radius: 7px;
            font-weight: 600;
        }
        .sidebar-footer {
            padding-top: 1.2rem;
            padding-bottom: .75rem;
            border-top: 1px solid rgba(255,255,255,.13);
            color: var(--sidebar-text-secondary);
            font-size: 12px;
            line-height: 1.6;
        }

        .block-container {
            max-width: 1440px;
            padding: 0 32px 18px !important;
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 0 !important;
        }
        .topline {
            display: flex;
            align-items: center;
            justify-content: space-between;
            min-height: 64px;
            margin: 0 -32px 26px;
            padding: 0 32px;
            border-bottom: 1px solid #E8EDF2;
            background: #FFFFFF;
        }
        .breadcrumb {
            display: flex;
            align-items: center;
            gap: 20px;
            color: var(--secondary-text);
            font-size: 13px;
        }
        .breadcrumb strong {
            color: var(--primary-navy);
            font-weight: 700;
        }
        .topline-chip {
            padding: 8px 14px;
            border-radius: 999px;
            color: var(--primary-navy);
            background: var(--light-blue);
            font-size: 12px;
            font-weight: 600;
        }
        .page-kicker {
            margin: 0 0 9px;
            color: var(--primary-navy);
            font-size: 12px;
            font-weight: 600;
            letter-spacing: .04em;
            text-transform: uppercase;
        }
        .page-title {
            margin: 0;
            color: var(--deep-navy);
            font-size: clamp(22px, 1.9vw, 26px) !important;
            font-weight: 800;
            letter-spacing: -.035em;
            line-height: 1.25;
        }
        .page-subtitle {
            margin: 6px 0 15px;
            color: var(--secondary-text);
            font-size: 13px;
        }
        .dashboard-heading-row {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            margin-bottom: 15px;
        }
        .heading-actions {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 18px;
        }
        .section-heading {
            margin: 0;
            color: var(--deep-navy);
            font-size: 18px;
            font-weight: 700;
            letter-spacing: -.02em;
        }
        .section-caption {
            margin: 4px 0 0;
            color: var(--secondary-text);
            font-size: 12px;
        }
        .metric-card {
            min-height: 112px;
            padding: 13px 16px;
            border: 1px solid var(--border);
            border-top: 3px solid var(--metric-accent);
            border-radius: 12px;
            background: var(--card);
            box-shadow: 0 3px 10px rgba(15,42,71,.05);
        }
        .metric-heading {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .metric-label {
            color: var(--text-secondary);
            font-size: 13px;
            font-weight: 600;
        }
        .metric-icon {
            display: inline-grid;
            width: 26px;
            height: 26px;
            flex: 0 0 26px;
            place-items: center;
            border-radius: 8px;
            color: var(--metric-accent);
            background: color-mix(in srgb, var(--metric-accent) 11%, white);
            font-size: 15px;
            font-weight: 700;
        }
        .metric-value {
            margin-top: 2px;
            color: var(--text-primary);
            font-size: 30px;
            font-weight: 800;
            letter-spacing: -.035em;
            line-height: 1.05;
        }
        .metric-note {
            margin-top: 2px;
            color: var(--secondary-text);
            font-size: 13px;
        }
        .metric-dot {
            display: none;
        }
        .panel {
            min-height: 190px;
            padding: 15px 20px 10px;
            border: 1px solid var(--border);
            border-radius: 12px;
            background: var(--card);
            box-shadow: 0 3px 10px rgba(15,42,71,.05);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--border);
            border-radius: 12px;
            background: var(--card);
            box-shadow: 0 3px 10px rgba(15,42,71,.05);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            padding: 14px 20px 10px;
        }
        .panel-header {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            margin-bottom: 6px;
        }
        .sentiment-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 6px 11px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
        }
        .positive-pill { color: #146747; background: var(--positive-soft); }
        .negative-pill { color: #A83232; background: var(--negative-soft); }
        .neutral-pill { color: #76570F; background: var(--neutral-soft); }
        .sentiment-icon {
            display: inline-block;
            min-width: 1em;
            font-size: 1.05em;
            font-weight: 700;
            line-height: 1;
            text-align: center;
        }
        .result-card {
            margin: 12px 0 16px;
            padding: 16px;
            border: 1px solid var(--border);
            border-radius: 10px;
            background: #FFFFFF;
        }
        .result-caption {
            color: var(--secondary-text);
            font-size: 12px;
            font-weight: 700;
            letter-spacing: .07em;
            text-transform: uppercase;
        }
        .result-confidence {
            margin-top: 7px;
            color: var(--main-text);
            font-size: 25px;
            font-weight: 800;
        }
        .empty-result {
            display: flex;
            min-height: 260px;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 15px;
            text-align: center;
        }
        .empty-result-mark {
            display: grid;
            width: 68px;
            height: 68px;
            margin-bottom: 18px;
            place-items: center;
            border-radius: 50%;
            color: var(--accent-blue);
            background: var(--light-blue);
            font-size: 25px;
            font-weight: 700;
        }
        .empty-result-title {
            color: var(--main-text);
            font-size: 20px;
            font-weight: 700;
        }
        .empty-result-copy {
            max-width: 370px;
            margin-top: 10px;
            color: var(--secondary-text);
            font-size: 14px;
            line-height: 1.6;
        }
        .panel-stepper {
            display: flex;
            width: min(430px, 90%);
            justify-content: space-between;
            margin-top: 26px;
            padding-top: 18px;
            border-top: 1px solid var(--border);
            color: var(--secondary-text);
            font-size: 12px;
        }
        .panel-step {
            text-align: center;
        }
        .step-index {
            display: grid;
            width: 24px;
            height: 24px;
            margin: 0 auto 8px;
            place-items: center;
            border-radius: 50%;
            color: var(--primary-navy);
            background: var(--light-blue);
            font-size: 10px;
            font-weight: 700;
        }
        .analysis-label {
            margin: 0 0 16px;
            color: var(--primary-navy);
            font-size: 12px;
            font-weight: 600;
            letter-spacing: .04em;
            text-transform: uppercase;
        }
        .analysis-panel-title {
            margin: 0;
            color: var(--deep-navy);
            font-size: 20px;
            font-weight: 700;
        }
        .analysis-panel-caption {
            margin: 6px 0 10px;
            color: var(--secondary-text);
            font-size: 14px;
        }
        .input-meta {
            display: flex;
            justify-content: space-between;
            margin: 7px 0 1px;
            color: var(--secondary-text);
            font-size: 12px;
        }
        .input-help {
            margin: 3px 0 10px;
            color: var(--secondary-text);
            font-size: 12px;
        }
        .analysis-divider {
            height: 1px;
            margin: 19px 0;
            background: var(--border);
        }
        .recent-row {
            display: grid;
            grid-template-columns: minmax(0, 1fr) 118px 150px;
            align-items: center;
            min-height: 34px;
            gap: 12px;
            padding: 4px 2px;
            border-bottom: 1px solid #E8EDF2;
            color: var(--primary-navy);
            font-size: 13px;
        }
        .recent-row:last-child {
            border-bottom: 0;
        }
        .recent-row > span:first-child {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .recent-header {
            min-height: 27px;
            color: var(--text-secondary);
            background: #F4F7FA;
            font-size: 12px;
            font-weight: 600;
        }
        .recent-row .sentiment-pill {
            min-width: 90px;
            padding: 5px 12px;
            text-align: center;
        }
        .session-filter-caption {
            margin-top: 4px;
            color: var(--secondary-text);
            font-size: 12px;
            line-height: 1.5;
        }
        .result-card {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 15px 0 22px;
            padding: 16px 20px;
            border: 0;
            border-radius: 12px;
        }
        .positive-result { color: #146747; background: var(--positive-soft); }
        .negative-result { color: #A83232; background: var(--negative-soft); }
        .neutral-result { color: #76570F; background: var(--neutral-soft); }
        .result-card .result-caption {
            color: inherit;
            font-size: 12px;
            font-weight: 500;
            letter-spacing: 0;
            text-transform: none;
        }
        .result-category {
            margin-top: 5px;
            font-size: 30px;
            font-weight: 700;
            letter-spacing: -.025em;
        }
        .result-confidence {
            margin: 0;
            font-size: 34px;
            line-height: 1;
        }
        .confidence-caption {
            margin-top: 6px;
            font-size: 13px;
            text-align: right;
        }
        .probability-heading {
            margin: 0 0 12px;
            color: var(--deep-navy);
            font-size: 16px;
            font-weight: 700;
        }
        .probability-row {
            margin: 10px 0;
        }
        .probability-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 4px;
            color: var(--deep-navy);
            font-size: 13px;
        }
        .probability-track {
            height: 7px;
            overflow: hidden;
            border-radius: 999px;
            background: #EAF0F5;
        }
        .probability-fill {
            height: 100%;
            border-radius: inherit;
        }
        .submitted-review {
            margin-top: 17px;
            padding: 13px 15px;
            border-radius: 9px;
            background: #F4F7FA;
            color: var(--primary-navy);
            font-size: 13px;
            line-height: 1.55;
        }
        .status-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
        }
        .status-chip {
            padding: 7px 14px;
            border-radius: 999px;
            background: var(--light-blue);
            color: var(--primary-navy);
            font-size: 12px;
        }
        .status-awaiting {
            color: var(--text-secondary);
            background: #EFF2F6;
        }
        .notice-strip {
            margin-top: 12px;
            padding: 9px 13px;
            border-radius: 7px;
            color: var(--primary-navy);
            background: var(--light-blue);
            font-size: 12px;
        }
        .app-footer {
            display: flex;
            justify-content: space-between;
            margin-top: 12px;
            color: var(--secondary-text);
            font-size: 12px;
        }
        .stButton > button {
            min-height: 40px;
            border: 1px solid var(--border);
            border-radius: 8px;
            color: var(--primary-navy);
            background: var(--card);
            font-size: 13px;
            font-weight: 700;
            transition: background-color 150ms ease, border-color 150ms ease,
                        color 150ms ease;
        }
        .stButton > button:hover {
            border-color: var(--accent-blue);
            color: var(--primary-navy);
        }
        .stButton > button[kind="primary"] {
            border-color: var(--accent);
            color: #FFFFFF;
            background: var(--accent);
        }
        .stButton > button[kind="primary"]:hover {
            border-color: #2169C8;
            background: #2169C8;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] > button {
            min-height: 44px;
            justify-content: flex-start;
            padding: .65rem .75rem;
            border: 1px solid transparent;
            border-left: 3px solid transparent;
            border-radius: 8px;
            color: var(--sidebar-text-secondary);
            background: transparent;
            text-align: left;
            font-size: 13px;
            font-weight: 600;
            box-shadow: none;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] > button > div {
            width: 100%;
            justify-content: flex-start !important;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] > button > div > span {
            justify-content: flex-start !important;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
            border-color: transparent;
            border-left-color: var(--accent);
            color: #FFFFFF;
            background: #173A5D;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="secondary"]:hover {
            border-color: transparent;
            color: #FFFFFF;
            background: #173A5D;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"]:hover {
            border-color: transparent;
            border-left-color: var(--accent);
            color: #FFFFFF;
            background: #1B4268;
        }
        div[data-testid="stTextArea"] textarea {
            min-height: 136px;
            border-color: var(--border);
            border-radius: 9px;
            color: var(--main-text);
            background: var(--card);
            font-size: 14px;
            line-height: 1.6;
        }
        div[data-testid="stTextArea"] textarea:focus {
            border-color: var(--accent-blue);
            box-shadow: 0 0 0 1px var(--accent-blue);
        }
        div[data-testid="stProgress"] > div > div {
            background: var(--accent-blue);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 9px;
            overflow: hidden;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            min-height: 40px;
            border-color: var(--border);
            border-radius: 8px;
            background: var(--card);
            color: var(--primary-navy);
        }
        @media (max-width: 900px) {
            .block-container { padding: 0 18px 18px !important; }
            .topline { margin-right: -18px; margin-left: -18px; padding: 0 18px; }
            main [data-testid="stHorizontalBlock"]:has(h1.page-title) {
                display: grid;
                grid-template-columns: minmax(0, 1fr);
                gap: 12px;
            }
            main [data-testid="stHorizontalBlock"]:has(h1.page-title)
            > [data-testid="stColumn"] {
                width: auto !important;
                min-width: 0 !important;
                flex: none !important;
            }
            [data-testid="stHorizontalBlock"]:has(.metric-card) {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 12px;
            }
            [data-testid="stHorizontalBlock"]:has(.metric-card) > div {
                width: auto !important;
                min-width: 0 !important;
                flex: none !important;
            }
            main [data-testid="stHorizontalBlock"]:has(.js-plotly-plot) {
                display: grid;
                grid-template-columns: minmax(0, 1fr);
                gap: 16px;
            }
            main [data-testid="stHorizontalBlock"]:has(.js-plotly-plot) > [data-testid="stColumn"] {
                width: auto !important;
                min-width: 0 !important;
                flex: none !important;
            }
        }
        @media (max-width: 600px) {
            .block-container { padding: 0 12px 16px !important; }
            .topline { min-height: 54px; margin-right: -12px; margin-left: -12px; padding: 0 12px; }
            .topline-chip { display: none; }
            [data-testid="stHorizontalBlock"]:has(.metric-card) {
                grid-template-columns: minmax(0, 1fr);
            }
            .recent-row { grid-template-columns: minmax(0, 1fr) 92px; }
            .recent-row > span:last-child { grid-column: 1 / -1; }
            .app-footer { flex-direction: column; gap: 4px; }
        }

        /* Mobile navigation: sticky top bar instead of the sidebar drawer. */
        .st-key-mobile_nav,
        [data-testid="stLayoutWrapper"]:has(> .st-key-mobile_nav) {
            display: none;
        }
        @media (max-width: 768px) {
            [data-testid="stSidebar"],
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="collapsedControl"],
            [data-testid="stExpandSidebarButton"] {
                display: none !important;
            }
            .st-key-mobile_nav,
            [data-testid="stLayoutWrapper"]:has(> .st-key-mobile_nav) {
                display: block;
                position: sticky;
                top: 0;
                z-index: 1000;
            }
            [data-testid="stLayoutWrapper"]:has(> .st-key-mobile_nav),
            [data-testid="stVerticalBlock"] > .st-key-mobile_nav {
                width: calc(100% + 36px);
                max-width: none;
                margin-top: -1rem;
                margin-right: -18px;
                margin-left: -18px;
            }
            .st-key-mobile_nav {
                box-sizing: border-box;
                padding: 8px 18px;
                background: var(--deep-navy);
                border-bottom: 1px solid rgba(255,255,255,.10);
                box-shadow: 0 2px 10px rgba(15, 42, 71, .18);
            }
            [data-testid="stLayoutWrapper"] > .st-key-mobile_nav {
                width: 100%;
                margin: 0;
            }
            .st-key-mobile_nav {
                display: flex;
                flex-direction: column;
                gap: 6px;
            }
            .st-key-mobile_nav > [data-testid="stElementContainer"],
            .st-key-mobile_nav > [data-testid="stElementContainer"] [data-testid="stMarkdown"],
            .st-key-mobile_nav [data-testid="stMarkdownContainer"] {
                height: auto !important;
                min-height: 28px;
                flex: 0 0 auto;
            }
            .st-key-mobile_nav [data-testid="stHorizontalBlock"] {
                flex-direction: row !important;
                flex-wrap: nowrap !important;
                align-items: center;
                gap: 8px;
            }
            .st-key-mobile_nav [data-testid="stColumn"] {
                width: auto !important;
                min-width: 0 !important;
                flex: 1 1 0 !important;
            }
            .mnav-brand {
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 9px;
                white-space: nowrap;
            }
            .mnav-brand .brand-mark {
                flex: 0 0 auto;
                width: 28px;
                height: 28px;
            }
            .mnav-brand .brand-mark img { width: 28px; height: 28px; }
            .mnav-brand .brand-name {
                font-size: 15px;
                letter-spacing: .02em;
            }
            .st-key-mobile_nav [data-testid="stMarkdownContainer"] p {
                margin: 0;
            }
            .st-key-mobile_nav [data-testid="stButton"] > button {
                min-height: 38px;
                padding: .35rem .4rem;
                justify-content: center;
                border: 1px solid transparent;
                border-bottom: 2px solid transparent;
                border-radius: 8px;
                color: var(--sidebar-text-secondary);
                background: transparent;
                font-size: 12px;
                font-weight: 600;
                box-shadow: none;
            }
            .st-key-mobile_nav [data-testid="stButton"] > button > div {
                justify-content: center !important;
                gap: 4px;
            }
            .st-key-mobile_nav [data-testid="stButton"] > button[kind="primary"] {
                border-bottom-color: var(--accent);
                color: #FFFFFF;
                background: #173A5D;
            }
            .st-key-mobile_nav [data-testid="stButton"] > button[kind="secondary"]:hover {
                color: #FFFFFF;
                background: #173A5D;
            }
        }
        @media (max-width: 600px) {
            [data-testid="stLayoutWrapper"]:has(> .st-key-mobile_nav),
            [data-testid="stVerticalBlock"] > .st-key-mobile_nav {
                width: calc(100% + 24px);
                margin-right: -12px;
                margin-left: -12px;
            }
            .st-key-mobile_nav {
                padding-right: 12px;
                padding-left: 12px;
            }
            [data-testid="stLayoutWrapper"] > .st-key-mobile_nav {
                width: 100%;
                margin: 0;
            }
        }

        /* ---------- Motion: scroll reveal, shimmer, press feedback ---------- */
        @keyframes mbg-reveal {
            from { opacity: 0; transform: translateY(22px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes mbg-shimmer {
            0%   { transform: translateX(-120%) skewX(-18deg); }
            60%, 100% { transform: translateX(260%) skewX(-18deg); }
        }
        @keyframes mbg-grow {
            from { transform: scaleX(0); }
            to   { transform: scaleX(1); }
        }
        @keyframes mbg-pop {
            0%   { opacity: 0; transform: translateY(14px) scale(.97); }
            100% { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes mbg-spin { from { rotate: 0deg; } to { rotate: 360deg; } }

        /* Top-level blocks of the page fade/slide in. Newer browsers tie it to
           scrolling; others get a short staggered entrance on load. */
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]
            > [data-testid="stElementContainer"],
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]
            > [data-testid="stLayoutWrapper"]:not(:has(> .st-key-mobile_nav)) {
            animation: mbg-reveal .6s cubic-bezier(.22,.8,.3,1) both;
        }
        @supports (animation-timeline: view()) {
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]
                > [data-testid="stElementContainer"],
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]
                > [data-testid="stLayoutWrapper"]:not(:has(> .st-key-mobile_nav)) {
                animation: mbg-reveal linear both;
                animation-timeline: view();
                animation-range: entry 0% entry 40%;
            }
        }

        .result-card { animation: mbg-pop .55s cubic-bezier(.22,.8,.3,1) both; }
        .probability-fill {
            transform-origin: left center;
            animation: mbg-grow .9s cubic-bezier(.22,.8,.3,1) .15s both;
        }

        /* Shimmer sweep on primary action buttons (not the navigation). */
        [data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"],
        [data-testid="stMain"] [data-testid="stFormSubmitButton"] > button[kind="primary"] {
            position: relative;
            overflow: hidden;
            transition: transform .15s ease, box-shadow .2s ease, filter .2s ease;
        }
        [data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"]::after,
        [data-testid="stMain"] [data-testid="stFormSubmitButton"] > button[kind="primary"]::after {
            content: "";
            position: absolute;
            top: 0; bottom: 0; left: 0;
            width: 38%;
            pointer-events: none;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,.38), transparent);
            transform: translateX(-120%) skewX(-18deg);
            animation: mbg-shimmer 3.4s ease-in-out 1s infinite;
        }
        [data-testid="stMain"] [data-testid="stButton"] > button:active,
        [data-testid="stMain"] [data-testid="stFormSubmitButton"] > button:active {
            transform: scale(.97);
        }
        .st-key-mobile_nav [data-testid="stButton"] > button::after { display: none !important; animation: none !important; }
        .st-key-mobile_nav [data-testid="stButton"] > button { transition: background .2s ease, transform .15s ease, color .2s ease; }
        .st-key-mobile_nav [data-testid="stButton"] > button:active { transform: scale(.96); }
        @media (hover: hover) {
            .result-card, .metric-card, .chart-card, .panel {
                transition: transform .2s ease, box-shadow .2s ease;
            }
            .metric-card:hover, .chart-card:hover { transform: translateY(-2px); box-shadow: 0 8px 22px rgba(15,42,71,.10); }
        }

        /* Pull-to-refresh: hidden trigger button and the pull indicator. */
        .st-key-pull_refresh,
        [data-testid="stElementContainer"]:has(> .st-key-pull_refresh),
        [data-testid="stLayoutWrapper"]:has(> .st-key-pull_refresh) {
            position: absolute !important;
            left: -9999px !important;
            width: 1px !important;
            height: 1px !important;
            overflow: hidden !important;
            opacity: 0 !important;
        }
        [data-testid="stMain"] { overscroll-behavior-y: contain; }
        #mbg-ptr {
            position: fixed; left: 50%; top: 0; z-index: 2000;
            width: 38px; height: 38px; margin-left: -19px;
            display: flex; align-items: center; justify-content: center;
            border-radius: 50%; background: #FFFFFF; color: #0F2A47;
            box-shadow: 0 4px 14px rgba(15,42,71,.28);
            transform: translateY(-60px); opacity: 0;
            pointer-events: none; font: 700 22px/1 sans-serif;
        }
        #mbg-ptr.loading { animation: mbg-spin .8s linear infinite; }

        /* ---------- Visual polish: consistent accent, softer cards, tidier controls ---------- */
        :root {
            --radius-sm: 10px;
            --radius-md: 14px;
            --shadow-card: 0 1px 2px rgba(15,42,71,.04), 0 6px 18px rgba(15,42,71,.06);
            --shadow-hover: 0 2px 4px rgba(15,42,71,.06), 0 12px 28px rgba(15,42,71,.10);
        }
        /* Segmented control: brand blue instead of Streamlit's default red. */
        div[data-testid="stButtonGroup"] [role="radiogroup"] {
            gap: 4px;
            padding: 4px;
            border: 1px solid var(--border);
            border-radius: 12px;
            background: #EEF2F7;
            width: fit-content;
            max-width: 100%;
        }
        div[data-testid="stButtonGroup"] button[role="radio"] {
            min-height: 38px;
            padding: 0 18px;
            border: 0 !important;
            border-radius: 9px;
            color: var(--text-secondary);
            background: transparent;
            font-size: 13px;
            font-weight: 600;
            box-shadow: none;
            transition: background .2s ease, color .2s ease, box-shadow .2s ease;
        }
        div[data-testid="stButtonGroup"] button[role="radio"]:hover { color: var(--primary-navy); }
        div[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] {
            color: #FFFFFF;
            background: var(--accent);
            box-shadow: 0 2px 8px rgba(47,128,237,.35);
        }
        div[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] * { color: #FFFFFF !important; }

        /* Cards: rounder, softer shadow. */
        .metric-card, .panel, .result-card,
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: var(--radius-md);
            box-shadow: var(--shadow-card);
        }
        @media (hover: hover) {
            .metric-card:hover, .panel:hover { box-shadow: var(--shadow-hover); }
        }

        /* Buttons and inputs share one radius, height and focus ring. */
        .stButton > button,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-testid="stTextArea"] textarea {
            border-radius: var(--radius-sm);
        }
        .stButton > button { min-height: 42px; letter-spacing: .01em; }
        .stButton > button[kind="primary"] { box-shadow: 0 4px 12px rgba(47,128,237,.28); }
        .stButton > button[kind="primary"]:hover { box-shadow: 0 6px 16px rgba(47,128,237,.38); }
        .stButton > button[kind="secondary"]:hover {
            background: var(--accent-soft);
            border-color: var(--accent);
        }
        div[data-testid="stTextArea"] textarea:focus,
        div[data-testid="stSelectbox"] div[data-baseweb="select"]:focus-within > div {
            border-color: var(--accent);
            box-shadow: 0 0 0 3px rgba(47,128,237,.18);
        }

        /* Notices: calmer tone. */
        div[data-testid="stAlert"] {
            border: 1px solid transparent;
            border-radius: var(--radius-sm);
        }

        /* Sidebar: clearer active item and a visible collapse control. */
        [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(90deg, rgba(47,128,237,.28), rgba(47,128,237,.10));
            border-left-color: var(--accent);
        }
        [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stSidebar"] [data-testid="stSidebarHeader"] button {
            color: #FFFFFF !important;
            opacity: .85;
        }

        [data-testid="stSidebar"] .stButton > button,
        .st-key-mobile_nav .stButton > button { box-shadow: none !important; }

        /* Table header and tidy scrollbars. */
        [data-testid="stMain"] ::-webkit-scrollbar { width: 8px; height: 8px; }
        [data-testid="stMain"] ::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 8px; }
        .topline { box-shadow: 0 1px 0 rgba(15,42,71,.04), 0 4px 14px rgba(15,42,71,.04); }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation: none !important;
                transition: none !important;
                animation-timeline: auto !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_labeled_reviews(
    old_csv_path: str,
    new_csv_path: str,
) -> pd.DataFrame:
    def read_source(csv_path: str, separator: str) -> pd.DataFrame:
        last_error = None
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                source = pd.read_csv(
                    csv_path,
                    sep=separator,
                    encoding=encoding,
                    low_memory=False,
                )
                source.columns = source.columns.astype(str).str.strip()
                return source
            except UnicodeDecodeError as exc:
                last_error = exc
        raise UnicodeError(f"Could not decode dataset: {csv_path}") from last_error

    old_reviews = read_source(old_csv_path, ";")
    new_reviews = read_source(new_csv_path, ",")
    required_columns = {"full_text", "sentimen"}
    for source_name, source in (
        ("old", old_reviews),
        ("new", new_reviews),
    ):
        missing_columns = required_columns.difference(source.columns)
        if missing_columns:
            raise ValueError(
                f"The {source_name} dataset is missing required columns: "
                f"{', '.join(sorted(missing_columns))}. "
                f"Available columns: {', '.join(source.columns)}"
            )

    if "created_at" not in old_reviews.columns:
        raise ValueError("The old dataset is missing the required created_at column.")
    if "tanggal" not in new_reviews.columns:
        raise ValueError("The new labels dataset is missing the required tanggal column.")

    old_reviews = old_reviews[["full_text", "sentimen", "created_at"]].copy()
    new_reviews = new_reviews[["full_text", "sentimen", "tanggal"]].rename(
        columns={"tanggal": "created_at"}
    )
    for source in (old_reviews, new_reviews):
        source["full_text"] = source["full_text"].fillna("").astype(str).str.strip()
        source["sentimen"] = (
            source["sentimen"].fillna("").astype(str).str.strip().str.lower()
        )
        invalid_labels = sorted(set(source["sentimen"]) - set(SENTIMENTS))
        if invalid_labels:
            raise ValueError(f"Dataset contains invalid sentiment labels: {invalid_labels}")

    def normalize_for_matching(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        return re.sub(r"\s+", " ", text).strip().lower()

    def clean_for_deduplication(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"https?://\S+|www\.\S+", " <URL> ", text)
        text = re.sub(r"@[A-Za-z0-9_]+", " <MENTION> ", text)
        text = re.sub(r"#([A-Za-z0-9_]+)", r"\1", text)
        text = re.sub(r"<MENTION>|<URL>", lambda match: match.group(0), text)
        text = re.sub(r"[\t\r\n]+", " ", text)
        return re.sub(r" {2,}", " ", text).strip()

    old_reviews["_match_text"] = old_reviews["full_text"].map(normalize_for_matching)
    new_reviews["_match_text"] = new_reviews["full_text"].map(normalize_for_matching)
    new_label_counts = new_reviews.groupby("_match_text")["sentimen"].nunique()
    conflicting_new_labels = new_label_counts[new_label_counts > 1]
    if not conflicting_new_labels.empty:
        raise ValueError(
            "The new labels dataset assigns conflicting sentiments to duplicate text."
        )

    preferred_new_labels = (
        new_reviews.drop_duplicates("_match_text")
        .set_index("_match_text")["sentimen"]
    )
    old_conflicts = (
        old_reviews["_match_text"].isin(preferred_new_labels.index)
        & old_reviews["sentimen"].ne(old_reviews["_match_text"].map(preferred_new_labels))
    )
    reviews = pd.concat(
        [old_reviews.loc[~old_conflicts], new_reviews],
        ignore_index=True,
    ).drop_duplicates("_match_text", keep="first")

    reviews["_clean_text"] = reviews["full_text"].map(clean_for_deduplication)
    reviews = reviews.loc[reviews["_clean_text"].ne("")]
    reviews = reviews.drop_duplicates("_clean_text", keep="first").copy()
    reviews["_created_at"] = pd.to_datetime(
        reviews["created_at"],
        errors="coerce",
        utc=True,
        format="mixed",
    ).dt.tz_convert(None)

    return reviews.drop(
        columns=["created_at", "_match_text", "_clean_text"]
    ).reset_index(drop=True)


@st.cache_resource(show_spinner="Loading the local IndoBERT model...")
def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"Model folder was not found: {MODEL_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    try:
        id2label = {
            int(index): str(label).strip().lower()
            for index, label in model.config.id2label.items()
        }
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("The model's id2label configuration is invalid.") from exc

    if id2label != EXPECTED_ID2LABEL:
        raise ValueError(
            "The model label mapping does not match the expected mapping. "
            f"Expected {EXPECTED_ID2LABEL}; found {id2label}."
        )

    model.to(torch.device("cpu"))
    model.eval()
    return tokenizer, model, id2label


def predict_sentiment(text: str) -> dict:
    import torch

    tokenizer, model, id2label = load_model()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    if probabilities.numel() != len(SENTIMENTS):
        raise ValueError(
            "The model returned an unexpected number of sentiment probabilities: "
            f"{probabilities.numel()}."
        )

    scores = {
        id2label[index]: float(probabilities[index].item())
        for index in range(len(id2label))
    }
    predicted_id = int(torch.argmax(probabilities).item())
    return {
        "sentimen": id2label[predicted_id],
        "probabilities": scores,
    }


def format_count(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def sentiment_label_html(sentiment: str) -> str:
    symbol = escape(SENTIMENT_SYMBOLS[sentiment])
    label = escape(DISPLAY_LABELS[sentiment])
    return (
        '<span class="sentiment-label">'
        f'<span class="sentiment-icon" aria-hidden="true">{symbol}</span>'
        f"<span>{label}</span></span>"
    )


def sentiment_label_text(sentiment: str) -> str:
    return f"{SENTIMENT_SYMBOLS[sentiment]} {DISPLAY_LABELS[sentiment]}"


def render_metric_card(
    title: str,
    value: int,
    note: str,
    accent: str,
) -> None:
    icon = {
        "Positive": SENTIMENT_SYMBOLS["positif"],
        "Positive Posts": SENTIMENT_SYMBOLS["positif"],
        "Negative": SENTIMENT_SYMBOLS["negatif"],
        "Negative Posts": SENTIMENT_SYMBOLS["negatif"],
        "Neutral": SENTIMENT_SYMBOLS["netral"],
        "Neutral Posts": SENTIMENT_SYMBOLS["netral"],
    }.get(title, "▤")
    st.markdown(
        f"""
        <div class="metric-card" style="--metric-accent:{escape(accent)}">
          <div class="metric-heading">
            <span class="metric-icon" aria-hidden="true">{icon}</span>
            <span class="metric-label">{escape(title)}</span>
          </div>
          <div class="metric-value">{format_count(value)}</div>
          <div class="metric-note">
            {escape(note)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_topline(page_name: str) -> None:
    st.markdown(
        f"""
        <div class="topline">
          <div class="breadcrumb">
            <span>MBG Insight</span>
            <span style="color:#A8B5C3">/</span>
            <strong>{escape(page_name)}</strong>
          </div>
          <div class="topline-chip">Sentiment Analysis · MBG</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def go_to_analysis() -> None:
    st.session_state["page_nav"] = "Sentiment Analysis"


def set_active_page(page_name: str) -> None:
    st.session_state["page_nav"] = page_name


def render_footer() -> None:
    st.markdown(
        """
        <div class="app-footer">
          <span>MBG Insight — Sentiment Analysis Platform</span>
          <span>Statistics from the labeled post dataset</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sentiment_counts(reviews: pd.DataFrame) -> dict:
    counts = reviews["sentimen"].value_counts()
    return {sentiment: int(counts.get(sentiment, 0)) for sentiment in SENTIMENTS}


def daily_sentiment_trend(reviews: pd.DataFrame) -> pd.DataFrame:
    if "_created_at" not in reviews.columns:
        return pd.DataFrame(columns=["positif", "negatif", "netral"])

    valid = reviews.dropna(subset=["_created_at"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["positif", "negatif", "netral"])

    valid["_date"] = valid["_created_at"].dt.floor("D")
    daily = valid.groupby(["_date", "sentimen"]).size().unstack(fill_value=0)
    for sentiment in ("positif", "negatif", "netral"):
        if sentiment not in daily.columns:
            daily[sentiment] = 0
    return daily[["positif", "negatif", "netral"]].sort_index()


SLANG_MAP = {
    "yg": "yang", "spy": "supaya", "spt": "seperti", "sk": "suka",
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "tak": "tidak",
    "tdk": "tidak", "ndak": "tidak", "ngga": "tidak", "nggak": "tidak",
    "dgn": "dengan", "dg": "dengan", "utk": "untuk", "utuk": "untuk",
    "krn": "karena", "krna": "karena", "karna": "karena",
    "pd": "pada", "ttg": "tentang", "klo": "kalau", "kalo": "kalau",
    "sdh": "sudah", "udh": "sudah", "udah": "sudah",
    "blm": "belum", "lg": "lagi", "jg": "juga",
    "bgt": "sangat", "banget": "sangat", "aja": "saja", "aj": "saja",
    "msh": "masih", "msih": "masih", "ny": "nya", "mrk": "mereka",
    "kt": "kita", "tp": "tapi",
}

KEYWORD_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "sebagai", "dalam", "oleh", "atau", "akan", "telah", "sudah",
    "juga", "serta", "karena", "jika", "kalau", "agar", "supaya", "bahwa",
    "saat", "ketika", "seperti", "bagi", "terhadap", "melalui", "secara",
    "dapat", "bisa", "ada", "para", "nya", "pun", "lah", "kah", "ia", "dia",
    "mereka", "kami", "kita", "saya", "aku", "kamu", "anda", "tersebut",
    "hingga", "sampai", "sementara", "sedangkan", "namun", "tetapi", "tapi",
    "jadi", "menjadi", "buat", "antara", "tentang", "soal", "masih", "lagi",
    "hanya", "saja", "harus", "perlu", "bahkan", "maupun", "sehingga", "kini",
    "baru", "lebih", "paling", "sangat", "cukup", "semua", "seluruh", "setiap",
    "beberapa", "banyak", "satu", "dua", "tiga", "lain", "lainnya", "sendiri",
    "masing", "setelah", "sebelum", "tahun", "hari", "bulan", "minggu", "orang",
    "anak", "tidak", "bukan", "belum", "jangan", "tanpa", "tetap", "terus",
    "mbg", "makan", "bergizi", "gratis", "program", "makanbergizigratis",
    "rt", "amp", "via", "com", "http", "https",
}


def extract_top_keywords(
    reviews: pd.DataFrame,
    sentiment: str,
    mode: str = "Unigram + Bigram",
    top_n: int = 10,
) -> list[tuple[str, int]]:
    subset = reviews.loc[reviews["sentimen"] == sentiment, "full_text"]
    counts: Counter[str] = Counter()

    for raw in subset:
        text = unescape(str(raw))
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"#(\w+)", r"\1", text)
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        tokens = [SLANG_MAP.get(word, word) for word in text.split()]
        tokens = [word for word in tokens if len(word) >= 3 and word not in KEYWORD_STOPWORDS]

        if mode in ("Unigram + Bigram", "Unigram only"):
            counts.update(tokens)
        if mode in ("Unigram + Bigram", "Bigram only"):
            bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
            counts.update(bigrams)

    return counts.most_common(top_n)


def render_dashboard(reviews: pd.DataFrame) -> None:
    render_topline("Dashboard")
    overview_column, controls_column = st.columns([1.7, 1], vertical_alignment="bottom")
    with overview_column:
        st.markdown(
            """
            <div class="page-kicker">Overview</div>
            <h1 class="page-title">Public Sentiment Overview</h1>
            <p class="page-subtitle">
              Public opinion on Indonesia's Free Nutritious Meal program.
            </p>
            """,
            unsafe_allow_html=True,
        )
    with controls_column:
        filter_column, action_column = st.columns([1, 1], gap="small")
        with filter_column:
            period = st.selectbox(
                "Date range",
                ("All time", "Last 30 days", "Last 90 days"),
                label_visibility="collapsed",
                key="dashboard_period",
            )
        with action_column:
            st.button(
                "Analyze a Post  →",
                type="primary",
                width="stretch",
                on_click=go_to_analysis,
            )

    filtered_reviews = reviews
    if period != "All time" and reviews["_created_at"].notna().any():
        days = 30 if period == "Last 30 days" else 90
        latest_date = reviews["_created_at"].max()
        filtered_reviews = reviews.loc[
            reviews["_created_at"].ge(latest_date - pd.Timedelta(days=days))
        ].copy()

    total = len(filtered_reviews)
    counts = sentiment_counts(filtered_reviews)
    percentages = {
        sentiment: (count / total * 100 if total else 0.0)
        for sentiment, count in counts.items()
    }

    metric_columns = st.columns(4, gap="small")
    with metric_columns[0]:
        render_metric_card("Total Posts", total, "Valid labeled posts", ACCENT_COLOR)
    with metric_columns[1]:
        render_metric_card(
            "Positive Posts",
            counts["positif"],
            f'{percentages["positif"]:.1f}% of valid posts',
            COLORS["positif"],
        )
    with metric_columns[2]:
        render_metric_card(
            "Negative Posts",
            counts["negatif"],
            f'{percentages["negatif"]:.1f}% of valid posts',
            COLORS["negatif"],
        )
    with metric_columns[3]:
        render_metric_card(
            "Neutral Posts",
            counts["netral"],
            f'{percentages["netral"]:.1f}% of valid posts',
            COLORS["netral"],
        )

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    chart_columns = st.columns([0.95, 1.35], gap="small")
    chart_order = ("positif", "negatif", "netral")
    labels = [
        f"{SENTIMENT_SYMBOLS[sentiment]} {DISPLAY_LABELS[sentiment]}"
        for sentiment in chart_order
    ]
    values = [counts[sentiment] for sentiment in chart_order]
    colors = [COLORS[sentiment] for sentiment in chart_order]

    with chart_columns[0]:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-header">
                  <div>
                    <div class="section-heading">Sentiment distribution</div>
                    <div class="section-caption">Share of valid labeled posts</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            donut = go.Figure(
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.70,
                    sort=False,
                    direction="clockwise",
                    marker={"colors": colors, "line": {"color": "#FFFFFF", "width": 3}},
                    textinfo="none",
                    hovertemplate="%{label}: %{value} posts (%{percent})<extra></extra>",
                )
            )
            donut.add_annotation(
                x=0.5,
                y=0.46,
                text=f"<b>{format_count(total)}</b><br><span style='font-size:12px'>posts</span>",
                showarrow=False,
                font={"size": 22, "color": "#1A2433"},
            )
            donut.update_layout(
                height=230,
                margin={"l": 0, "r": 0, "t": 34, "b": 0},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "size": 12},
                showlegend=True,
                legend={
                    "orientation": "h",
                    "xanchor": "center",
                    "x": 0.5,
                    "yanchor": "bottom",
                    "y": 1.12,
                    "font": {"size": 12, "color": "#5B6B80"},
                },
            )
            st.plotly_chart(donut, width="stretch", config={"displayModeBar": False})

    with chart_columns[1]:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-header">
                  <div>
                    <div class="section-heading">Daily sentiment trend</div>
                    <div class="section-caption">Number of labeled posts per day</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            daily = daily_sentiment_trend(filtered_reviews)
            if daily.empty:
                st.info("Date information is not available for the daily trend.")
            else:
                trend = go.Figure()
                daily_totals = daily.sum(axis=1).replace(0, 1)
                daily_percentages = daily.div(daily_totals, axis=0) * 100
                for sentiment in chart_order:
                    trend.add_trace(
                        go.Scatter(
                            x=daily.index,
                            y=daily[sentiment],
                            customdata=daily_percentages[sentiment],
                            name=f"{SENTIMENT_SYMBOLS[sentiment]} {DISPLAY_LABELS[sentiment]}",
                            mode="lines",
                            line={
                                "color": COLORS[sentiment],
                                "width": 2.2,
                                "shape": "spline",
                            },
                            hovertemplate=(
                                f"<b>{DISPLAY_LABELS[sentiment]}</b><br>"
                                "%{x|%d %b %Y}<br>"
                                "%{y} posts · %{customdata:.1f}% of daily posts"
                                "<extra></extra>"
                            ),
                        )
                    )
                trend.update_layout(
                    height=190,
                    margin={"l": 6, "r": 12, "t": 8, "b": 4},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "size": 12},
                    hovermode="x unified",
                    legend={
                        "orientation": "h",
                        "yanchor": "bottom",
                        "y": 1.02,
                        "xanchor": "right",
                        "x": 1,
                        "font": {"size": 12, "color": "#5B6B80"},
                    },
                    xaxis={
                        "showgrid": False,
                        "tickfont": {"color": "#5B6B80", "size": 12},
                        "tickformat": "%d %b",
                    },
                    yaxis={
                        "showgrid": True,
                        "gridcolor": "#E9EEF4",
                        "zeroline": False,
                        "tickfont": {"color": "#5B6B80", "size": 12},
                        "nticks": 5,
                    },
                )
                st.plotly_chart(trend, width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        kw_header_col, kw_mode_col = st.columns([2.2, 0.8], vertical_alignment="center")
        with kw_header_col:
            st.markdown(
                """
                <div class="panel-header" style="margin-bottom:10px">
                  <div>
                    <div class="section-heading">Top keywords by sentiment</div>
                    <div class="section-caption">
                      Most frequent words &amp; phrases explaining each sentiment category
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kw_mode_col:
            kw_mode = st.selectbox(
                "Keyword type",
                ("Unigram + Bigram", "Unigram only", "Bigram only"),
                label_visibility="collapsed",
                key="dashboard_kw_mode",
            )

        kw_cols = st.columns(3, gap="small")
        for col, sentiment in zip(kw_cols, chart_order):
            with col:
                st.markdown(
                    f"""
                    <div style="display:flex;align-items:center;gap:7px;margin:4px 0 6px;
                                color:#1A2433;font-size:13px;font-weight:700">
                      <span style="width:8px;height:8px;border-radius:50%;
                                   background:{COLORS[sentiment]}"></span>
                      <span>{sentiment_label_html(sentiment)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                top_terms = extract_top_keywords(
                    filtered_reviews,
                    sentiment=sentiment,
                    mode=kw_mode,
                    top_n=10,
                )
                if not top_terms:
                    st.info("Not enough words to display.")
                else:
                    terms = [item[0] for item in reversed(top_terms)]
                    freqs = [item[1] for item in reversed(top_terms)]
                    max_freq = max(freqs, default=1)
                    kw_fig = go.Figure(
                        go.Bar(
                            x=freqs,
                            y=terms,
                            orientation="h",
                            marker={"color": COLORS[sentiment]},
                            text=freqs,
                            textposition="outside",
                            textfont={"size": 12, "color": "#5B6B80"},
                            hovertemplate="<b>%{y}</b>: %{x}x<extra></extra>",
                        )
                    )
                    kw_fig.update_layout(
                        height=250,
                        margin={"l": 4, "r": 26, "t": 4, "b": 4},
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "size": 12},
                        xaxis={
                            "showgrid": True,
                            "gridcolor": "#E9EEF4",
                            "zeroline": False,
                            "tickfont": {"color": "#5B6B80", "size": 12},
                            "range": [0, max_freq * 1.18],
                            "nticks": 4,
                        },
                        yaxis={
                            "showgrid": False,
                            "tickfont": {"color": "#1A2433", "size": 12},
                        },
                        showlegend=False,
                    )
                    st.plotly_chart(kw_fig, width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            """
            <div style="display:flex;align-items:center;justify-content:space-between;
                        margin-bottom:13px">
              <div>
                <div class="section-heading">Recent posts</div>
                <div class="section-caption">Latest labeled posts from the dataset</div>
              </div>
              <span class="topline-chip">Labeled dataset</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        recent = filtered_reviews.sort_values(
            "_created_at",
            ascending=False,
            na_position="last",
            kind="stable",
        ).head(4)
        if recent.empty:
            st.info("There are no valid posts to display.")
        else:
            header = """
            <div class="recent-row recent-header">
              <span>POST TEXT</span><span>DATE</span><span>SENTIMENT</span>
            </div>
            """
            rows = []
            pill_classes = {
                "positif": "positive-pill",
                "negatif": "negative-pill",
                "netral": "neutral-pill",
            }
            for _, row in recent.iterrows():
                sentiment = row["sentimen"]
                review_text = " ".join(str(row["full_text"]).split())
                review = escape(review_text, quote=True)
                short_review = escape(review_text[:86])
                if len(review_text) > 86:
                    short_review += "…"
                date_text = (
                    row["_created_at"].strftime("%d %b %Y")
                    if pd.notna(row["_created_at"])
                    else "—"
                )
                rows.append(
                    f"""
                    <div class="recent-row">
                      <span title="{review}">{short_review}</span>
                      <span>{date_text}</span>
                      <span><b class="sentiment-pill {pill_classes[sentiment]}">
                        {sentiment_label_html(sentiment)}
                      </b></span>
                    </div>
                    """
                )
            st.markdown(
                header.strip() + "".join(row.strip() for row in rows),
                unsafe_allow_html=True,
            )
    render_dashboard_analysis_history()
    render_footer()


EXAMPLE_TEXTS = {
    "Positive": (
        "Program MBG sangat membantu siswa dalam mendapatkan makanan bergizi di sekolah."
    ),
    "Negative": (
        "Porsi makanan terlalu sedikit dan distribusinya sering terlambat."
    ),
    "Neutral": (
        "Program MBG dilaksanakan di sekolah setiap hari Senin hingga Jumat."
    ),
}


def set_example(text: str) -> None:
    st.session_state["analysis_text"] = text
    st.session_state.pop("analysis_result", None)


def clear_analysis() -> None:
    st.session_state["analysis_text"] = ""
    st.session_state.pop("analysis_result", None)


CONTRASTIVE_PATTERN = re.compile(
    r"\b(tapi|tetapi|namun|sayangnya|padahal|meski|meskipun|walau|walaupun)\b",
    re.IGNORECASE,
)


def detect_mixed_sentiment(text: str, scores: dict) -> tuple[bool, str]:
    match = CONTRASTIVE_PATTERN.search(str(text))
    sorted_probs = sorted(scores.values(), reverse=True)
    top_conf = sorted_probs[0] if sorted_probs else 0.0
    margin = (sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) >= 2 else 1.0

    reasons = []
    if match:
        reasons.append(f"kata perlawanan '{match.group(0).lower()}'")
    if top_conf < 0.65 or margin < 0.25:
        reasons.append("probabilitas antar kelas berdekatan")

    if reasons:
        return True, "Potensi sentimen campuran (" + " & ".join(reasons) + ")"
    return False, "-"


def render_sentiment_result(result: dict) -> None:
    sentiment = result["sentimen"]
    panel_class = {
        "positif": "positive-result",
        "negatif": "negative-result",
        "netral": "neutral-result",
    }[sentiment]
    scores = result["probabilities"]
    confidence = max(scores.values())
    status_column, export_column = st.columns([1, 1], vertical_alignment="center")
    with status_column:
        st.markdown(
            """
            <div class="analysis-label">02 / Sentiment result</div>
            """,
            unsafe_allow_html=True,
        )
    export_row = pd.DataFrame(
        [
            {
                "timestamp": result["timestamp"],
                "text": result["text"],
                "sentimen": sentiment,
                "probabilitas_negatif": scores["negatif"],
                "probabilitas_netral": scores["netral"],
                "probabilitas_positif": scores["positif"],
            }
        ]
    )
    with export_column:
        st.download_button(
            "Export CSV",
            data=export_row.to_csv(index=False).encode("utf-8-sig"),
            file_name="mbg_sentiment_analysis.csv",
            mime="text/csv",
            width="stretch",
        )

    is_mixed, _ = detect_mixed_sentiment(result["text"], scores)
    mixed_banner = ""
    if is_mixed:
        mixed_banner = (
            '<div style="margin:-10px 0 16px;padding:9px 13px;border-radius:8px;'
            'background:#FFF8E6;border:1px solid #F2D68A;color:#8A5A00;font-size:12px">'
            "<strong>Note:</strong> Potentially mixed sentiment; contrasting wording "
            "or closely balanced probabilities were detected."
            '</div>'
        )

    st.markdown(
        f"""
        <div class="result-card {panel_class}">
          <div>
            <div class="result-caption">Predicted sentiment</div>
            <div class="result-category">{sentiment_label_html(sentiment)}</div>
          </div>
          <div>
            <div class="result-confidence">{confidence * 100:.1f}%</div>
            <div class="confidence-caption">confidence</div>
          </div>
        </div>
        {mixed_banner}
        <div class="probability-heading">Probability breakdown</div>
        """,
        unsafe_allow_html=True,
    )
    for label in ("positif", "negatif", "netral"):
        percent = scores[label] * 100
        st.markdown(
            f"""
            <div class="probability-row">
              <div class="probability-label">
                <span>{sentiment_label_html(label)}</span><span>{percent:.1f}%</span>
              </div>
              <div class="probability-track">
                <div class="probability-fill"
                     style="width:{percent:.4f}%;background:{COLORS[label]}"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;
                    margin-top:17px">
          <span class="analysis-label" style="margin:0">Analyzed post</span>
          <span class="status-chip">IndoBERT · CPU</span>
        </div>
        <div class="submitted-review">“{escape(result["text"])}”</div>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        "Analyze another post  →",
        key="analyze_another",
        type="primary",
        width="stretch",
        on_click=clear_analysis,
    )


def history_frame(records: list[dict] | None = None) -> pd.DataFrame:
    history = (
        st.session_state.get("analysis_history", [])
        if records is None
        else records
    )
    columns = [
        "Timestamp",
        "Source",
        "Sentiment",
        "Confidence",
        "Text",
        "Mixed sentiment note",
        "Negative probability",
        "Neutral probability",
        "Positive probability",
    ]
    rows = []
    for item in history:
        scores = item["probabilities"]
        rows.append(
            {
                "Timestamp": item["timestamp"],
                "Source": {
                    "Single review": "Single post",
                    "Batch CSV": "Batch CSV",
                }.get(item.get("source", "Single review"), "Single post"),
                "Sentiment": DISPLAY_LABELS[item["sentimen"]],
                "Confidence": item.get("confidence", max(scores.values())),
                "Text": item["text"],
                "Mixed sentiment note": (
                    "-"
                    if item.get("mixed_note", "-") == "-"
                    else "Potentially mixed sentiment"
                ),
                "Negative probability": scores["negatif"],
                "Neutral probability": scores["netral"],
                "Positive probability": scores["positif"],
            }
        )
    return pd.DataFrame(rows, columns=columns)


def append_analysis_history(records: list[dict]) -> int:
    history = list(records) + list(st.session_state.get("analysis_history", []))
    omitted = max(0, len(history) - MAX_SESSION_HISTORY)
    st.session_state["analysis_history"] = history[:MAX_SESSION_HISTORY]
    return omitted


def clear_session_history() -> None:
    st.session_state["analysis_history"] = []
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("batch_result_df", None)


def filter_analysis_history(
    history: pd.DataFrame,
    query: str = "",
    sentiment: str = "All",
    source: str = "All",
    hidden_terms: str = "",
) -> pd.DataFrame:
    filtered = history.copy()
    if query.strip():
        query_text = query.strip().casefold()
        filtered = filtered.loc[
            filtered["Text"].fillna("").astype(str).map(
                lambda text: query_text in text.casefold()
            )
        ]
    if sentiment != "All":
        filtered = filtered.loc[filtered["Sentiment"] == sentiment]
    if source != "All":
        filtered = filtered.loc[filtered["Source"] == source]

    terms = [term.strip() for term in hidden_terms.split(",") if term.strip()]
    if terms:
        patterns = [
            re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            for term in terms
        ]
        matches_hidden_term = filtered["Text"].fillna("").astype(str).map(
            lambda text: any(pattern.search(text) for pattern in patterns)
        )
        filtered = filtered.loc[~matches_hidden_term]
    return filtered


def render_dashboard_analysis_history() -> None:
    shared = False
    database_configured = False
    try:
        store = configured_supabase_store()
        if store is None:
            history = history_frame()
        else:
            database_configured = True
            history = history_frame(store.fetch_recent_analyses())
            shared = True
    except (ValueError, SupabaseRequestError) as error:
        st.error(f"Could not load the shared analysis dashboard: {error}")
        history = history_frame()

    with st.container(border=True):
        header_column, action_column = st.columns(
            [1.8, 1],
            vertical_alignment="center",
        )
        with header_column:
            st.markdown(
                f"""
                <div class="section-heading">
                  {"Public analysis history" if shared else "Your predictions this session"}
                </div>
                <div class="section-caption">
                  {"Recent analyses shared by all visitors, separate from labeled dataset statistics."
                    if shared else "IndoBERT predictions, separate from labeled dataset statistics."}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with action_column:
            st.markdown(
                '<div style="text-align:right"><span class="topline-chip">'
                f'{"SHARED" if shared else "SESSION ONLY"}</span></div>',
                unsafe_allow_html=True,
            )

        if history.empty:
            if not database_configured:
                st.warning(
                    "Supabase is not configured. Add the project URL and anon key "
                    "to save analyses across sessions."
                )
            st.info(
                "No public analyses have been saved yet."
                if shared
                else (
                    "Your predictions will appear here."
                    if not database_configured
                    else "No session predictions are available to show."
                )
            )
            st.button(
                "Analyze a post  →",
                key="session_history_analyze",
                type="primary",
                on_click=go_to_analysis,
            )
            return

        counts = history["Sentiment"].value_counts()
        metric_columns = st.columns(4, gap="small")
        metrics = (
            (
                "Shared analyses" if shared else "Session analyses",
                len(history),
                "Recent public predictions" if shared else "Predictions in this session",
                ACCENT_COLOR,
            ),
            ("Positive", int(counts.get("Positive", 0)), "Model predictions", COLORS["positif"]),
            ("Negative", int(counts.get("Negative", 0)), "Model predictions", COLORS["negatif"]),
            ("Neutral", int(counts.get("Neutral", 0)), "Model predictions", COLORS["netral"]),
        )
        for column, (title, value, note, accent) in zip(metric_columns, metrics):
            with column:
                render_metric_card(title, value, note, accent)

        with st.expander("Filter your analyses", expanded=True):
            query_column, sentiment_column, source_column = st.columns(
                [1.5, 1, 1],
                gap="small",
            )
            with query_column:
                query = st.text_input(
                    "Search post text",
                    placeholder="Search a word or phrase",
                    key="dashboard_history_search",
                    type="search",
                )
            with sentiment_column:
                sentiment = st.selectbox(
                    "Sentiment",
                    ("All", "Positive", "Negative", "Neutral"),
                    key="dashboard_history_sentiment",
                )
            with source_column:
                source = st.selectbox(
                    "Analysis source",
                    ("All", "Single post", "Batch CSV"),
                    key="dashboard_history_source",
                )
            hidden_terms = st.text_input(
                "Hide posts containing these words or phrases",
                placeholder="Enter words or phrases, separated by commas",
                key="dashboard_history_hidden_terms",
            )
            st.markdown(
                '<div class="session-filter-caption">'
                "These terms only filter this list; predictions and dataset statistics "
                "remain unchanged."
                "</div>",
                unsafe_allow_html=True,
            )

        filtered = filter_analysis_history(
            history,
            query=query,
            sentiment=sentiment,
            source=source,
            hidden_terms=hidden_terms,
        )
        history_scope = "shared" if shared else "session"
        st.caption(
            f"Showing {len(filtered):,} of {len(history):,} recent {history_scope} "
            "predictions."
        )
        if filtered.empty:
            st.info("No predictions match these filters.")
        else:
            display_filtered = filtered.copy()
            display_filtered["Sentiment"] = display_filtered["Sentiment"].map(
                lambda label: DISPLAY_LABELS_WITH_ICONS.get(label, label)
            )
            st.dataframe(
                display_filtered,
                hide_index=True,
                width="stretch",
                height=min(360, 42 + len(filtered) * 38),
                column_config={
                    "Timestamp": st.column_config.TextColumn("Timestamp", width="small"),
                    "Source": st.column_config.TextColumn("Source", width="small"),
                    "Sentiment": st.column_config.TextColumn("Sentiment", width="small"),
                    "Confidence": st.column_config.NumberColumn(
                        "Confidence",
                        format="percent",
                    ),
                    "Text": st.column_config.TextColumn("Post text", width="large"),
                    "Mixed sentiment note": st.column_config.TextColumn(
                        "Sentiment note",
                        width="medium",
                    ),
                    "Negative probability": st.column_config.NumberColumn(
                        "Negative",
                        format="percent",
                    ),
                    "Neutral probability": st.column_config.NumberColumn(
                        "Neutral",
                        format="percent",
                    ),
                    "Positive probability": st.column_config.NumberColumn(
                        "Positive",
                        format="percent",
                    ),
                },
            )

        action_columns = st.columns([1, 1, 3], gap="small")
        with action_columns[0]:
            st.download_button(
                "Download filtered CSV",
                data=filtered.to_csv(index=False).encode("utf-8-sig"),
                file_name=(
                    "mbg_public_analysis_history.csv"
                    if shared
                    else "mbg_session_analysis_history.csv"
                ),
                mime="text/csv",
                disabled=filtered.empty,
                width="stretch",
            )
        if not shared:
            with action_columns[1]:
                st.button(
                    "Clear session history",
                    key="clear_dashboard_history",
                    on_click=clear_session_history,
                    width="stretch",
                )


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    raw_bytes = uploaded_file.getvalue()
    last_error = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(
                io.BytesIO(raw_bytes),
                sep=None,
                engine="python",
                encoding=encoding,
            )
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not read the CSV file: {last_error}")


def predict_sentiment_batch(
    texts: list[str],
    batch_size: int = 16,
    progress_bar=None,
) -> list[dict]:
    import torch

    tokenizer, model, id2label = load_model()
    results: list[dict] = []
    total = len(texts)

    for start in range(0, total, batch_size):
        chunk = texts[start : start + batch_size]
        inputs = tokenizer(
            chunk,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        )
        with torch.no_grad():
            outputs = model(**inputs)
            probs_batch = torch.softmax(outputs.logits, dim=1)

        for text_item, probs in zip(chunk, probs_batch):
            scores = {
                id2label[idx]: float(probs[idx].item())
                for idx in range(len(id2label))
            }
            pred_id = int(torch.argmax(probs).item())
            _, mixed_reason = detect_mixed_sentiment(text_item, scores)
            results.append(
                {
                    "sentimen": id2label[pred_id],
                    "confidence": max(scores.values()),
                    "catatan": mixed_reason,
                    "prob_negatif": scores["negatif"],
                    "prob_netral": scores["netral"],
                    "prob_positif": scores["positif"],
                }
            )

        if progress_bar is not None:
            progress_bar.progress(min((start + len(chunk)) / total, 1.0))

    return results


def render_batch_analysis() -> None:
    with st.container(border=True):
        st.markdown(
            """
            <div class="analysis-label">01 / Batch CSV upload</div>
            <div class="analysis-panel-title">Analyze multiple posts at once</div>
            <div class="analysis-panel-caption">
              Upload a CSV file (comma- or semicolon-separated), choose the post text column,
              and run IndoBERT sentiment classification in batch.
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload CSV file",
            type=["csv"],
            label_visibility="collapsed",
            key="batch_csv_uploader",
        )

        if uploaded_file is None:
            st.info("Upload a `.csv` file with a post text column to begin batch analysis.")
            return

        try:
            df_upload = read_uploaded_csv(uploaded_file)
        except ValueError as err:
            st.error(str(err))
            return

        if df_upload.empty:
            st.warning("The CSV file is empty.")
            return

        columns = df_upload.columns.tolist()
        default_col = next(
            (c for c in columns if str(c).strip().lower() in ("full_text", "text", "ulasan", "review")),
            columns[0],
        )

        col_select, col_btn = st.columns([1.4, 1], vertical_alignment="bottom")
        with col_select:
            text_col = st.selectbox(
                "Choose the post text column",
                options=columns,
                index=columns.index(default_col),
                key="batch_text_column",
            )
        with col_btn:
            run_batch = st.button(
                "Run batch analysis  →",
                type="primary",
                width="stretch",
                key="run_batch_btn",
            )

        valid_mask = df_upload[text_col].fillna("").astype(str).str.strip().ne("")
        valid_count = int(valid_mask.sum())
        st.caption(
            f"Found **{len(df_upload):,}** rows ({valid_count:,} valid text posts in `{text_col}`)."
        )
        if valid_count > 200:
            st.warning(
                "This file contains more than 200 rows. CPU analysis may take a few minutes."
            )

        if run_batch:
            if valid_count == 0:
                st.warning("No valid post text was found in the selected column.")
            else:
                df_valid = df_upload.loc[valid_mask].copy().reset_index(drop=True)
                texts = df_valid[text_col].astype(str).str.strip().tolist()
                progress = st.progress(0.0, text="Analyzing posts in batch...")
                preds = predict_sentiment_batch(texts, batch_size=16, progress_bar=progress)
                progress.empty()

                pred_df = pd.DataFrame(preds)
                result_df = pd.concat([df_valid, pred_df], axis=1)
                st.session_state["batch_result_df"] = result_df
                st.session_state["batch_text_col"] = text_col
                batch_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                history_records = []
                for text_item, prediction in zip(texts, preds):
                    scores = {
                        "negatif": prediction["prob_negatif"],
                        "netral": prediction["prob_netral"],
                        "positif": prediction["prob_positif"],
                    }
                    history_records.append(
                        {
                            "timestamp": batch_timestamp,
                            "text": text_item,
                            "sentimen": prediction["sentimen"],
                            "probabilities": scores,
                            "confidence": prediction["confidence"],
                            "mixed_note": prediction["catatan"],
                            "source": "Batch CSV",
                        }
                    )
                omitted = append_analysis_history(history_records)
                persist_analysis_records(history_records)
                if omitted:
                    st.info(
                        f"Session history keeps the {MAX_SESSION_HISTORY} most recent "
                        "predictions. The batch CSV still includes every row."
                    )

    result_df = st.session_state.get("batch_result_df")
    if result_df is not None and not result_df.empty:
        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
        total = len(result_df)
        counts = sentiment_counts(result_df)
        percentages = {
            s: (counts[s] / total * 100 if total else 0.0) for s in SENTIMENTS
        }

        m_cols = st.columns(4, gap="small")
        with m_cols[0]:
            render_metric_card("Total Analyzed", total, "Batch predictions", ACCENT_COLOR)
        with m_cols[1]:
            render_metric_card(
                "Positive",
                counts["positif"],
                f'{percentages["positif"]:.1f}% of batch',
                COLORS["positif"],
            )
        with m_cols[2]:
            render_metric_card(
                "Negative",
                counts["negatif"],
                f'{percentages["negatif"]:.1f}% of batch',
                COLORS["negatif"],
            )
        with m_cols[3]:
            render_metric_card(
                "Neutral",
                counts["netral"],
                f'{percentages["netral"]:.1f}% of batch',
                COLORS["netral"],
            )

        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            h_col, dl_col = st.columns([1.8, 1], vertical_alignment="center")
            with h_col:
                st.markdown(
                    """
                    <div class="section-heading">Batch prediction results</div>
                    <div class="section-caption">
                      Preview of labeled posts ready to export
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with dl_col:
                st.download_button(
                    "Download results CSV",
                    data=result_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="mbg_batch_sentiment_results.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )

            mixed_count = (
                int((result_df["catatan"] != "-").sum())
                if "catatan" in result_df.columns
                else 0
            )
            if mixed_count > 0:
                st.caption(
                    f"**{mixed_count}** posts may contain mixed sentiment (see the note column)."
                )

            display_df = result_df.copy()
            display_df["sentimen"] = display_df["sentimen"].map(
                lambda sentiment: sentiment_label_text(sentiment)
            )
            display_df["catatan"] = display_df["catatan"].map(
                lambda note: "-" if note == "-" else "Potentially mixed sentiment"
            )
            st.dataframe(
                display_df,
                hide_index=True,
                width="stretch",
                height=min(420, 48 + len(result_df) * 35),
                column_config={
                    "sentimen": st.column_config.TextColumn("Sentiment"),
                    "confidence": st.column_config.NumberColumn("Confidence", format="percent"),
                    "catatan": st.column_config.TextColumn("Sentiment note"),
                    "prob_negatif": st.column_config.NumberColumn("Negative probability", format="percent"),
                    "prob_netral": st.column_config.NumberColumn("Neutral probability", format="percent"),
                    "prob_positif": st.column_config.NumberColumn("Positive probability", format="percent"),
                },
            )


def render_analysis_page() -> None:
    render_topline("Sentiment Analysis")
    st.markdown(
        """
        <div class="page-kicker">Text classification</div>
        <h1 class="page-title">Every post has a story.</h1>
        <p class="page-subtitle">
          Analyze a post and understand the sentiment behind it.
        </p>
        """,
        unsafe_allow_html=True,
    )

    analysis_mode = st.segmented_control(
        "Analysis mode",
        options=("Single Post", "Batch Upload (CSV)"),
        default="Single Post",
        selection_mode="single",
        label_visibility="collapsed",
        key="analysis_mode",
    )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.info(
        "When Supabase is configured, analyzed text and predictions are saved and "
        "shown to all dashboard visitors. Do not submit sensitive information. "
        "Predictions may not capture the full context."
    )

    if analysis_mode == "Batch Upload (CSV)":
        render_batch_analysis()
        render_footer()
        return

    left_column, right_column = st.columns([1, 1], gap="small")
    with left_column:
        with st.container(border=True):
            st.markdown(
                """
                    <div class="analysis-label">01 / Post input</div>
                <div class="analysis-panel-title">What would you like to analyze?</div>
                    <div class="analysis-panel-caption">Enter one post about the MBG program.</div>
                """,
                unsafe_allow_html=True,
            )
            text = st.text_area(
                "Post text",
                placeholder=(
                    "Example: Program MBG sangat membantu siswa dalam mendapatkan "
                    "makanan bergizi di sekolah..."
                ),
                height=136,
                max_chars=5000,
                label_visibility="collapsed",
                key="analysis_text",
            )
            char_count = len(text.strip())
            st.markdown(
                f"""
                <div class="input-meta">
                  <span>Post text</span>
                  <span>{char_count:,} / 5,000 characters</span>
                </div>
                <div class="input-help">
                  Enter 10–5,000 characters. Spaces-only text is not accepted.
                </div>
                """,
                unsafe_allow_html=True,
            )
            clear_column, analyze_column = st.columns([0.75, 2.25], gap="small")
            with clear_column:
                st.button(
                    "Clear",
                    on_click=clear_analysis,
                    width="stretch",
                )
            with analyze_column:
                analyze_clicked = st.button(
                    "Analyze sentiment  →",
                    type="primary",
                    width="stretch",
                )

            st.markdown(
                """
                <div class="analysis-divider"></div>
                <div class="analysis-panel-title" style="font-size:15px">
                  Or try a sample post
                </div>
                <div class="analysis-panel-caption" style="font-size:12px">
                  Select one to fill the input.
                </div>
                """,
                unsafe_allow_html=True,
            )
            example_columns = st.columns(3, gap="small")
            for column, (label, example) in zip(example_columns, EXAMPLE_TEXTS.items()):
                with column:
                    st.button(
                        f"{label}  ↗",
                        key=f"example_{label}",
                        on_click=set_example,
                        args=(example,),
                        width="stretch",
                    )

        if analyze_clicked:
            if len(text.strip()) < 10:
                st.warning("Enter a post with at least 10 characters.")
            else:
                with st.spinner("Analyzing the post with IndoBERT..."):
                    prediction = predict_sentiment(text.strip())
                result = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "text": text.strip(),
                    **prediction,
                }
                _, mixed_note = detect_mixed_sentiment(
                    result["text"],
                    result["probabilities"],
                )
                result["source"] = "Single review"
                result["confidence"] = max(result["probabilities"].values())
                result["mixed_note"] = mixed_note
                st.session_state["analysis_result"] = result
                append_analysis_history([result])
                persist_analysis_records([result])

    with right_column:
        result = st.session_state.get("analysis_result")
        with st.container(border=True):
            if result:
                render_sentiment_result(result)
            else:
                st.markdown(
                    """
                    <div class="status-row">
                      <div class="analysis-label" style="margin:0">
                        02 / Sentiment result
                      </div>
                      <span class="status-chip status-awaiting">Awaiting post</span>
                    </div>
                    <div class="empty-result">
                      <div class="empty-result-mark">
                        <svg width="32" height="32" viewBox="0 0 32 32" fill="none"
                             aria-hidden="true">
                          <path d="M7 24.5 4 27V9a4 4 0 0 1 4-4h16a4 4 0 0 1 4 4v11a4 4 0 0 1-4 4H7Z"
                                stroke="#2F80ED" stroke-width="1.7" stroke-linejoin="round"/>
                          <path d="M10 12h12M10 17h8" stroke="#2F80ED"
                                stroke-width="1.7" stroke-linecap="round"/>
                        </svg>
                      </div>
                      <div class="empty-result-title">A little text. A clearer picture.</div>
                      <div class="empty-result-copy">
                        Add a post on the left, then analyze it to see the sentiment,
                        confidence, and probability breakdown.
                      </div>
                      <div class="panel-stepper">
                        <div class="panel-step"><div class="step-index">1</div>Add a post</div>
                        <div class="panel-step"><div class="step-index">2</div>Run analysis</div>
                        <div class="panel-step"><div class="step-index">3</div>Explore results</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown(
        """
        <div class="section-heading" style="margin-top:24px">Session analysis history</div>
        <div class="section-caption">
          Predictions from this session only; separate from the labeled dataset.
        </div>
        """,
        unsafe_allow_html=True,
    )
    history = history_frame()
    if history.empty:
        st.info("There are no predictions in this session yet.")
    else:
        display_history = history.copy()
        display_history["Sentiment"] = display_history["Sentiment"].map(
            lambda label: DISPLAY_LABELS_WITH_ICONS.get(label, label)
        )
        st.dataframe(
            display_history,
            hide_index=True,
            width="stretch",
            height=min(300, 42 + len(history) * 38),
            column_config={
                "Text": st.column_config.TextColumn("Text", width="large"),
                "Source": st.column_config.TextColumn("Source", width="small"),
                "Confidence": st.column_config.NumberColumn(
                    "Confidence",
                    format="percent",
                ),
                "Negative probability": st.column_config.NumberColumn(
                    "Negative probability",
                    format="percent",
                ),
                "Neutral probability": st.column_config.NumberColumn(
                    "Neutral probability",
                    format="percent",
                ),
                "Positive probability": st.column_config.NumberColumn(
                    "Positive probability",
                    format="percent",
                ),
            },
        )
        st.download_button(
            "Download session history",
            data=history.to_csv(index=False).encode("utf-8-sig"),
            file_name="mbg_session_analysis_history.csv",
            mime="text/csv",
        )
    render_footer()


def clear_data_caches() -> None:
    """Pull-to-refresh callback: drop cached data but keep the model and session."""
    st.cache_data.clear()


_PTR_JS = """
(function () {
  var host;
  try { host = window.parent && window.parent.document ? window.parent : window; }
  catch (e) { host = window; }
  var doc = host.document;
  if (host.__mbgPtr) { return; }
  host.__mbgPtr = true;
  var touch = ("ontouchstart" in host) || host.navigator.maxTouchPoints > 0;
  if (!touch) { return; }

  var ind = doc.createElement("div");
  ind.id = "mbg-ptr";
  ind.textContent = "\u21BB";
  doc.body.appendChild(ind);

  var THRESHOLD = 80, startY = 0, dist = 0, pulling = false, busy = false;

  function scroller() { return doc.querySelector('[data-testid="stMain"]'); }
  function navHeight() {
    var n = doc.querySelector(".st-key-mobile_nav");
    return n ? n.getBoundingClientRect().height : 0;
  }
  function place(d, spin) {
    var y = Math.min(d, 130) * 0.7 - 50 + navHeight();
    ind.style.transition = "none";
    ind.style.opacity = Math.min(d / 50, 1);
    ind.style.transform = "translateY(" + y + "px) rotate(" + (d * 3) + "deg)";
    if (spin) { ind.classList.add("loading"); } else { ind.classList.remove("loading"); }
  }
  function hide() {
    ind.style.transition = "transform .25s ease, opacity .25s ease";
    ind.style.opacity = 0;
    ind.style.transform = "translateY(-60px)";
    ind.classList.remove("loading");
  }

  doc.addEventListener("touchstart", function (e) {
    var sc = scroller();
    if (busy || !sc || sc.scrollTop > 0 || host.innerWidth > 768) { pulling = false; return; }
    if (e.target.closest && e.target.closest('[data-testid="stSidebar"], textarea, input, iframe, .js-plotly-plot')) { pulling = false; return; }
    startY = e.touches[0].clientY; dist = 0; pulling = true;
  }, { passive: true });

  doc.addEventListener("touchmove", function (e) {
    if (!pulling) { return; }
    var sc = scroller();
    var dy = e.touches[0].clientY - startY;
    if (!(dy > 0) || (sc && sc.scrollTop > 0)) { dist = 0; hide(); return; }
    dist = dy; place(dist, false);
  }, { passive: true });

  doc.addEventListener("touchend", function () {
    if (!pulling) { return; }
    pulling = false;
    if (dist >= THRESHOLD) {
      var btn = doc.querySelector(".st-key-pull_refresh button");
      if (btn) {
        busy = true; place(THRESHOLD, true); ind.style.transition = "transform .2s ease";
        btn.click();
        host.setTimeout(function () { busy = false; hide(); }, 1400);
        return;
      }
    }
    hide();
  }, { passive: true });
})();
"""


def render_mobile_enhancements() -> None:
    """Hidden refresh trigger and the pull-to-refresh script (touch screens only)."""
    st.button("refresh", key="pull_refresh", on_click=clear_data_caches)
    try:
        st.html(f"<script>{_PTR_JS}</script>", unsafe_allow_javascript=True)
    except TypeError:
        import streamlit.components.v1 as components

        components.html(f"<script>{_PTR_JS}</script>", height=0)



def main() -> None:
    apply_styles()
    st.session_state.setdefault("analysis_history", [])
    st.session_state.setdefault("page_nav", "Dashboard")
    brand_icon = base64.b64encode(BRAND_ICON_PATH.read_bytes()).decode("ascii")

    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand-lockup">
              <div class="brand-mark">
                <img src="data:image/png;base64,{brand_icon}" alt=""
                     width="31" height="31">
              </div>
              <div>
                <div class="brand-name">MBG Insight</div>
                <div class="brand-caption">Sentiment analytics dashboard</div>
              </div>
            </div>
            <div class="nav-caption">Menu</div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Dashboard",
            key="nav_dashboard",
            icon=":material/dashboard:",
            type=(
                "primary"
                if st.session_state["page_nav"] == "Dashboard"
                else "secondary"
            ),
            on_click=set_active_page,
            args=("Dashboard",),
            width="stretch",
        )
        st.button(
            "Sentiment Analysis",
            key="nav_analysis",
            icon=":material/rate_review:",
            type=(
                "primary"
                if st.session_state["page_nav"] == "Sentiment Analysis"
                else "secondary"
            ),
            on_click=set_active_page,
            args=("Sentiment Analysis",),
            width="stretch",
        )
        page = st.session_state["page_nav"]
        st.markdown(
            """
            <div class="sidebar-footer">
              <div class="nav-caption" style="margin-left:0">Free Nutritious Meal</div>
              <div style="font-size:13px;color:#EAF0F6">MBG Program</div>
              Tracking public opinion on the Free Nutritious Meal program.
              <div style="margin-top:24px;font-size:12px;letter-spacing:.02em">
                INDONESIA
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sticky top bar for small screens; hidden by CSS on wide screens, where the
    # sidebar is used instead.
    with st.container(key="mobile_nav"):
        st.markdown(
            f"""
            <div class="mnav-brand">
              <div class="brand-mark">
                <img src="data:image/png;base64,{brand_icon}" alt=""
                     width="28" height="28">
              </div>
              <div class="brand-name">MBG Insight</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        dashboard_column, analysis_column = st.columns(2, gap="small")
        with dashboard_column:
            st.button(
                "Dashboard",
                key="mnav_dashboard",
                icon=":material/dashboard:",
                type="primary" if page == "Dashboard" else "secondary",
                on_click=set_active_page,
                args=("Dashboard",),
                width="stretch",
            )
        with analysis_column:
            st.button(
                "Sentiment Analysis",
                key="mnav_analysis",
                icon=":material/rate_review:",
                type="primary" if page == "Sentiment Analysis" else "secondary",
                on_click=set_active_page,
                args=("Sentiment Analysis",),
                width="stretch",
            )

    render_mobile_enhancements()

    if page == "Dashboard":
        reviews = load_labeled_reviews(
            str(OLD_DATA_PATH),
            str(NEW_LABELS_PATH),
        )
        render_dashboard(reviews)
    else:
        render_analysis_page()


if __name__ == "__main__":
    main()