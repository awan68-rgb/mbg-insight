from collections import Counter
from datetime import datetime
from html import escape, unescape
import io
from pathlib import Path
import re
import unicodedata

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Label_sentimen_transformer.csv"
MODEL_PATH = BASE_DIR / "model_terbaik"

SENTIMENTS = ("negatif", "netral", "positif")
DISPLAY_LABELS = {
    "negatif": "Negatif",
    "netral": "Netral",
    "positif": "Positif",
}
COLORS = {
    "negatif": "#D95353",
    "netral": "#D5A23C",
    "positif": "#26966B",
}
EXPECTED_ID2LABEL = {0: "negatif", 1: "netral", 2: "positif"}
# Match the existing local inference settings in test_model.py.
MAX_LENGTH = 128

st.set_page_config(
    page_title="MBG Insight",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --deep-navy: #10243D;
            --primary-navy: #183654;
            --secondary-blue: #274B70;
            --accent-blue: #3B82C4;
            --background: #F5F7FA;
            --light-blue: #EAF0F6;
            --border: #DFE5EC;
            --main-text: #202B38;
            --secondary-text: #718096;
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
            width: 216px !important;
            min-width: 216px !important;
            background: var(--deep-navy);
            border-right: 1px solid rgba(255,255,255,.08);
        }
        [data-testid="stSidebar"] > div:first-child {
            width: 216px;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding: 1.8rem .75rem 1rem;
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
            margin: 0 0 2.35rem;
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
            color: #A9B9C9;
            font-size: 10px;
        }
        .nav-caption {
            margin: 0 0 1rem .75rem;
            color: #91A4B8;
            font-size: 10px;
            font-weight: 500;
            letter-spacing: .06em;
            text-transform: uppercase;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] > div {
            gap: 4px;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            min-height: 44px;
            padding: .7rem .75rem;
            border-left: 3px solid transparent;
            border-radius: 7px;
            color: #C4D0DC;
            transition: background .15s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            border-left-color: var(--accent-blue);
            color: #FFFFFF;
            background: #183654;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: #183654;
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label p {
            color: inherit;
            font-size: 13px;
            font-weight: 600;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
            width: 0;
            margin: 0;
            overflow: hidden;
            opacity: 0;
        }
        .sidebar-footer {
            position: fixed;
            bottom: 1.1rem;
            width: 188px;
            padding-top: 1.2rem;
            border-top: 1px solid rgba(255,255,255,.13);
            color: #A9B9C9;
            font-size: 10px;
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
            font-size: 10px;
            font-weight: 600;
        }
        .page-kicker {
            margin: 0 0 9px;
            color: var(--primary-navy);
            font-size: 10px;
            font-weight: 600;
            letter-spacing: .07em;
            text-transform: uppercase;
        }
        .page-title {
            margin: 0;
            color: var(--deep-navy);
            font-size: clamp(26px, 2.5vw, 32px);
            font-weight: 800;
            letter-spacing: -.035em;
        }
        .page-subtitle {
            margin: 6px 0 15px;
            color: var(--secondary-text);
            font-size: 14px;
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
            height: 108px;
            padding: 12px 19px;
            border: 1px solid var(--border);
            border-radius: 13px;
            background: #FFFFFF;
            box-shadow: 0 3px 8px rgba(16,36,61,.025);
        }
        .metric-label {
            color: #5D7189;
            font-size: 14px;
            font-weight: 600;
        }
        .metric-value {
            margin-top: 2px;
            color: var(--deep-navy);
            font-size: 34px;
            font-weight: 800;
            letter-spacing: -.035em;
            line-height: 1.05;
        }
        .metric-note {
            margin-top: 2px;
            color: var(--secondary-text);
            font-size: 11px;
        }
        .metric-dot {
            display: none;
        }
        .panel {
            min-height: 190px;
            padding: 15px 20px 10px;
            border: 1px solid var(--border);
            border-radius: 13px;
            background: #FFFFFF;
            box-shadow: 0 3px 8px rgba(16,36,61,.025);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--border);
            border-radius: 13px;
            background: #FFFFFF;
            box-shadow: 0 3px 8px rgba(16,36,61,.025);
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
            display: inline-block;
            padding: 6px 11px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 700;
        }
        .positive-pill { color: #167451; background: #E6F4EE; }
        .negative-pill { color: #B64242; background: #FCEAEA; }
        .neutral-pill { color: #956D13; background: #FBF3DF; }
        .result-card {
            margin: 12px 0 16px;
            padding: 16px;
            border: 1px solid var(--border);
            border-radius: 10px;
            background: #FFFFFF;
        }
        .result-caption {
            color: var(--secondary-text);
            font-size: 10px;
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
            min-height: 430px;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 15px;
            text-align: center;
        }
        .empty-result-mark {
            display: grid;
            width: 80px;
            height: 80px;
            margin-bottom: 24px;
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
            margin-top: 35px;
            padding-top: 22px;
            border-top: 1px solid var(--border);
            color: var(--secondary-text);
            font-size: 11px;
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
            font-size: 10px;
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
            font-size: 11px;
        }
        .input-help {
            margin: 3px 0 10px;
            color: var(--secondary-text);
            font-size: 10px;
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
            color: #64778C;
            background: #F4F7FA;
            font-size: 9px;
            font-weight: 600;
        }
        .recent-row .sentiment-pill {
            min-width: 90px;
            padding: 5px 12px;
            text-align: center;
        }
        .result-card {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 15px 0 22px;
            padding: 16px 20px;
            border: 0;
            border-radius: 10px;
        }
        .positive-result { color: #167451; background: #EAF5EE; }
        .negative-result { color: #B64242; background: #FCEDEE; }
        .neutral-result { color: #956313; background: #FBF3E7; }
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
            font-size: 10px;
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
            font-size: 11px;
        }
        .status-awaiting {
            color: #61758A;
            background: #F4F6F8;
        }
        .notice-strip {
            margin-top: 12px;
            padding: 9px 13px;
            border-radius: 7px;
            color: var(--primary-navy);
            background: var(--light-blue);
            font-size: 11px;
        }
        .app-footer {
            display: flex;
            justify-content: space-between;
            margin-top: 12px;
            color: var(--secondary-text);
            font-size: 10px;
        }
        .stButton > button {
            min-height: 40px;
            border: 1px solid var(--border);
            border-radius: 7px;
            color: var(--primary-navy);
            background: #FFFFFF;
            font-size: 12px;
            font-weight: 700;
        }
        .stButton > button:hover {
            border-color: var(--accent-blue);
            color: var(--primary-navy);
        }
        .stButton > button[kind="primary"] {
            border-color: var(--primary-navy);
            color: #FFFFFF;
            background: var(--primary-navy);
        }
        .stButton > button[kind="primary"]:hover {
            border-color: var(--secondary-blue);
            background: var(--secondary-blue);
        }
        div[data-testid="stTextArea"] textarea {
            min-height: 136px;
            border-color: var(--border);
            border-radius: 9px;
            color: var(--main-text);
            background: #FCFDFE;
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
            background: #FFFFFF;
            color: var(--primary-navy);
        }
        @media (max-width: 900px) {
            .block-container { padding: 0 18px 18px !important; }
            .topline { margin-right: -18px; margin-left: -18px; padding: 0 18px; }
            .heading-actions { display: none; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_labeled_reviews(csv_path: str) -> pd.DataFrame:
    try:
        reviews = pd.read_csv(
            csv_path,
            sep=";",
            encoding="utf-8-sig",
            low_memory=False,
        )
    except UnicodeDecodeError:
        reviews = pd.read_csv(
            csv_path,
            sep=";",
            encoding="cp1252",
            low_memory=False,
        )

    reviews.columns = reviews.columns.astype(str).str.strip()
    required_columns = {"full_text", "sentimen"}
    missing_columns = required_columns.difference(reviews.columns)
    if missing_columns:
        raise ValueError(
            "Kolom wajib tidak ditemukan pada dataset: "
            f"{', '.join(sorted(missing_columns))}. "
            f"Kolom tersedia: {', '.join(reviews.columns)}"
        )

    reviews["full_text"] = reviews["full_text"].fillna("").astype(str).str.strip()
    reviews["sentimen"] = (
        reviews["sentimen"].fillna("").astype(str).str.strip().str.lower()
    )
    valid_rows = reviews["full_text"].ne("") & reviews["sentimen"].isin(SENTIMENTS)
    reviews = reviews.loc[valid_rows].copy()

    if "created_at" in reviews.columns:
        reviews["_created_at"] = pd.to_datetime(
            reviews["created_at"],
            errors="coerce",
            utc=True,
        ).dt.tz_convert(None)
    else:
        reviews["_created_at"] = pd.NaT

    return reviews.reset_index(drop=True)


@st.cache_resource(show_spinner="Memuat model IndoBERT lokal...")
def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"Folder model tidak ditemukan: {MODEL_PATH}")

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
        raise ValueError("Konfigurasi id2label pada model tidak valid.") from exc

    if id2label != EXPECTED_ID2LABEL:
        raise ValueError(
            "Pemetaan label model tidak sesuai. Diharapkan "
            f"{EXPECTED_ID2LABEL}, ditemukan {id2label}."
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
            "Model mengembalikan jumlah probabilitas yang tidak sesuai "
            f"dengan tiga kelas sentimen: {probabilities.numel()}."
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


def render_metric_card(
    title: str,
    value: int,
    note: str,
    accent: str,
) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{escape(title)}</div>
          <div class="metric-value">{format_count(value)}</div>
          <div class="metric-note">
            <span class="metric-dot" style="background:{accent}"></span>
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
          <div class="topline-chip">Research prototype</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def go_to_analysis() -> None:
    st.session_state["page_nav"] = "Sentiment Analysis"


def render_footer() -> None:
    st.markdown(
        """
        <div class="app-footer">
          <span>MBG Insight — Sentiment Analysis Platform</span>
          <span>Statistics from the labeled research dataset</span>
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
            <h1 class="page-title">Your sentiment overview</h1>
            <p class="page-subtitle">
              Explore how people feel about the Makan Bergizi Gratis program.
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
                "Analyze a review  →",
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
        render_metric_card("Total Reviews", total, "Valid labeled reviews", "#3B82C4")
    with metric_columns[1]:
        render_metric_card(
            "Positive Reviews",
            counts["positif"],
            f'{percentages["positif"]:.1f}% of valid reviews',
            COLORS["positif"],
        )
    with metric_columns[2]:
        render_metric_card(
            "Negative Reviews",
            counts["negatif"],
            f'{percentages["negatif"]:.1f}% of valid reviews',
            COLORS["negatif"],
        )
    with metric_columns[3]:
        render_metric_card(
            "Neutral Reviews",
            counts["netral"],
            f'{percentages["netral"]:.1f}% of valid reviews',
            COLORS["netral"],
        )

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    chart_columns = st.columns([0.95, 1.35], gap="small")
    chart_order = ("positif", "negatif", "netral")
    labels = [DISPLAY_LABELS[sentiment] for sentiment in chart_order]
    values = [counts[sentiment] for sentiment in chart_order]
    colors = [COLORS[sentiment] for sentiment in chart_order]

    with chart_columns[0]:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-header">
                  <div>
                    <div class="section-heading">Sentiment distribution</div>
                    <div class="section-caption">Share of valid labeled reviews</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            donut_column, legend_column = st.columns([0.85, 1.15], vertical_alignment="center")
            with donut_column:
                donut = go.Figure(
                    go.Pie(
                        labels=labels,
                        values=values,
                        hole=0.70,
                        sort=False,
                        direction="clockwise",
                        marker={"colors": colors, "line": {"color": "#FFFFFF", "width": 3}},
                        textinfo="none",
                        hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
                    )
                )
                donut.add_annotation(
                    x=0.5,
                    y=0.53,
                    text=f"<b>{format_count(total)}</b><br><span style='font-size:10px'>reviews</span>",
                    showarrow=False,
                    font={"size": 22, "color": "#10243D"},
                )
                donut.update_layout(
                    height=190,
                    margin={"l": 0, "r": 0, "t": 0, "b": 0},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                )
                st.plotly_chart(donut, width="stretch", config={"displayModeBar": False})
            with legend_column:
                for sentiment in chart_order:
                    st.markdown(
                        f"""
                        <div style="display:grid;grid-template-columns:10px 1fr auto;
                                    gap:7px;align-items:center;margin:8px 0;color:#183654;
                                    font-size:12px">
                          <span style="width:8px;height:8px;border-radius:50%;
                                       background:{COLORS[sentiment]}"></span>
                          <span>{DISPLAY_LABELS[sentiment]}<br>
                            <span style="color:#718096;font-size:11px">
                              {format_count(counts[sentiment])} reviews
                            </span>
                          </span>
                          <strong>{percentages[sentiment]:.1f}%</strong>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with chart_columns[1]:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-header">
                  <div>
                    <div class="section-heading">Daily sentiment trend</div>
                    <div class="section-caption">Volume of labeled reviews over time</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            daily = daily_sentiment_trend(filtered_reviews)
            if daily.empty:
                st.info("Data tanggal tidak tersedia untuk menampilkan tren harian.")
            else:
                trend = go.Figure()
                for sentiment in chart_order:
                    trend.add_trace(
                        go.Scatter(
                            x=daily.index,
                            y=daily[sentiment],
                            name=DISPLAY_LABELS[sentiment],
                            mode="lines+markers",
                            line={"color": COLORS[sentiment], "width": 2.2},
                            marker={"size": 4.5, "color": COLORS[sentiment]},
                            hovertemplate=(
                                f"<b>{DISPLAY_LABELS[sentiment]}</b><br>"
                                "%{x|%d %b %Y}: %{y} reviews<extra></extra>"
                            ),
                        )
                    )
                trend.update_layout(
                    height=190,
                    margin={"l": 6, "r": 12, "t": 8, "b": 4},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "size": 10},
                    hovermode="x unified",
                    legend={
                        "orientation": "h",
                        "yanchor": "bottom",
                        "y": 1.02,
                        "xanchor": "right",
                        "x": 1,
                        "font": {"size": 10, "color": "#5D7189"},
                    },
                    xaxis={
                        "showgrid": False,
                        "tickfont": {"color": "#718096", "size": 10},
                        "tickformat": "%d %b",
                    },
                    yaxis={
                        "showgrid": True,
                        "gridcolor": "#EDF1F5",
                        "zeroline": False,
                        "tickfont": {"color": "#718096", "size": 10},
                        "nticks": 5,
                    },
                )
                st.plotly_chart(trend, width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height:2px'></div>", unsafe_allow_html=True)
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
                                color:#10243D;font-size:13px;font-weight:700">
                      <span style="width:8px;height:8px;border-radius:50%;
                                   background:{COLORS[sentiment]}"></span>
                      <span>{DISPLAY_LABELS[sentiment]}</span>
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
                    st.info("Tidak cukup kata untuk ditampilkan.")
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
                            textfont={"size": 10, "color": "#718096"},
                            hovertemplate="<b>%{y}</b>: %{x}x<extra></extra>",
                        )
                    )
                    kw_fig.update_layout(
                        height=250,
                        margin={"l": 4, "r": 26, "t": 4, "b": 4},
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "size": 10},
                        xaxis={
                            "showgrid": True,
                            "gridcolor": "#EDF1F5",
                            "zeroline": False,
                            "tickfont": {"color": "#718096", "size": 9},
                            "range": [0, max_freq * 1.18],
                            "nticks": 4,
                        },
                        yaxis={
                            "showgrid": False,
                            "tickfont": {"color": "#183654", "size": 10.5},
                        },
                        showlegend=False,
                    )
                    st.plotly_chart(kw_fig, width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height:2px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            """
            <div style="display:flex;align-items:center;justify-content:space-between;
                        margin-bottom:13px">
              <div>
                <div class="section-heading">Recent analyses</div>
                <div class="section-caption">Latest labeled reviews from the dataset</div>
              </div>
              <span class="topline-chip">Research dataset</span>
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
            st.info("Tidak ada ulasan valid untuk ditampilkan.")
        else:
            header = """
            <div class="recent-row recent-header">
              <span>REVIEW TEXT</span><span>DATE</span><span>PREDICTED CATEGORY</span>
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
                        {DISPLAY_LABELS[sentiment]}
                      </b></span>
                    </div>
                    """
                )
            st.markdown(
                header.strip() + "".join(row.strip() for row in rows),
                unsafe_allow_html=True,
            )
    render_footer()


EXAMPLE_TEXTS = {
    "Positif": (
        "Program MBG sangat membantu siswa dalam mendapatkan makanan bergizi di sekolah."
    ),
    "Negatif": (
        "Porsi makanan terlalu sedikit dan distribusinya sering terlambat."
    ),
    "Netral": (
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

    is_mixed, mixed_reason = detect_mixed_sentiment(result["text"], scores)
    mixed_banner = ""
    if is_mixed:
        mixed_banner = (
            '<div style="margin:-10px 0 16px;padding:9px 13px;border-radius:8px;'
            'background:#FFF8E6;border:1px solid #F2D68A;color:#8A5A00;font-size:12px">'
            f'<strong>Catatan:</strong> {escape(mixed_reason)}.'
            '</div>'
        )

    st.markdown(
        f"""
        <div class="result-card {panel_class}">
          <div>
            <div class="result-caption">Predicted sentiment</div>
            <div class="result-category">{DISPLAY_LABELS[sentiment]}</div>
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
                <span>{DISPLAY_LABELS[label]}</span><span>{percent:.1f}%</span>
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
          <span class="analysis-label" style="margin:0">Submitted review</span>
          <span class="status-chip">IndoBERT · CPU</span>
        </div>
        <div class="submitted-review">“{escape(result["text"])}”</div>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        "Analyze another review  →",
        key="analyze_another",
        type="primary",
        width="stretch",
        on_click=clear_analysis,
    )


def history_frame() -> pd.DataFrame:
    history = st.session_state.get("analysis_history", [])
    return pd.DataFrame(
        [
            {
                "Timestamp": item["timestamp"],
                "Text": item["text"],
                "Sentiment": DISPLAY_LABELS[item["sentimen"]],
                "Negative probability": item["probabilities"]["negatif"],
                "Neutral probability": item["probabilities"]["netral"],
                "Positive probability": item["probabilities"]["positif"],
            }
            for item in history
        ]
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
    raise ValueError(f"Gagal membaca file CSV: {last_error}")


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
            <div class="analysis-panel-title">Upload multiple reviews at once</div>
            <div class="analysis-panel-caption">
              Upload a CSV file (comma or semicolon separated), choose the text column,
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
            st.info("Unggah file `.csv` yang berisi kolom teks ulasan untuk memulai analisis batch.")
            return

        try:
            df_upload = read_uploaded_csv(uploaded_file)
        except ValueError as err:
            st.error(str(err))
            return

        if df_upload.empty:
            st.warning("File CSV kosong.")
            return

        columns = df_upload.columns.tolist()
        default_col = next(
            (c for c in columns if str(c).strip().lower() in ("full_text", "text", "ulasan", "review")),
            columns[0],
        )

        col_select, col_btn = st.columns([1.4, 1], vertical_alignment="bottom")
        with col_select:
            text_col = st.selectbox(
                "Pilih kolom teks yang akan dianalisis",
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
            f"Terdeteksi **{len(df_upload):,}** baris ({valid_count:,} baris teks valid pada kolom `{text_col}`)."
        )
        if valid_count > 200:
            st.warning(
                "Jumlah baris cukup besar (>200). Proses inferensi IndoBERT di CPU mungkin memerlukan waktu beberapa menit."
            )

        if run_batch:
            if valid_count == 0:
                st.warning("Tidak ada teks valid untuk dianalisis pada kolom yang dipilih.")
            else:
                df_valid = df_upload.loc[valid_mask].copy().reset_index(drop=True)
                texts = df_valid[text_col].astype(str).str.strip().tolist()
                progress = st.progress(0.0, text="Memproses analisis sentimen batch...")
                preds = predict_sentiment_batch(texts, batch_size=16, progress_bar=progress)
                progress.empty()

                pred_df = pd.DataFrame(preds)
                result_df = pd.concat([df_valid, pred_df], axis=1)
                st.session_state["batch_result_df"] = result_df
                st.session_state["batch_text_col"] = text_col

    result_df = st.session_state.get("batch_result_df")
    if result_df is not None and not result_df.empty:
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        total = len(result_df)
        counts = sentiment_counts(result_df)
        percentages = {
            s: (counts[s] / total * 100 if total else 0.0) for s in SENTIMENTS
        }

        m_cols = st.columns(4, gap="small")
        with m_cols[0]:
            render_metric_card("Total Analyzed", total, "Batch predictions", "#3B82C4")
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

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            h_col, dl_col = st.columns([1.8, 1], vertical_alignment="center")
            with h_col:
                st.markdown(
                    """
                    <div class="section-heading">Batch prediction results</div>
                    <div class="section-caption">
                      Preview of labeled reviews ready to export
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

            mixed_count = int((result_df["catatan"] != "-").sum()) if "catatan" in result_df.columns else 0
            if mixed_count > 0:
                st.caption(
                    f"Catatan: **{mixed_count}** ulasan terdeteksi berpotensi mengandung sentimen campuran/kontras (lihat kolom `catatan`)."
                )

            st.dataframe(
                result_df,
                hide_index=True,
                width="stretch",
                height=min(420, 48 + len(result_df) * 35),
                column_config={
                    "confidence": st.column_config.NumberColumn("Confidence", format="percent"),
                    "prob_negatif": st.column_config.NumberColumn("Prob. Negatif", format="percent"),
                    "prob_netral": st.column_config.NumberColumn("Prob. Netral", format="percent"),
                    "prob_positif": st.column_config.NumberColumn("Prob. Positif", format="percent"),
                },
            )


def render_analysis_page() -> None:
    render_topline("Sentiment Analysis")
    st.markdown(
        """
        <div class="page-kicker">Text classification</div>
        <h1 class="page-title">Every review has a story.</h1>
        <p class="page-subtitle">
          Analyze an MBG review and understand the sentiment behind it.
        </p>
        """,
        unsafe_allow_html=True,
    )

    analysis_mode = st.radio(
        "Analysis mode",
        ("Single Review", "Batch Upload (CSV)"),
        horizontal=True,
        label_visibility="collapsed",
        key="analysis_mode",
    )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    if analysis_mode == "Batch Upload (CSV)":
        render_batch_analysis()
        render_footer()
        return

    left_column, right_column = st.columns([1, 1], gap="small")
    with left_column:
        with st.container(border=True):
            st.markdown(
                """
                <div class="analysis-label">01 / Review input</div>
                <div class="analysis-panel-title">What would you like to analyze?</div>
                <div class="analysis-panel-caption">Enter one review about the MBG program.</div>
                """,
                unsafe_allow_html=True,
            )
            text = st.text_area(
                "Review text",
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
                  <span>Bahasa Indonesia</span>
                  <span>{char_count:,} / 5,000 characters</span>
                </div>
                <div class="input-help">
                  10–5,000 characters after trimming. Spaces-only text is not accepted.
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
                  Or try a sample review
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
                st.warning("Masukkan ulasan dengan minimal 10 karakter.")
            else:
                with st.spinner("Menganalisis ulasan dengan IndoBERT..."):
                    prediction = predict_sentiment(text.strip())
                result = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "text": text.strip(),
                    **prediction,
                }
                st.session_state["analysis_result"] = result
                history = list(st.session_state.get("analysis_history", []))
                history.insert(0, result)
                st.session_state["analysis_history"] = history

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
                      <span class="status-chip status-awaiting">Awaiting review</span>
                    </div>
                    <div class="empty-result">
                      <div class="empty-result-mark">
                        <svg width="32" height="32" viewBox="0 0 32 32" fill="none"
                             aria-hidden="true">
                          <path d="M7 24.5 4 27V9a4 4 0 0 1 4-4h16a4 4 0 0 1 4 4v11a4 4 0 0 1-4 4H7Z"
                                stroke="#3B82C4" stroke-width="1.7" stroke-linejoin="round"/>
                          <path d="M10 12h12M10 17h8" stroke="#3B82C4"
                                stroke-width="1.7" stroke-linecap="round"/>
                        </svg>
                      </div>
                      <div class="empty-result-title">A little text. A clearer picture.</div>
                      <div class="empty-result-copy">
                        Add a review on the left, then analyze it to see the sentiment,
                        confidence, and probability breakdown.
                      </div>
                      <div class="panel-stepper">
                        <div class="panel-step"><div class="step-index">1</div>Add a review</div>
                        <div class="panel-step"><div class="step-index">2</div>Run analysis</div>
                        <div class="panel-step"><div class="step-index">3</div>Explore results</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown(
        """
        <div class="notice-strip">
          IndoBERT analyzes the text locally. Predictions are model outputs and may not
          represent the full context of a review.
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_footer()

    st.markdown(
        """
        <div class="section-heading" style="margin-top:24px">Session analysis history</div>
        <div class="section-caption">
          Predictions made in this session only; separate from the research dataset.
        </div>
        """,
        unsafe_allow_html=True,
    )
    history = history_frame()
    if history.empty:
        st.info("Belum ada prediksi pada sesi ini.")
    else:
        st.dataframe(
            history,
            hide_index=True,
            width="stretch",
            height=min(300, 42 + len(history) * 38),
            column_config={
                "Text": st.column_config.TextColumn("Text", width="large"),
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


def main() -> None:
    apply_styles()
    st.session_state.setdefault("analysis_history", [])

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
              <div class="brand-mark">
                <svg width="20" height="20" viewBox="0 0 20 20" fill="none"
                     aria-hidden="true">
                  <rect x="2" y="2" width="16" height="16" rx="4" fill="white"/>
                  <path d="M6 12V9M10 12V5M14 12V7" stroke="#3B82C4"
                        stroke-width="1.8" stroke-linecap="round"/>
                </svg>
              </div>
              <div>
                <div class="brand-name">MBG Insight</div>
                <div class="brand-caption">Sentiment analytics platform</div>
              </div>
            </div>
            <div class="nav-caption">Workspace</div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            ("Dashboard", "Sentiment Analysis"),
            label_visibility="collapsed",
            key="page_nav",
        )
        st.markdown(
            """
            <div class="sidebar-footer">
              <div class="nav-caption" style="margin-left:0">Program MBG</div>
              <div style="font-size:13px;color:#EAF0F6">Makan Bergizi Gratis</div>
              Understanding public opinion,<br>
              one review at a time.
              <div style="margin-top:24px;font-size:9px;letter-spacing:.04em">
                RESEARCH PROTOTYPE · LOCAL
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "Dashboard":
        reviews = load_labeled_reviews(str(DATA_PATH))
        render_dashboard(reviews)
    else:
        render_analysis_page()


if __name__ == "__main__":
    main()