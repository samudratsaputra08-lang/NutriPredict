import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from preprocessing_utils import build_features  # noqa: E402

st.set_page_config(
    page_title="NutriPredict — Kalkulator Perkiraan Gizi Makanan",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS — Editorial Clinical-Nutrition Theme (matches NutriPredict FigCraft)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #F7F6F2;
        color: #14171A;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }
    /* Top Navbar */
    .np-navbar {
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 14px;
        padding: 14px 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 22px;
        flex-wrap: wrap;
        gap: 12px;
    }
    .np-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .np-logo {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: #1B6B4A;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 18px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .np-brand-title {
        font-size: 18px;
        font-weight: 700;
        color: #14171A;
        line-height: 1.2;
    }
    .np-brand-sub {
        font-size: 12px;
        color: #76808A;
        font-weight: 500;
    }
    .np-status-pill {
        background: #F1EFEA;
        border: 1px solid #E5E2DC;
        border-radius: 999px;
        padding: 6px 14px;
        font-size: 12px;
        font-weight: 600;
        color: #14171A;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    .np-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #1B6B4A;
        display: inline-block;
    }
    /* Cards */
    .np-card {
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 16px;
        padding: 20px 22px;
        margin-bottom: 16px;
    }
    .np-hero {
        background: #132A22;
        border-radius: 16px;
        padding: 24px 28px;
        color: #FFFFFF;
        margin-bottom: 16px;
        box-shadow: 0 8px 24px rgba(19, 42, 34, 0.14);
    }
    .np-hero-eyebrow {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.06em;
        color: #8FD1B3;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .np-hero-val {
        font-size: 42px;
        font-weight: 700;
        line-height: 1.1;
        display: inline-block;
        margin-right: 10px;
    }
    .np-hero-unit {
        font-size: 17px;
        color: #A3B8AE;
        font-weight: 500;
    }
    .np-bar-bg {
        width: 100%;
        height: 8px;
        background: #224539;
        border-radius: 99px;
        overflow: hidden;
        margin-top: 8px;
    }
    .np-bar-fill {
        height: 100%;
        background: #4ADE80;
        border-radius: 99px;
    }
    /* Macro Cards */
    .np-macro-card {
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 14px;
        padding: 16px 18px;
        border-top-width: 4px;
        height: 100%;
    }
    .np-macro-lbl {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.05em;
        color: #525B65;
        text-transform: uppercase;
    }
    .np-macro-val {
        font-size: 28px;
        font-weight: 700;
        color: #14171A;
        margin: 6px 0 8px 0;
        line-height: 1.15;
    }
    .np-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 600;
    }
    /* Ingredient Row */
    .np-ing-row {
        background: #F7F6F2;
        border: 1px solid #E5E2DC;
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 8px;
    }
    .np-ing-bar-bg {
        width: 100%;
        height: 5px;
        background: #E5E2DC;
        border-radius: 99px;
        overflow: hidden;
        margin-top: 8px;
    }
    /* Stacked Energy Bar */
    .np-stacked-bar {
        display: flex;
        width: 100%;
        height: 18px;
        border-radius: 6px;
        overflow: hidden;
        background: #F1EFEA;
        margin: 12px 0 16px 0;
    }
    .np-footer-strip {
        background: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 14px;
        padding: 14px 18px;
        margin-top: 12px;
        font-size: 12px;
        color: #525B65;
    }
    /* Primary button styling */
    div.stButton > button[kind="primary"] {
        background-color: #1B6B4A;
        border-color: #1B6B4A;
        color: #FFFFFF;
        border-radius: 10px;
        font-weight: 600;
        min-height: 44px;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #145339;
        border-color: #145339;
    }
    div.stButton > button[kind="secondary"] {
        border-radius: 10px;
        min-height: 44px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Portable Model Loaders (100% version-independent NumPy/JSON)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Menyiapkan mesin penghitung gizi...")
def load_model_and_artifacts():
    with open(MODELS_DIR / "preprocessing_artifacts.json", "r", encoding="utf-8") as f:
        art = json.load(f)
    art["ingredient_to_column"] = {
        int(k): v for k, v in art["ingredient_to_column"].items()
    }
    npz = np.load(MODELS_DIR / "rf_portable.npz")
    forests = {}
    for t in art["targets"]:
        forests[t] = (
            npz[f"{t}__offsets"],
            npz[f"{t}__cl"],
            npz[f"{t}__cr"],
            npz[f"{t}__feat"],
            npz[f"{t}__thr"],
            npz[f"{t}__val"],
        )
    return art, forests


def predict_portable(X_df, art, forests):
    x32 = X_df[art["features"]].to_numpy(dtype=np.float32)[0]
    clip_min = float(art.get("clip_min", 0.0))
    out = {}
    for t, (offsets, cl, cr, feat, thr, val) in forests.items():
        total = 0.0
        n_trees = len(offsets) - 1
        for i in range(n_trees):
            base = int(offsets[i])
            node = 0
            while True:
                idx = base + node
                f_idx = int(feat[idx])
                if f_idx < 0:
                    total += float(val[idx])
                    break
                node = int(cl[idx]) if x32[f_idx] <= thr[idx] else int(cr[idx])
        out[t] = max(clip_min, total / n_trees)
    return out


@st.cache_data
def load_reference_tables():
    kamus = pd.read_csv(MODELS_DIR / "kamus_bahan.csv")
    # Clean readable label without exposing internal feature column names
    kamus["label"] = kamus["Ingredient description"].astype(str)
    # Disambiguate any duplicate description with code only if needed
    dup_mask = kamus["label"].duplicated(keep=False)
    kamus.loc[dup_mask, "label"] = (
        kamus.loc[dup_mask, "Ingredient description"].astype(str)
        + " (#"
        + kamus.loc[dup_mask, "Ingredient code"].astype(str)
        + ")"
    )
    kategori = pd.read_csv(MODELS_DIR / "kategori_wweia.csv")
    kategori["label"] = kategori["WWEIA Category description"].astype(str)
    eval_df = pd.read_csv(MODELS_DIR / "hasil_evaluasi_3model_test.csv")
    ringkasan_df = pd.read_csv(MODELS_DIR / "ringkasan_perbandingan_model.csv")
    return kamus, kategori, eval_df, ringkasan_df


artifacts, model_bundle = load_model_and_artifacts()
kamus_df, kategori_df, eval_df, ringkasan_df = load_reference_tables()

KAMUS_BY_CODE = kamus_df.set_index("Ingredient code").to_dict("index")
LABEL_TO_CODE = dict(zip(kamus_df["label"], kamus_df["Ingredient code"]))
KAT_OPTIONS = ["Tanpa Kategori (Opsional)"] + kategori_df["label"].tolist()
KAT_LABEL_TO_NUM = dict(
    zip(kategori_df["label"], kategori_df["WWEIA Category number"])
)
KAT_NUM_TO_LABEL = dict(
    zip(kategori_df["WWEIA Category number"], kategori_df["label"])
)

PRESETS = {
    "Ayam Goreng Tepung": {
        "category": 2202,
        "ingredients": [(5094, 100.0), (20081, 28.0), (4044, 20.0), (2047, 2.0)],
    },
    "Omelet Keju Mentega": {
        "category": 2502,
        "ingredients": [(1123, 100.0), (1009, 30.0), (1001, 10.0), (2047, 1.0)],
    },
    "Oatmeal Susu Hangat": {
        "category": 4802,
        "ingredients": [(8120, 45.0), (1077, 200.0)],
    },
}

# Initial state: completely empty / None so all prediction values start at 0
if "recipe_items" not in st.session_state:
    st.session_state.recipe_items = []
if "selected_cat_num" not in st.session_state:
    st.session_state.selected_cat_num = None
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "needs_recalc" not in st.session_state:
    st.session_state.needs_recalc = False
if "last_preset" not in st.session_state:
    st.session_state.last_preset = None
if "ai_note" not in st.session_state:
    st.session_state.ai_note = None
if "ai_dish_title" not in st.session_state:
    st.session_state.ai_dish_title = None
if "user_gemini_key" not in st.session_state:
    st.session_state.user_gemini_key = ""


def get_gemini_api_key():
    """Read Gemini API key safely from Streamlit Secrets, env var, or session input."""
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return str(key).strip()
    except Exception:
        pass
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    return str(st.session_state.get("user_gemini_key", "")).strip()


def _tokenize(text):
    raw = re.findall(r"[a-z0-9]+", str(text).lower())
    return {t[:-1] if len(t) > 3 and t.endswith("s") else t for t in raw}


def match_ingredient_to_fndds(query_en, kamus):
    """Map an English ingredient phrase to the closest valid FNDDS raw ingredient."""
    q_words = re.findall(r"[a-z0-9]+", str(query_en).lower())
    q_tokens = _tokenize(query_en)
    if not q_tokens:
        return None
    first_q = q_words[0][:-1] if len(q_words[0]) > 3 and q_words[0].endswith("s") else q_words[0]
    best_code = None
    best_score = 0.0
    q_low = query_en.lower().strip()
    for row in kamus.itertuples(index=False):
        desc = str(row._1)  # Ingredient description
        desc_low = desc.lower()
        d_words = re.findall(r"[a-z0-9]+", desc_low)
        d_tokens = _tokenize(desc_low)
        overlap = len(q_tokens & d_tokens)
        if overlap == 0:
            continue
        # Favor USDA primary-noun match (first word) + query recall + concise match + common base ingredient
        first_d = d_words[0][:-1] if d_words and len(d_words[0]) > 3 and d_words[0].endswith("s") else (d_words[0] if d_words else "")
        head_bonus = 0.65 if first_q == first_d else 0.0
        recall = overlap / len(q_tokens)
        precision = overlap / max(len(d_tokens), 1)
        phrase_bonus = 0.35 if q_low in desc_low else 0.0
        freq_bonus = min(float(row.n_makanan) / 1000.0, 0.25)
        score = recall * 2.0 + precision * 0.8 + head_bonus + phrase_bonus + freq_bonus
        if score > best_score:
            best_score = score
            best_code = int(row._0)  # Ingredient code
    return best_code if best_score >= 0.7 else None


def match_category_to_wweia(keywords, kategori):
    """Map category keywords to the closest valid WWEIA category number."""
    q_tokens = set()
    for kw in keywords or []:
        q_tokens |= _tokenize(kw)
    if not q_tokens:
        return None
    best_num = None
    best_score = 0.0
    for row in kategori.itertuples(index=False):
        desc_tokens = _tokenize(row._1)
        overlap = len(q_tokens & desc_tokens)
        if overlap == 0:
            continue
        score = overlap / len(desc_tokens) + overlap * 0.4
        if score > best_score:
            best_score = score
            best_num = int(row._0)
    return best_num if best_score >= 0.6 else None


def _call_gemini_json(prompt, api_key):
    """Call Gemini Free Tier REST API with structured JSON output (zero extra SDK)."""
    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.5-flash",
        "gemini-flash-latest",
    ]
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.3,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    last_err = None
    for model_name in models_to_try:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            if isinstance(parsed, list) and parsed:
                parsed = parsed[0]
            if not isinstance(parsed, dict):
                raise RuntimeError(f"Format respons tidak sesuai ({model_name}).")
            return parsed
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            last_err = f"HTTP {e.code} ({model_name}): {err_body[:180]}"
            if e.code in (401, 403):
                raise RuntimeError("API key Gemini tidak valid atau tidak memiliki izin.")
            if e.code == 429:
                last_err = f"Kuota gratis ({model_name}) sedang penuh."
                continue
        except Exception as e:
            last_err = str(e)
    raise RuntimeError(f"Gagal menghubungi Gemini API: {last_err}")


def generate_ai_recipe(user_query, api_key, kamus, kategori):
    """Agent step: decompose user dish -> ground to FNDDS codes -> predict via RF -> concise note."""
    prompt = (
        "Kamu adalah asisten gizi untuk aplikasi NutriPredict (basis data bahan mentah USDA FNDDS).\n"
        f"Permintaan pengguna: {user_query}\n\n"
        "Tugasmu:\n"
        "1. Susun 1 resep masakan realistis sesuai permintaan pengguna (3 sampai 7 bahan mentah utama).\n"
        "2. Tulis nama bahan dalam bahasa Inggris standar USDA (contoh: 'chicken breast raw', 'rice white cooked', "
        "'oil soybean', 'egg whole', 'salt table', 'garlic raw', 'milk whole', 'oats dry', 'banana raw').\n"
        "3. Berikan estimasi berat bahan dalam gram (angka positif realistis untuk 1 porsi).\n"
        "4. Berikan 1-3 kata kunci kategori makanan dalam bahasa Inggris (mis. ['rice', 'mixed dishes']).\n"
        "5. Tulis ringkasan singkat (maksimal 2 kalimat bahasa Indonesia awam) tentang resep tersebut.\n\n"
        "Balas HANYA dalam format JSON persis seperti ini:\n"
        '{"dish_name": "...", "category_keywords": ["..."], '
        '"ingredients": [{"search_en": "...", "gram": 100}], "short_note": "..."}'
    )
    data = _call_gemini_json(prompt, api_key)

    matched_items = {}
    unmatched = []
    for item in data.get("ingredients", []):
        search_en = str(item.get("search_en", "")).strip()
        try:
            gram = float(item.get("gram", 0))
        except (TypeError, ValueError):
            gram = 0.0
        if not search_en or gram <= 0:
            continue
        code = match_ingredient_to_fndds(search_en, kamus)
        if code is not None:
            matched_items[code] = matched_items.get(code, 0.0) + gram
        else:
            unmatched.append(search_en)

    if not matched_items:
        raise RuntimeError(
            "Bahan dari resep AI belum cocok dengan kamus bahan FNDDS. Coba tulis nama masakan yang lebih spesifik."
        )

    cat_num = match_category_to_wweia(data.get("category_keywords", []), kategori)
    items_list = [(c, round(g, 1)) for c, g in matched_items.items()]
    preds = run_prediction(items_list, cat_num)

    # Friendly summary grounded in actual Random Forest output
    dish_name = str(data.get("dish_name", user_query)).strip()
    note = str(data.get("short_note", "")).strip()
    if unmatched:
        note += f" (Catatan: {', '.join(unmatched[:2])} dilewati karena belum ada di kamus bahan)."
    return dish_name, items_list, cat_num, preds, note


def run_prediction(items, cat_num):
    if not items:
        return None
    X_in = build_features(items, artifacts, category=cat_num)
    return predict_portable(X_in, artifacts, model_bundle)


# ---------------------------------------------------------------------------
# Top Navbar (Public-Friendly — zero ML jargon)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="np-navbar">
        <div class="np-brand">
            <div class="np-logo">N</div>
            <div>
                <div class="np-brand-title">NutriPredict</div>
                <div class="np-brand-sub">Kalkulator Perkiraan Gizi Makanan · Kelompok 7</div>
            </div>
        </div>
        <div class="np-status-pill">
            <span class="np-dot"></span>
            Basis Data Pangan USDA 2021–2023
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_about, tab_tech = st.tabs(
    ["Hitung Nutrisi", "Tentang Aplikasi & Tim", "Detail Teknis (Evaluasi Model)"]
)

# ===========================================================================
# TAB 1: HITUNG NUTRISI (UMUM / NON-TEKNIS)
# ===========================================================================
with tab_pred:
    head_l, head_r = st.columns([2.2, 1.0])
    with head_l:
        st.markdown(
            "<h2 style='margin:0;color:#14171A;font-weight:700;'>Hitung Perkiraan Gizi Makanan Anda</h2>"
            "<p style='margin:4px 0 18px 0;color:#525B65;font-size:14px;'>"
            "Masukkan daftar bahan makanan beserta beratnya (gram) untuk mengetahui perkiraan kalori, protein, lemak, karbohidrat, dan serat per 100 gram.</p>",
            unsafe_allow_html=True,
        )
    with head_r:
        preset_choice = st.selectbox(
            "Coba Contoh Resep",
            list(PRESETS.keys()),
            index=None,
            placeholder="Coba contoh resep cepat...",
            label_visibility="collapsed",
        )
        if preset_choice is not None and preset_choice != st.session_state.last_preset:
            st.session_state.recipe_items = list(PRESETS[preset_choice]["ingredients"])
            st.session_state.selected_cat_num = PRESETS[preset_choice]["category"]
            st.session_state.prediction = run_prediction(
                st.session_state.recipe_items, st.session_state.selected_cat_num
            )
            st.session_state.needs_recalc = False
            st.session_state.last_preset = preset_choice
            st.session_state.ai_dish_title = None
            st.session_state.ai_note = None
            st.rerun()

    # ---------------- AI RECIPE ASSISTANT (GEMINI FREE TIER) ----------------
    with st.expander(
        "Asisten Resep AI (Gemini) — Ketik nama masakan, biar AI menyusun bahannya otomatis",
        expanded=False,
    ):
        ai_c1, ai_c2 = st.columns([3.2, 1.0])
        with ai_c1:
            ai_query = st.text_input(
                "Permintaan Resep AI",
                placeholder="Contoh: Nasi goreng ayam 1 porsi, atau Sarapan tinggi protein rendah lemak...",
                label_visibility="collapsed",
            )
        with ai_c2:
            run_ai = st.button(
                "Susun dengan AI",
                type="primary",
                use_container_width=True,
                key="btn_ai_recipe",
            )

        active_api_key = get_gemini_api_key()
        if not active_api_key:
            st.caption(
                "API key belum diatur di Secrets Streamlit. Dapatkan API key gratis di "
                "[Google AI Studio](https://aistudio.google.com/apikey) lalu tempel sementara di bawah "
                "atau simpan sebagai `GEMINI_API_KEY` di menu **Settings → Secrets** Streamlit Cloud."
            )
            key_in = st.text_input(
                "Gemini API Key (Free Tier)",
                value=st.session_state.user_gemini_key,
                type="password",
                placeholder="AIza...",
                label_visibility="collapsed",
            )
            if key_in != st.session_state.user_gemini_key:
                st.session_state.user_gemini_key = key_in
                active_api_key = key_in.strip()

        if run_ai:
            if not ai_query.strip():
                st.warning("Tulis nama masakan atau ide resep terlebih dahulu.")
            elif not active_api_key:
                st.warning(
                    "Masukkan Gemini API Key gratis terlebih dahulu (atau atur `GEMINI_API_KEY` di Streamlit Secrets)."
                )
            else:
                with st.spinner("Asisten AI sedang menyusun bahan & menghitung gizi..."):
                    try:
                        dish_name, items_ai, cat_ai, preds_ai, note_ai = generate_ai_recipe(
                            ai_query.strip(), active_api_key, kamus_df, kategori_df
                        )
                        st.session_state.recipe_items = items_ai
                        st.session_state.selected_cat_num = cat_ai
                        st.session_state.prediction = preds_ai
                        st.session_state.needs_recalc = False
                        st.session_state.last_preset = None
                        st.session_state.ai_dish_title = dish_name
                        st.session_state.ai_note = note_ai
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    col_left, col_right = st.columns([1.1, 1.55], gap="large")

    # ---------------- LEFT PANEL: INGREDIENT BUILDER ----------------
    with col_left:
        total_g = sum(g for _, g in st.session_state.recipe_items)
        n_items = len(st.session_state.recipe_items)

        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
            f'<span style="font-size:18px;font-weight:700;color:#14171A;">Daftar Bahan Makanan</span>'
            f'<span style="background:#EAF4EF;color:#1B6B4A;font-size:12px;font-weight:600;padding:4px 12px;border-radius:99px;">'
            f'{n_items} bahan · Total {total_g:.1f} g</span></div>',
            unsafe_allow_html=True,
        )

        default_kat_idx = 0
        if st.session_state.selected_cat_num in KAT_NUM_TO_LABEL:
            lbl = KAT_NUM_TO_LABEL[st.session_state.selected_cat_num]
            if lbl in KAT_OPTIONS:
                default_kat_idx = KAT_OPTIONS.index(lbl)

        kat_label = st.selectbox(
            "Jenis / Kategori Makanan (Opsional)",
            KAT_OPTIONS,
            index=default_kat_idx,
            help="Memilih jenis masakan membantu hasil perkiraan gizi lebih mendekati kondisi nyata.",
        )
        active_cat = (
            None
            if kat_label == "Tanpa Kategori (Opsional)"
            else int(KAT_LABEL_TO_NUM[kat_label])
        )
        if active_cat != st.session_state.selected_cat_num:
            st.session_state.selected_cat_num = active_cat
            if st.session_state.recipe_items:
                st.session_state.needs_recalc = True

        st.markdown(
            "<div style='font-size:12px;font-weight:600;color:#525B65;margin:10px 0 4px 0;'>"
            "TAMBAH BAHAN MAKANAN & BERAT (GRAM)</div>",
            unsafe_allow_html=True,
        )
        add_c1, add_c2, add_c3 = st.columns([2.4, 1.0, 0.9])
        with add_c1:
            ing_label = st.selectbox(
                "Nama Bahan",
                kamus_df["label"].tolist(),
                index=None,
                placeholder="Ketik / pilih nama bahan...",
                label_visibility="collapsed",
            )
        with add_c2:
            ing_gram = st.number_input(
                "Gram",
                min_value=0.1,
                max_value=10000.0,
                value=50.0,
                step=5.0,
                label_visibility="collapsed",
            )
        with add_c3:
            if st.button("+ Tambah", use_container_width=True):
                if ing_label is None:
                    st.warning("Pilih nama bahan terlebih dahulu.")
                else:
                    code = int(LABEL_TO_CODE[ing_label])
                    merged = False
                    new_list = []
                    for c, g in st.session_state.recipe_items:
                        if c == code:
                            new_list.append((c, g + float(ing_gram)))
                            merged = True
                        else:
                            new_list.append((c, g))
                    if not merged:
                        new_list.append((code, float(ing_gram)))
                    st.session_state.recipe_items = new_list
                    st.session_state.needs_recalc = True
                    st.rerun()

        st.markdown(
            "<div style='font-size:12px;font-weight:600;color:#525B65;margin:14px 0 8px 0;'>"
            "BAHAN YANG DIMASUKKAN</div>",
            unsafe_allow_html=True,
        )

        BAR_COLORS = ["#1B6B4A", "#1D4ED8", "#C2410C", "#0F766E", "#64748B"]
        if not st.session_state.recipe_items:
            st.markdown(
                '<div style="background:#FFFFFF;border:1px dashed #D6D2C8;border-radius:12px;'
                'padding:20px 16px;text-align:center;color:#76808A;font-size:13px;margin-bottom:12px;">'
                'Belum ada bahan yang dimasukkan.<br>'
                'Pilih bahan di atas lalu klik <b>+ Tambah</b>, atau coba <b>contoh resep</b> di kanan atas.'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            for idx, (code, gram) in enumerate(st.session_state.recipe_items):
                meta = KAMUS_BY_CODE.get(code, {})
                desc = meta.get("Ingredient description", f"Bahan #{code}")
                pct = (gram / total_g * 100.0) if total_g > 0 else 0.0
                color = BAR_COLORS[idx % len(BAR_COLORS)]

                rc1, rc2 = st.columns([6.0, 1.0])
                with rc1:
                    st.markdown(
                        f'<div class="np-ing-row">'
                        f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;">'
                        f'<div style="font-size:13px;font-weight:600;color:#14171A;">{desc}</div>'
                        f'<div style="font-size:13px;font-weight:700;color:#14171A;white-space:nowrap;">{gram:.1f} g</div>'
                        f'</div>'
                        f'<div style="display:flex;justify-content:space-between;margin-top:2px;">'
                        f'<span style="font-size:11px;color:#76808A;">Porsi dari total resep</span>'
                        f'<span style="font-size:11px;font-weight:600;color:{color};">{pct:.1f}%</span>'
                        f'</div>'
                        f'<div class="np-ing-bar-bg">'
                        f'<div style="width:{min(pct, 100):.1f}%;height:100%;background:{color};border-radius:99px;"></div>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
                with rc2:
                    if st.button("×", key=f"del_{idx}_{code}", help="Hapus bahan"):
                        st.session_state.recipe_items.pop(idx)
                        if not st.session_state.recipe_items:
                            st.session_state.prediction = None
                            st.session_state.needs_recalc = False
                        else:
                            st.session_state.needs_recalc = True
                        st.rerun()

        btn_c1, btn_c2 = st.columns([2.6, 1.0])
        with btn_c1:
            if st.button(
                "Hitung Kandungan Nutrisi",
                type="primary",
                use_container_width=True,
            ):
                if not st.session_state.recipe_items:
                    st.warning("Tambahkan minimal 1 bahan makanan terlebih dahulu.")
                else:
                    st.session_state.prediction = run_prediction(
                        st.session_state.recipe_items, active_cat
                    )
                    st.session_state.needs_recalc = False
                    st.rerun()
        with btn_c2:
            if st.button("Reset", type="secondary", use_container_width=True):
                st.session_state.recipe_items = []
                st.session_state.selected_cat_num = None
                st.session_state.prediction = None
                st.session_state.needs_recalc = False
                st.session_state.last_preset = None
                st.session_state.ai_dish_title = None
                st.session_state.ai_note = None
                st.rerun()

        st.markdown(
            '<div style="background:#F1EFEA;border-radius:10px;padding:12px 14px;margin-top:10px;font-size:12px;color:#525B65;">'
            '<b>Cara pakai:</b> Masukkan semua bahan utama beserta beratnya (gram), lalu klik '
            '<b>Hitung Kandungan Nutrisi</b>. Hasil ditampilkan per <b>100 gram</b> makanan.'
            '</div>',
            unsafe_allow_html=True,
        )

    # ---------------- RIGHT PANEL: PREDICTION DASHBOARD (STARTS AT 0) ----------------
    with col_right:
        if st.session_state.needs_recalc and st.session_state.recipe_items:
            st.info("Daftar bahan berubah — klik tombol **Hitung Kandungan Nutrisi** di sebelah kiri untuk memperbarui angka.")

        if st.session_state.ai_dish_title and st.session_state.ai_note:
            st.markdown(
                f'<div style="background:#EAF4EF;border:1px solid #C6E2D4;border-radius:12px;'
                f'padding:12px 16px;margin-bottom:12px;font-size:13px;color:#14171A;">'
                f'<b style="color:#1B6B4A;">Resep AI — {st.session_state.ai_dish_title}:</b> '
                f'{st.session_state.ai_note} '
                f'<span style="color:#525B65;">(Anda tetap bisa mengubah berat atau menambah bahan di panel kiri.)</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        preds = st.session_state.prediction
        has_result = preds is not None

        kal = preds["kalori"] if has_result else 0.0
        pro = preds["protein"] if has_result else 0.0
        lem = preds["lemak"] if has_result else 0.0
        kar = preds["karbohidrat"] if has_result else 0.0
        ser = preds["serat"] if has_result else 0.0

        # Energy density relative to general 900 kcal/100g scale
        dens_pct = min(kal / 902.0 * 100.0, 100.0) if has_result else 0.0
        akg_kal = (kal / 2000.0 * 100.0) if has_result else 0.0
        if not has_result:
            dens_label = "Belum dihitung"
        elif kal < 150:
            dens_label = f"Rendah · ~{akg_kal:.0f}% kebutuhan harian"
        elif kal < 350:
            dens_label = f"Sedang · ~{akg_kal:.0f}% kebutuhan harian"
        else:
            dens_label = f"Tinggi · ~{akg_kal:.0f}% kebutuhan harian"

        st.markdown(
            f'<div class="np-hero">'
            f'<div class="np-hero-eyebrow">Perkiraan Energi / Kalori per 100 Gram</div>'
            f'<div><span class="np-hero-val">{kal:,.2f}</span><span class="np-hero-unit">kcal / 100 g</span></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;color:#A3B8AE;margin-top:14px;">'
            f'<span>Tingkat Kepadatan Kalori (acuan AKG 2.000 kcal/hari)</span>'
            f'<span style="color:#FFFFFF;font-weight:600;">{dens_label}</span>'
            f'</div>'
            f'<div class="np-bar-bg"><div class="np-bar-fill" style="width:{dens_pct:.1f}%;"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # General-public friendly macro badges (AKG harian: Pro 60g, Fat 67g, Carb 300g, Fiber 30g)
        m1, m2, m3, m4 = st.columns(4)
        macro_specs = [
            (
                m1,
                "PROTEIN",
                pro,
                "#1B6B4A",
                "#EAF4EF",
                f"~{pro / 60.0 * 100:.0f}% AKG harian" if has_result else "Pembangun otot",
            ),
            (
                m2,
                "LEMAK TOTAL",
                lem,
                "#C2410C",
                "#FFF1EB",
                f"~{lem / 67.0 * 100:.0f}% AKG harian" if has_result else "Cadangan energi",
            ),
            (
                m3,
                "KARBOHIDRAT",
                kar,
                "#1D4ED8",
                "#EFF6FF",
                f"~{kar / 300.0 * 100:.0f}% AKG harian" if has_result else "Sumber tenaga",
            ),
            (
                m4,
                "SERAT PANGAN",
                ser,
                "#0F766E",
                "#F0FDFA",
                f"~{ser / 30.0 * 100:.0f}% AKG harian" if has_result else "Baik untuk cerna",
            ),
        ]
        for col_m, lbl, val, accent, pill_bg, badge_txt in macro_specs:
            with col_m:
                st.markdown(
                    f'<div class="np-macro-card" style="border-top-color:{accent};">'
                    f'<div class="np-macro-lbl">{lbl}</div>'
                    f'<div class="np-macro-val">{val:,.2f} g</div>'
                    f'<span class="np-pill" style="background:{pill_bg};color:{accent};">{badge_txt}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        v1, v2 = st.columns(2, gap="medium")
        # Viz 1: Sumber Energi Makanan (Plain Indonesian)
        with v1:
            kcal_fat = lem * 9.0
            kcal_pro = pro * 4.0
            kcal_carb = kar * 4.0
            kcal_tot = kcal_fat + kcal_pro + kcal_carb
            p_fat = (kcal_fat / kcal_tot * 100.0) if kcal_tot > 0 else 0.0
            p_pro = (kcal_pro / kcal_tot * 100.0) if kcal_tot > 0 else 0.0
            p_carb = (kcal_carb / kcal_tot * 100.0) if kcal_tot > 0 else 0.0

            st.markdown(
                f'<div class="np-card">'
                f'<div style="font-size:15px;font-weight:700;color:#14171A;">Sumber Energi Makanan</div>'
                f'<div style="font-size:12px;color:#76808A;margin-top:2px;">Porsi kalori yang berasal dari lemak, protein, dan karbohidrat</div>'
                f'<div class="np-stacked-bar">'
                f'<div style="width:{p_fat:.1f}%;background:#C2410C;"></div>'
                f'<div style="width:{p_pro:.1f}%;background:#1B6B4A;"></div>'
                f'<div style="width:{p_carb:.1f}%;background:#1D4ED8;"></div>'
                f'</div>'
                f'<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #F1EFEA;font-size:13px;">'
                f'<span><span style="color:#C2410C;">●</span> Lemak</span>'
                f'<b>{kcal_fat:.1f} kcal ({p_fat:.1f}%)</b></div>'
                f'<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #F1EFEA;font-size:13px;">'
                f'<span><span style="color:#1B6B4A;">●</span> Protein</span>'
                f'<b>{kcal_pro:.1f} kcal ({p_pro:.1f}%)</b></div>'
                f'<div style="display:flex;justify-content:space-between;padding:6px 0;font-size:13px;">'
                f'<span><span style="color:#1D4ED8;">●</span> Karbohidrat</span>'
                f'<b>{kcal_carb:.1f} kcal ({p_carb:.1f}%)</b></div>'
                f'<div style="font-size:11px;color:#76808A;margin-top:10px;">'
                f'Acuan umum: 1 g lemak ≈ 9 kcal, 1 g protein ≈ 4 kcal, 1 g karbohidrat ≈ 4 kcal.'
                f'</div></div>',
                unsafe_allow_html=True,
            )

        # Viz 2: Komposisi Bahan dalam Resep (Plain Indonesian, zero code-block bug)
        with v2:
            if not st.session_state.recipe_items:
                bars_html = (
                    '<div style="padding:28px 12px;text-align:center;color:#76808A;font-size:13px;">'
                    'Grafik komposisi bahan akan tampil di sini setelah Anda menambahkan bahan makanan.'
                    '</div>'
                )
            else:
                bars_parts = []
                for idx, (code, gram) in enumerate(st.session_state.recipe_items[:5]):
                    meta = KAMUS_BY_CODE.get(code, {})
                    short_name = str(meta.get("Ingredient description", f"Bahan #{code}"))[:36]
                    pct = (gram / total_g * 100.0) if total_g > 0 else 0.0
                    c = BAR_COLORS[idx % len(BAR_COLORS)]
                    bars_parts.append(
                        f'<div style="margin-bottom:10px;">'
                        f'<div style="display:flex;justify-content:space-between;font-size:12px;">'
                        f'<span style="color:#14171A;font-weight:500;">{short_name}</span>'
                        f'<span style="color:{c};font-weight:700;">{pct:.1f}%</span>'
                        f'</div>'
                        f'<div class="np-ing-bar-bg">'
                        f'<div style="width:{min(pct, 100):.1f}%;height:100%;background:{c};border-radius:99px;"></div>'
                        f'</div></div>'
                    )
                if len(st.session_state.recipe_items) > 5:
                    rem_g = sum(g for _, g in st.session_state.recipe_items[5:])
                    rem_pct = (rem_g / total_g * 100.0) if total_g > 0 else 0.0
                    bars_parts.append(
                        f'<div style="margin-top:6px;">'
                        f'<div style="display:flex;justify-content:space-between;font-size:12px;color:#76808A;">'
                        f'<span>Bahan lainnya ({len(st.session_state.recipe_items) - 5} bahan)</span>'
                        f'<b>{rem_pct:.1f}%</b></div>'
                        f'<div class="np-ing-bar-bg">'
                        f'<div style="width:{min(rem_pct, 100):.1f}%;height:100%;background:#94A3B8;border-radius:99px;"></div>'
                        f'</div></div>'
                    )
                bars_html = "".join(bars_parts)

            st.markdown(
                f'<div class="np-card">'
                f'<div style="font-size:15px;font-weight:700;color:#14171A;">Komposisi Bahan dalam Resep</div>'
                f'<div style="font-size:12px;color:#76808A;margin:2px 0 14px 0;">Persentase berat tiap bahan terhadap total resep Anda</div>'
                f'{bars_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="np-footer-strip">'
            '<b style="color:#14171A;">Catatan untuk Pengguna:</b> '
            'Angka di atas adalah perkiraan kandungan gizi per 100 gram makanan berdasarkan komposisi bahan mentah '
            '(basis data pangan USDA 2021–2023). Cara memasak seperti menggoreng, memanggang, atau mengeringkan dapat '
            'sedikit memengaruhi nilai gizi akhirnya.'
            '</div>',
            unsafe_allow_html=True,
        )

# ===========================================================================
# TAB 2: TENTANG APLIKASI & TIM (UMUM)
# ===========================================================================
with tab_about:
    st.markdown(
        """
        ### Apa itu NutriPredict?
        **NutriPredict** adalah alat bantu digital untuk memperkirakan kandungan gizi makanan (**Kalori, Protein, Lemak, Karbohidrat, dan Serat**) per 100 gram hanya dari daftar bahan penyusunnya.

        Aplikasi ini dirancang agar mudah dipakai oleh siapa saja:
        - **Masyarakat umum:** Memantau perkiraan gizi masakan rumahan sehari-hari.
        - **Pelaku UMKM kuliner:** Merancang menu dan memperkirakan nilai gizi produk secara cepat sebelum uji laboratorium.
        - **Praktisi gizi & kader kesehatan:** Membantu perencanaan menu seimbang dan program gizi masyarakat.

        Data referensi berasal dari basis data pangan resmi **USDA FNDDS 2021–2023** yang mencakup lebih dari 5.400 makanan dan 1.700 bahan mentah.

        ### Tim Pengembang — Kelompok 7 (CAMP Batch 5 DSGA · Mentor: Angga)
        | No | Nama Anggota | Peran |
        |---|---|---|
        | 1 | Samudra Tsalasa Putra | Project Lead (PIC) |
        | 2 | Eka Lidya Rahmadini | Data Engineer |
        | 3 | Dwi Aura Ningrum | Data Analyst |
        | 4 | Anavalis Ridho Abdee N | Machine Learning Engineer 1 |
        | 5 | Hany Nadya Fairuz | Machine Learning Engineer 2 |
        | 6 | Selsa Trikartika | App Developer |
        """
    )

# ===========================================================================
# TAB 3: DETAIL TEKNIS & EVALUASI MODEL (DI BALIK LAYAR / KHUSUS TEKNIS)
# ===========================================================================
with tab_tech:
    st.markdown(
        "<h3 style='color:#14171A;margin-bottom:4px;'>Evaluasi & Perbandingan Model Machine Learning (Set A — 396 Fitur)</h3>"
        "<p style='color:#525B65;font-size:14px;'>Halaman ini disediakan khusus untuk peninjau teknis, mentor, dan pengembang. "
        "Evaluasi dilakukan pada Test Set (n = 1.087) dan validasi silang 5-Fold GroupKFold berbasis <code>comp_group</code>.</p>",
        unsafe_allow_html=True,
    )

    df_setA = eval_df[(eval_df["Set"] == "A") & (eval_df["Split"] == "test_semua")].copy()
    fig_r2 = px.bar(
        df_setA,
        x="Target",
        y="R2",
        color="Model",
        barmode="group",
        text_auto=".3f",
        color_discrete_map={
            "Linear Regression": "#94A3B8",
            "Random Forest": "#1B6B4A",
            "XGBoost (tuned)": "#C2410C",
            "XGBoost": "#C2410C",
        },
        title="Perbandingan R² Test Set per Target Nutrisi (Set A)",
    )
    fig_r2.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        yaxis_range=[0, 1.0],
        legend_title_text="Algoritma",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig_r2, use_container_width=True)

    st.markdown("#### Ringkasan Keputusan Pemilihan Model Terbaik")
    st.dataframe(ringkasan_df, use_container_width=True, hide_index=True)

    st.markdown("#### Detail Metrik Test Set (Set A — Semua Makanan Uji)")
    st.dataframe(
        df_setA[["Model", "Target", "MAE", "RMSE", "R2"]].round(3),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        """
        #### Ringkasan Pipeline Teknis
        - **Populasi Data:** 5.431 makanan unik, 1.728 bahan mentah (hasil perataan resep bersarang 7 iterasi, selisih kekekalan massa $4,55 \\times 10^{-13}$ g).
        - **Fitur Set A (396 fitur komposisi murni):** 222 proporsi bahan utama + 1 `other_ingredients_share` + 2 fitur struktural (`n_ingredients`, `total_weight_g`) + 171 *one-hot* kategori WWEIA.
        - **Model Produksi:** **Random Forest Regressor** (200 pohon, `max_features=1/3`, batas fisik prediksi $\\ge 0$, menang 5/5 MAE, Mean $R^2$ test **0,769**, 5-Fold `GroupKFold` CV **0,739**).
        """
    )
