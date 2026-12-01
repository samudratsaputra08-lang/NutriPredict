import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from preprocessing_utils import build_features, predict_nutrition  # noqa: E402

st.set_page_config(
    page_title="NutriPredict — Prediksi Nutrisi Makanan (USDA FNDDS)",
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
    /* Stacked Atwater Bar */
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
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model Random Forest (61 MB)...")
def load_model_and_artifacts():
    artifacts = joblib.load(MODELS_DIR / "preprocessing_artifacts.joblib")
    model_bundle = joblib.load(MODELS_DIR / "model_terbaik.joblib")
    return artifacts, model_bundle


@st.cache_data
def load_reference_tables():
    kamus = pd.read_csv(MODELS_DIR / "kamus_bahan.csv")
    kamus["label"] = (
        kamus["Ingredient description"].astype(str)
        + " (#"
        + kamus["Ingredient code"].astype(str)
        + ")"
    )
    kategori = pd.read_csv(MODELS_DIR / "kategori_wweia.csv")
    kategori["label"] = (
        kategori["WWEIA Category number"].astype(str)
        + " — "
        + kategori["WWEIA Category description"].astype(str)
    )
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
    "Ayam Goreng Tepung (Contoh Default)": {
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

if "recipe_items" not in st.session_state:
    st.session_state.recipe_items = list(
        PRESETS["Ayam Goreng Tepung (Contoh Default)"]["ingredients"]
    )
if "selected_cat_num" not in st.session_state:
    st.session_state.selected_cat_num = PRESETS[
        "Ayam Goreng Tepung (Contoh Default)"
    ]["category"]

# ---------------------------------------------------------------------------
# Top Navbar
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="np-navbar">
        <div class="np-brand">
            <div class="np-logo">N</div>
            <div>
                <div class="np-brand-title">NutriPredict</div>
                <div class="np-brand-sub">USDA FNDDS 2021–2023 · Kelompok 7 (CAMP Batch 5 DSGA)</div>
            </div>
        </div>
        <div class="np-status-pill">
            <span class="np-dot"></span>
            Random Forest · Mean R² 0,769 (Set A)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_eval, tab_about = st.tabs(
    ["Prediksi Nutrisi", "Evaluasi Model (Fase 2)", "Tentang Dataset & Tim"]
)

# ===========================================================================
# TAB 1: PREDIKSI NUTRISI
# ===========================================================================
with tab_pred:
    head_l, head_r = st.columns([2.2, 1.0])
    with head_l:
        st.markdown(
            "<h2 style='margin:0;color:#14171A;font-weight:700;'>Prediksi Kandungan Nutrisi Makanan</h2>"
            "<p style='margin:4px 0 18px 0;color:#525B65;font-size:14px;'>"
            "Estimasi 5 makronutrisi per 100 g <i>edible portion</i> berdasarkan komposisi bahan mentah FNDDS 2021–2023.</p>",
            unsafe_allow_html=True,
        )
    with head_r:
        preset_choice = st.selectbox(
            "Pilih Contoh Resep Cepat",
            ["Pilih contoh resep..."] + list(PRESETS.keys()),
            label_visibility="collapsed",
        )
        if preset_choice in PRESETS:
            st.session_state.recipe_items = list(PRESETS[preset_choice]["ingredients"])
            st.session_state.selected_cat_num = PRESETS[preset_choice]["category"]

    col_left, col_right = st.columns([1.1, 1.55], gap="large")

    # ---------------- LEFT PANEL: INGREDIENT BUILDER ----------------
    with col_left:
        total_g = sum(g for _, g in st.session_state.recipe_items)
        n_items = len(st.session_state.recipe_items)

        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                <span style="font-size:18px;font-weight:700;color:#14171A;">Komposisi Bahan Resep</span>
                <span style="background:#EAF4EF;color:#1B6B4A;font-size:12px;font-weight:600;padding:4px 12px;border-radius:99px;">
                    {n_items} bahan · Total {total_g:.1f} g
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        default_kat_idx = 0
        if st.session_state.selected_cat_num in KAT_NUM_TO_LABEL:
            lbl = KAT_NUM_TO_LABEL[st.session_state.selected_cat_num]
            if lbl in KAT_OPTIONS:
                default_kat_idx = KAT_OPTIONS.index(lbl)

        kat_label = st.selectbox(
            "KATEGORI MAKANAN WWEIA (OPSIONAL)",
            KAT_OPTIONS,
            index=default_kat_idx,
        )
        active_cat = (
            None
            if kat_label == "Tanpa Kategori (Opsional)"
            else int(KAT_LABEL_TO_NUM[kat_label])
        )
        st.session_state.selected_cat_num = active_cat

        st.markdown(
            "<div style='font-size:12px;font-weight:600;color:#525B65;margin:10px 0 4px 0;'>"
            "TAMBAH BAHAN MENTAH (1.728 BAHAN FNDDS)</div>",
            unsafe_allow_html=True,
        )
        add_c1, add_c2, add_c3 = st.columns([2.4, 1.0, 0.9])
        with add_c1:
            ing_label = st.selectbox(
                "Nama Bahan",
                kamus_df["label"].tolist(),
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
                st.rerun()

        st.markdown(
            "<div style='font-size:12px;font-weight:600;color:#525B65;margin:14px 0 8px 0;'>"
            "DAFTAR BAHAN AKTIF & PROPORSI BERAT</div>",
            unsafe_allow_html=True,
        )

        BAR_COLORS = ["#1B6B4A", "#1D4ED8", "#C2410C", "#0F766E", "#64748B"]
        if not st.session_state.recipe_items:
            st.info("Belum ada bahan. Tambahkan minimal 1 bahan mentah untuk mulai prediksi.")
        else:
            for idx, (code, gram) in enumerate(st.session_state.recipe_items):
                meta = KAMUS_BY_CODE.get(code, {})
                desc = meta.get("Ingredient description", f"Bahan #{code}")
                kol = meta.get("kolom_fitur", "other_ingredients_share")
                role_txt = (
                    f"Fitur Utama ({kol})"
                    if kol != "other_ingredients_share"
                    else "Bahan Langka (other_ingredients_share)"
                )
                pct = (gram / total_g * 100.0) if total_g > 0 else 0.0
                color = BAR_COLORS[idx % len(BAR_COLORS)]

                rc1, rc2 = st.columns([6.0, 1.0])
                with rc1:
                    st.markdown(
                        f"""
                        <div class="np-ing-row">
                            <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;">
                                <div style="font-size:13px;font-weight:600;color:#14171A;">{desc}</div>
                                <div style="font-size:13px;font-weight:700;color:#14171A;white-space:nowrap;">{gram:.1f} g</div>
                            </div>
                            <div style="display:flex;justify-content:space-between;margin-top:2px;">
                                <span style="font-size:11px;color:#76808A;">Kode #{code} · {role_txt}</span>
                                <span style="font-size:11px;font-weight:600;color:{color};">{pct:.1f}%</span>
                            </div>
                            <div class="np-ing-bar-bg">
                                <div style="width:{min(pct, 100):.1f}%;height:100%;background:{color};border-radius:99px;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with rc2:
                    if st.button("×", key=f"del_{idx}_{code}", help="Hapus bahan"):
                        st.session_state.recipe_items.pop(idx)
                        st.rerun()

        btn_c1, btn_c2 = st.columns([2.6, 1.0])
        with btn_c1:
            run_pred = st.button(
                "Prediksi Kandungan Nutrisi",
                type="primary",
                use_container_width=True,
            )
        with btn_c2:
            if st.button("Reset", type="secondary", use_container_width=True):
                st.session_state.recipe_items = []
                st.session_state.selected_cat_num = None
                st.rerun()

        st.markdown(
            """
            <div style="background:#F1EFEA;border-radius:10px;padding:12px 14px;margin-top:10px;font-size:12px;color:#525B65;">
                Input otomatis dinormalisasi menjadi vektor <b>396 fitur Set A</b> via <code>build_features()</code>
                dan diprediksi oleh <b>Random Forest Regressor</b> (200 pohon, batas fisik ≥ 0).
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------- RIGHT PANEL: LIVE PREDICTION DASHBOARD ----------------
    with col_right:
        if not st.session_state.recipe_items:
            st.warning("Tambahkan minimal 1 bahan mentah di panel kiri untuk melihat hasil prediksi nutrisi.")
        else:
            X_input = build_features(
                st.session_state.recipe_items, artifacts, category=active_cat
            )
            preds = predict_nutrition(X_input, model_bundle)

            kal = preds["kalori"]
            pro = preds["protein"]
            lem = preds["lemak"]
            kar = preds["karbohidrat"]
            ser = preds["serat"]

            # Energy density relative to FNDDS max (902 kcal/100 g)
            dens_pct = min(kal / 902.0 * 100.0, 100.0)
            dens_label = (
                "Rendah"
                if kal < 150
                else ("Sedang–Tinggi" if kal < 350 else "Padat Energi")
            )

            st.markdown(
                f"""
                <div class="np-hero">
                    <div class="np-hero-eyebrow">Prediksi Energi / Kalori per 100 g Edible Portion</div>
                    <div>
                        <span class="np-hero-val">{kal:,.2f}</span>
                        <span class="np-hero-unit">kcal / 100 g</span>
                    </div>
                    <div style="display:flex;justify-content:space-between;font-size:12px;color:#A3B8AE;margin-top:14px;">
                        <span>Densitas Energi terhadap Rentang FNDDS (0 – 902 kcal/100 g)</span>
                        <span style="color:#FFFFFF;font-weight:600;">{dens_pct:.1f}% ({dens_label})</span>
                    </div>
                    <div class="np-bar-bg">
                        <div class="np-bar-fill" style="width:{dens_pct:.1f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            macro_specs = [
                (m1, "PROTEIN", pro, "#1B6B4A", "#EAF4EF", "R² 0,856 · MAE 1,47"),
                (m2, "LEMAK TOTAL", lem, "#C2410C", "#FFF1EB", "R² 0,748 · MAE 2,71"),
                (m3, "KARBOHIDRAT", kar, "#1D4ED8", "#EFF6FF", "R² 0,869 · MAE 3,90"),
                (m4, "SERAT PANGAN", ser, "#0F766E", "#F0FDFA", "R² 0,529 · MAE 0,59"),
            ]
            for col_m, lbl, val, accent, pill_bg, badge_txt in macro_specs:
                with col_m:
                    st.markdown(
                        f"""
                        <div class="np-macro-card" style="border-top-color:{accent};">
                            <div class="np-macro-lbl">{lbl}</div>
                            <div class="np-macro-val">{val:,.2f} g</div>
                            <span class="np-pill" style="background:{pill_bg};color:{accent};">{badge_txt}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

            v1, v2 = st.columns(2, gap="medium")
            # Viz 1: Atwater Energy Distribution
            with v1:
                kcal_fat = lem * 9.0
                kcal_pro = pro * 4.0
                kcal_carb = kar * 4.0
                kcal_tot = kcal_fat + kcal_pro + kcal_carb
                p_fat = (kcal_fat / kcal_tot * 100.0) if kcal_tot > 0 else 0.0
                p_pro = (kcal_pro / kcal_tot * 100.0) if kcal_tot > 0 else 0.0
                p_carb = (kcal_carb / kcal_tot * 100.0) if kcal_tot > 0 else 0.0

                st.markdown(
                    f"""
                    <div class="np-card">
                        <div style="font-size:15px;font-weight:700;color:#14171A;">Distribusi Energi Makronutrisi</div>
                        <div style="font-size:12px;color:#76808A;margin-top:2px;">Proporsi kalori berbasis Hukum Atwater (9 / 4 / 4 kcal/g)</div>
                        <div class="np-stacked-bar">
                            <div style="width:{p_fat:.1f}%;background:#C2410C;"></div>
                            <div style="width:{p_pro:.1f}%;background:#1B6B4A;"></div>
                            <div style="width:{p_carb:.1f}%;background:#1D4ED8;"></div>
                        </div>
                        <div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #F1EFEA;font-size:13px;">
                            <span><span style="color:#C2410C;">●</span> Lemak ({lem:.2f} g × 9)</span>
                            <b>{kcal_fat:.1f} kcal ({p_fat:.1f}%)</b>
                        </div>
                        <div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #F1EFEA;font-size:13px;">
                            <span><span style="color:#1B6B4A;">●</span> Protein ({pro:.2f} g × 4)</span>
                            <b>{kcal_pro:.1f} kcal ({p_pro:.1f}%)</b>
                        </div>
                        <div style="display:flex;justify-content:space-between;padding:6px 0;font-size:13px;">
                            <span><span style="color:#1D4ED8;">●</span> Karbohidrat ({kar:.2f} g × 4)</span>
                            <b>{kcal_carb:.1f} kcal ({p_carb:.1f}%)</b>
                        </div>
                        <div style="font-size:11px;color:#76808A;margin-top:10px;">
                            Total Atwater {kcal_tot:.1f} kcal · Selisih minor wajar karena 5 target diprediksi independen.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Viz 2: Normalized Feature Proportions (Set A)
            with v2:
                other_share = float(X_input["other_ingredients_share"].iloc[0]) * 100.0
                bars_html = ""
                for idx, (code, gram) in enumerate(st.session_state.recipe_items[:4]):
                    meta = KAMUS_BY_CODE.get(code, {})
                    short_name = str(meta.get("Ingredient description", f"#{code}"))[:34]
                    pct = (gram / total_g * 100.0) if total_g > 0 else 0.0
                    c = BAR_COLORS[idx % len(BAR_COLORS)]
                    bars_html += f"""
                        <div style="margin-bottom:10px;">
                            <div style="display:flex;justify-content:space-between;font-size:12px;">
                                <span style="color:#14171A;font-weight:500;">{short_name}</span>
                                <span style="color:{c};font-weight:700;">{pct:.1f}%</span>
                            </div>
                            <div class="np-ing-bar-bg">
                                <div style="width:{min(pct, 100):.1f}%;height:100%;background:{c};border-radius:99px;"></div>
                            </div>
                        </div>
                    """
                bars_html += f"""
                    <div style="margin-top:6px;">
                        <div style="display:flex;justify-content:space-between;font-size:12px;color:#76808A;">
                            <span>Bahan langka (other_ingredients_share)</span>
                            <b>{other_share:.1f}%</b>
                        </div>
                        <div class="np-ing-bar-bg">
                            <div style="width:{min(other_share, 100):.1f}%;height:100%;background:#94A3B8;border-radius:99px;"></div>
                        </div>
                    </div>
                """
                st.markdown(
                    f"""
                    <div class="np-card">
                        <div style="font-size:15px;font-weight:700;color:#14171A;">Proporsi Fitur Bahan (Set A)</div>
                        <div style="font-size:12px;color:#76808A;margin:2px 0 14px 0;">Bobot ternormalisasi (total = 1,00) yang masuk ke model</div>
                        {bars_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                """
                <div class="np-footer-strip">
                    <b style="color:#14171A;">Catatan Metodologi & Validasi Model (Fase 2 — CP2):</b>
                    Estimasi berbasis proporsi bahan mentah tanpa faktor perubahan kadar air pemasakan
                    (<i>moisture change</i>) · Model: <b>Random Forest Regressor</b> · 5-Fold GroupKFold R² <b>0,739</b> · Mean nMAE <b>0,229</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

# ===========================================================================
# TAB 2: EVALUASI MODEL
# ===========================================================================
with tab_eval:
    st.markdown(
        "<h3 style='color:#14171A;margin-bottom:4px;'>Perbandingan Performa Tiga Model Regresi (Set A — 396 Fitur)</h3>"
        "<p style='color:#525B65;font-size:14px;'>Evaluasi adil pada Test Set (n = 1.087) dan 5-Fold GroupKFold CV berbasis <code>comp_group</code>.</p>",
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

# ===========================================================================
# TAB 3: TENTANG DATASET & TIM
# ===========================================================================
with tab_about:
    st.markdown(
        """
        ### Tentang NutriPredict
        **NutriPredict** adalah proyek Capstone **Track A — Predictive Modeling (Multi-Target Regression)**
        dari **Kelompok 7 — Celerates Acceleration Mastery Program (CAMP) Batch 5 (DSGA)**.

        - **Dataset:** USDA Food and Nutrient Database for Dietary Studies (**FNDDS 2021–2023**)
        - **Populasi Akhir:** 5.431 makanan unik, 1.728 bahan mentah hasil perataan resep bersarang (7 iterasi, kekekalan massa $4,55 \\times 10^{-13}$ g)
        - **Skema Fitur Utama (Set A — 396 fitur):** 222 proporsi bahan utama + 1 `other_ingredients_share` + 2 fitur struktural (`n_ingredients`, `total_weight_g`) + 171 kategori WWEIA
        - **Model Terpilih:** **Random Forest Regressor** (unggul 5/5 target MAE, mean $R^2$ test **0,769**, $R^2$ tanpa kembaran **0,732**, 5-Fold `GroupKFold` CV **0,739**)

        ### Tim Pengembang (Kelompok 7 — Mentor: Angga)
        | No | Nama Anggota | Role / Jabatan |
        |---|---|---|
        | 1 | Samudra Tsalasa Putra | PIC (Project Lead) |
        | 2 | Eka Lidya Rahmadini | Data Engineer |
        | 3 | Dwi Aura Ningrum | Data Analyst |
        | 4 | Anavalis Ridho Abdee N | Machine Learning Engineer 1 (ML-01) |
        | 5 | Hany Nadya Fairuz | Machine Learning Engineer 2 (ML-02) |
        | 6 | Selsa Trikartika | App Developer |
        """
    )
