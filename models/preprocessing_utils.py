"""Utilitas preprocessing & inferensi untuk aplikasi Streamlit (Final Project Kelompok 7, USDA FNDDS 2021-2023).

Contoh pemakaian di Streamlit:
    import joblib
    from preprocessing_utils import build_features, predict_nutrition
    art   = joblib.load("preprocessing_artifacts.joblib")
    model = joblib.load("model_terbaik.joblib")
    X     = build_features([(1001, 10), (2047, 0.5)], art, category=None)   # (kode bahan, gram)
    hasil = predict_nutrition(X, model)                                      # {'kalori': .., 'protein': .., ...} per 100 g
"""
import numpy as np
import pandas as pd


def build_features(ingredients, artifacts, category=None):
    """Bentuk 1 baris fitur Set A dari daftar bahan.

    ingredients : list of (ingredient_code:int, gram:float). Kode yang sama dijumlahkan.
                  Kode yang tidak dikenal / jarang (< 20 makanan) masuk ke 'other_ingredients_share'.
                  Gunakan kode bahan MENTAH (bukan Food code makanan lain).
    category    : nomor kategori WWEIA (int) atau None (semua kolom kategori = 0).
    """
    cols = artifacts['feature_columns']
    row = dict.fromkeys(cols, 0.0)
    agg = {}
    for code, gram in ingredients:
        gram = float(gram)
        if gram <= 0:
            continue
        agg[int(code)] = agg.get(int(code), 0.0) + gram
    if not agg:
        raise ValueError('Daftar bahan kosong atau semua gram <= 0.')
    total = sum(agg.values())
    peta = artifacts['ingredient_to_column']
    for code, gram in agg.items():
        kol = peta.get(code, artifacts['other_column'])
        if kol not in row:
            kol = artifacts['other_column']
        row[kol] += gram / total
    row['n_ingredients'] = float(len(agg))
    row['total_weight_g'] = float(total)
    if category is not None:
        kol_kat = f'cat_{int(category)}'
        if kol_kat in row:
            row[kol_kat] = 1.0
    return pd.DataFrame([row], columns=cols)


def predict_nutrition(X, model_bundle):
    """Prediksi 5 nutrisi (per 100 g), dipotong >= 0. X = DataFrame hasil build_features (boleh banyak baris)."""
    X = X[model_bundle['features']]
    out = {t: np.clip(m.predict(X), model_bundle.get('clip_min', 0.0), None) for t, m in model_bundle['models'].items()}
    return {t: (float(v[0]) if len(v) == 1 else v) for t, v in out.items()}
