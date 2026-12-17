# NutriPredict — Prediksi Kandungan Nutrisi Makanan

[![Python](https://img.shields.io/badge/Python-3.11+-1B6B4A.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-1B6B4A.svg)](https://share.streamlit.io/deploy?repository=samudratsaputra08-lang/NutriPredict&branch=main&mainModule=app.py)
[![Dataset](https://img.shields.io/badge/Dataset-USDA%20FNDDS%202021--2023-14171A.svg)](https://www.ars.usda.gov/nea/bhnrc/fsrg)

**NutriPredict** adalah aplikasi prediksi kandungan nutrisi makanan berbasis *Machine Learning* regresi multi-target (**Track A — Predictive Modeling**) yang dikembangkan oleh **Kelompok 7 — Celerates Acceleration Mastery Program (CAMP) Batch 5 (DSGA)**.

Model memprediksi **5 kandungan makronutrisi per 100 gram *edible portion*** berdasarkan proporsi komposisi bahan mentah dan kategori makanan WWEIA menggunakan dataset resmi **USDA FNDDS 2021–2023**:
1. **Energi / Kalori** (`kcal`)
2. **Protein** (`g`)
3. **Lemak Total** (`g`)
4. **Karbohidrat** (`g`)
5. **Serat Pangan** (`g`)

---

## Arsitektur Pipeline & Pemodelan

```mermaid
flowchart LR
    Data["USDA FNDDS 2021-2023 (5.431 Makanan & 1.728 Bahan)"] --> Flatten["Perataan Resep Bersarang (Konvergen 7 Iterasi)"]
    Flatten --> Feat["Rekayasa Fitur Set A (396 Fitur Komposisi + WWEIA)"]
    Feat --> Split["Split 80/20 Stratified + 5-Fold GroupKFold"]
    Split --> Train["Komparasi 3 Model (Linear, Random Forest, XGBoost)"]
    Train --> Best["Random Forest Regressor (Mean R2 0.769, nMAE 0.229)"]
    Best --> App["Aplikasi Streamlit (Prediksi 5 Makronutrisi)"]
```

---

## Ringkasan Metodologi & Hasil Fase 1–2

- **Populasi Data:** 5.431 makanan unik dan 1.728 bahan mentah unik hasil perataan resep bersarang (*iterative nested recipe flattening*, konvergen 7 iterasi, selisih kekekalan massa maks $4,55 \times 10^{-13}\text{ g}$).
- **Skema Fitur Utama (Set A — 396 fitur komposisi murni):** 222 proporsi bahan utama ($\ge 20$ makanan), 1 `other_ingredients_share` (1.506 bahan langka), 2 fitur struktural (`n_ingredients`, `total_weight_g`), dan 171 *one-hot* kategori WWEIA.
- **Validasi Anti-Data Leakage:** Split 80/20 *stratified* (4.344 train / 1.087 test), 9 pemeriksaan integritas lolos, validasi silang **5-Fold `GroupKFold`** berbasis `comp_group`, dan uji sensitivitas pada 829 makanan uji tanpa kembaran komposisi.

### Perbandingan Tiga Model Regresi (Set A — Test Set $n = 1.087$)

| Model | Mean $R^2$ Test | $R^2$ Tanpa Kembaran | $R^2$ CV GroupKFold | Mean nMAE | Menang ($R^2$) | Menang (MAE) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Linear Regression | 0,754 | 0,724 | 0,475 | 0,257 | 2/5 | 0/5 | Baseline |
| **Random Forest Regressor** | **0,769** | **0,732** | **0,739** | **0,229** | **2/5** | **5/5** | **Model Terbaik (Deploy)** |
| XGBoost Regressor (tuned) | 0,757 | 0,728 | 0,733 | 0,275 | 1/5 | 0/5 | Pembanding |

---

## Menjalankan Secara Lokal

```bash
git clone https://github.com/samudratsaputra08-lang/NutriPredict.git
cd NutriPredict
pip install -r requirements.txt
streamlit run app.py
```

---

## Progres & Timeline Proyek (Sinkron dengan Notion)

| Tahap | Checkpoint | Periode | Status |
|---|---|---|---|
| Fase 0 — Charter & Persiapan | Charter | 1–13 November 2026 | Selesai (Done) |
| Fase 1 — Data Collection, Preprocessing & EDA | CP1 | 14–20 November 2026 | Selesai (Done) |
| Fase 2 — Modeling & Evaluation | CP2 | 21–30 November 2026 | Selesai (Done) |
| Fase 3 — Streamlit Application & Deployment | CP3 | 1–15 Desember 2026 | Selesai (Done) |
| Fase 4 — Finalization & Submission | Submit | 16–18 Desember 2026 | Selesai (Done) |

---

## Tim Pengembang (Kelompok 7 — Mentor: Kak Angga Saputra)

| No | Nama Anggota | Role / Jabatan | Tanggung Jawab Utama |
|---:|---|---|---|
| 1 | Samudra Tsalasa Putra | PIC (Project Lead) | Koordinasi, timeline, GitHub, review, integrasi, & finalisasi laporan |
| 2 | Eka Lidya Rahmadini | Data Engineer | Download FNDDS 2021–2023, pemetaan relasi tabel, & Data Dictionary |
| 3 | Dwi Aura Ningrum | Data Analyst | Cleaning, perataan resep bersarang, feature engineering, & EDA |
| 4 | Anavalis Ridho Abdee N | Machine Learning Engineer 1 (ML-01) | Verifikasi anti-leakage, GroupKFold, Linear Regression & Random Forest |
| 5 | Hany Nadya Fairuz | Machine Learning Engineer 2 (ML-02) | XGBoost baseline & tuning, komparasi 3 model, & artefak inferensi |
| 6 | Selsa Trikartika | App Developer | Aplikasi Streamlit, integrasi model, pengujian, & deployment |

---

## Tautan Proyek (Google Drive, YouTube & Notion)

- **Aplikasi Publik (Streamlit Cloud):** [https://nutri-predict.streamlit.app](https://nutri-predict.streamlit.app)
- **Desain UI/UX Resmi (Figma):** [NutriPredict_UI — Desktop 1440px & Mobile 390px](https://www.figma.com/design/8ntoZMcdB98KS8MkQ8OEhn) ([Dokumentasi & Pratinjau](docs/FIGMA_DESIGN.md))
- **Video Presentasi Final Project (YouTube):** [https://youtu.be/lOIv_B1UpKw?is=PJm_AhLFedGY8IRD](https://youtu.be/lOIv_B1UpKw?is=PJm_AhLFedGY8IRD)
- **Laporan Tugas Akhir (PDF):** [1_Laporan_Tugas_Akhir_NutriPredict_Kelompok7.pdf](https://drive.google.com/file/d/12fRap-DmH7PolgLXttK5xMm6rcy9irDc/view)
- **Folder Hasil Final Project (Google Drive):** [Hasil_Final_Project_Kelompok7_NutriPredict](https://drive.google.com/drive/folders/1IDlQvPeINEtu7akcIE5vZwSgF8H_HCEQ)
- **Notebook Google Colab (Fase 1–3 + Asisten Resep AI Gemini):** [FinalProject_FNDDS_Kelompok7.ipynb](https://colab.research.google.com/drive/1-4Na44Q2b4Xw5_Y556XpSMa5qiLYE-Zc)
- **Folder Arsip (`Project-Akhir`):** [Google Drive — Project-Akhir](https://drive.google.com/drive/folders/18AxqqsRYwOnCfReP5tfQPAMcV-N1SeIw)
- **Workspace Notion Tim:** [Kelompok 7 - Final Project (Notion)](https://app.notion.com/p/d03d29a2535583e982e3019566d626c5)
- **Deploy 1-Klik Streamlit Cloud:** [Deploy NutriPredict](https://share.streamlit.io/deploy?repository=samudratsaputra08-lang/NutriPredict&branch=main&mainModule=app.py)
