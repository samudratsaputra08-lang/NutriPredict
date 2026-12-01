# NutriPredict - Food Nutrition Prediction

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Project Overview

**NutriPredict** adalah aplikasi prediksi kandungan nutrisi makanan berbasis Machine Learning yang menggunakan komposisi bahan sebagai input. Project ini merupakan Capstone Project Data Science & General Analytics Batch 5 - Track A: Predictive Modeling.

### 🎯 Objective

Mengembangkan model Machine Learning berbasis regresi yang mampu memprediksi kandungan nutrisi makanan berdasarkan jenis, jumlah, dan proporsi komposisi bahan penyusunnya.

### 🥗 Target Nutrisi

Model memprediksi 5 kandungan nutrisi utama:
1. **Energy (Calories)** - kcal
2. **Protein** - g
3. **Total Fat** - g
4. **Carbohydrate** - g
5. **Dietary Fiber** - g

## 📊 Dataset

**Primary Dataset**: USDA FoodData Central - FNDDS 2021-2023
- **Source**: [USDA FoodData Central](https://fdc.nal.usda.gov/download-datasets/)
- **Documentation**: [FNDDS 2021-2023 Documentation](https://www.ars.usda.gov/ARSUserFiles/80400530/pdf/fndds/2021_2023_FNDDS_Doc.pdf)

**Supporting Dataset**: USDA Foundation Foods (optional reference)

## 🧠 Machine Learning Models

Eksperimen menggunakan 3 algoritma regresi:
1. **Linear Regression** - Baseline model
2. **Random Forest Regressor** - Non-linear pattern learning
3. **XGBoost Regressor** - Gradient boosting optimization

### Evaluation Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## 🛠️ Tech Stack

- **Language**: Python 3.9+
- **ML Framework**: scikit-learn, XGBoost
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn, plotly
- **Application**: Streamlit
- **Deployment**: Streamlit Cloud
- **Experimentation**: Google Colab / Jupyter Notebook

## 📁 Project Structure

```
project-stupen/
├── app.py                          # Streamlit multi-page application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .gitignore                      # Git exclusion rules
├── .env.example                    # Environment variables template
│
├── data/
│   ├── raw/                        # FNDDS original dataset
│   ├── processed/                  # Cleaned and processed data
│   └── README.md                   # Data usage guide
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── data_loader.py              # FNDDS data loading
│   ├── preprocessing.py            # Data cleaning & transformation
│   ├── feature_engineering.py      # Ingredient composition encoding
│   ├── model_training.py           # Model training pipeline
│   ├── evaluation.py               # Model evaluation & metrics
│   ├── baseline.py                 # Baseline nutrition calculation
│   └── prediction.py               # Prediction pipeline
│
├── models/                         # Trained models (.pkl)
├── assets/                         # Images and static files
├── docs/                           # Project documentation
└── tests/                          # Unit tests
```

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.9 or higher
pip (Python package manager)
```

### Installation

1. Clone repository
```bash
git clone <repository-url>
cd project-stupen
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Download FNDDS dataset
- Download from [USDA FNDDS 2021-2023](https://www.ars.usda.gov/nea/bhnrc/fsrg)
- Extract to `data/raw/`

4. Run data preprocessing
```bash
jupyter notebook notebooks/02_data_preprocessing.ipynb
```

5. Train models
```bash
jupyter notebook notebooks/04_model_training.ipynb
```

6. Run Streamlit application
```bash
streamlit run app.py
```

## 👥 Team Members

**Kelompok 7 - Data Science & General Analytics Batch 5**

| Role | Name | Responsibilities |
|------|------|------------------|
| **Project Manager & PIC** | Samudra Tsalasa Putra | Project coordination, code review, system integration, final documentation |
| **Data Engineer** | Eka Lidya Rahmadini | FNDDS data extraction, table relations, data dictionary |
| **Data Analyst** | Dwi Eka Ningrum | Data cleaning, feature engineering, EDA & visualization |
| **ML Engineer 1** | Anavalis Ridho Abdee N | Linear Regression, Random Forest, hyperparameter tuning |
| **ML Engineer 2** | Hany Nadya Fairuz | XGBoost, model evaluation, baseline comparison, model selection |
| **Application Developer** | Selsa Trikartika | Streamlit UI, model integration, visualization, deployment |

## 📅 Project Timeline

| Phase | Checkpoint | Period | Status |
|-------|------------|--------|--------|
| **Charter & Preparation** | Charter | Nov 1-13, 2026 | ✅ In Progress |
| **Data Collection & EDA** | CP1 | Nov 14-20, 2026 | ⏳ Pending |
| **Modeling & Evaluation** | CP2 | Nov 21-30, 2026 | ⏳ Pending |
| **Streamlit Application** | CP3 | Dec 1-15, 2026 | ⏳ Pending |
| **Finalization & Submission** | Submit | Dec 16-18, 2026 | ⏳ Pending |

## 📚 Documentation

Detailed documentation available in `docs/`:
- [Team Roles](docs/TEAM_ROLES.md)
- [Task Assignment](docs/TASK_ASSIGNMENT.md)
- [Task Board](docs/TASK_BOARD.md)
- [Project Timeline](docs/PROJECT_TIMELINE.md)
- [Contribution Guide](docs/CONTRIBUTION_GUIDE.md)
- [Data Dictionary](docs/DATA_DICTIONARY.md)
- [Methodology](docs/METHODOLOGY.md)
- [System Flow](docs/SYSTEM_FLOW.md)

## 🔗 Links

- **Streamlit App**: [Coming Soon]
- **Google Colab**: [Coming Soon]
- **Presentation Slides**: [Coming Soon]
- **Video Demo**: [Coming Soon]

## 📝 License

This project is part of Celerates CAMP Batch 5 Data Science & General Analytics Capstone Project.

## 🙏 Acknowledgments

- **Mentor**: Angga
- **Dataset**: USDA FoodData Central
- **Program**: Celerates CAMP Batch 5 DSGA
