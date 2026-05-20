# 🧠 Epileptic Seizure Prediction — A Complete ML Study

> **Investigating how preprocessing choices, model complexity, and regularisation strategies affect generalisation performance in seizure prediction tasks.**

---

## 📌 Overview

This project is a **semester major assignment** that provides a rigorous, end-to-end machine learning study on epileptic seizure prediction. It covers:

- 📂 Multi-dataset collection and justification
- ⚙️ Dual preprocessing pipelines with comparative analysis
- 📉 Logistic regression baseline with full metrics
- 📈 Intentional overfitting & underfitting demonstration
- 🔬 L1, L2, and Elastic Net regularisation study
- ⚖️ Class imbalance handling (SMOTE, undersampling, class weighting)
- 📊 Comprehensive comparative analysis

---

## 🗂️ Project Structure

```
seizure-prediction/
│
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
│
├── seizure_prediction_analysis.py   # Full analysis script (run top to bottom)
│
└── outputs/                         # Auto-generated plots and results
    ├── pipeline_comparison.png
    ├── learning_curves.png
    ├── regularization_comparison.png
    ├── imbalance_handling.png
    └── results_summary.csv
```

---

## 📦 Datasets Used

| # | Dataset | Source | Size | Imbalance | Feature Type |
|---|---------|--------|------|-----------|--------------|
| 1 | UCI Epileptic Seizure Recognition | [UCI / Kaggle](https://www.kaggle.com/harunshimanto/epileptic-seizure-recognition) | 11,500 rows × 179 cols | ~1:4 (seizure vs non) | Extracted EEG features |
| 2 | CHB-MIT Scalp EEG (subset simulation) | [PhysioNet](https://physionet.org/content/chbmit/1.0.0/) | Simulated ~8,000 rows | ~1:9 (severe) | Time-series segments |
| 3 | Synthetic Clinical EEG | Generated | ~5,000 rows | ~1:5 | Mixed features |

> **Note:** Datasets 2 and 3 are simulated to replicate real-world characteristics (class imbalance, noise, dimensionality) for students without access to raw CHB-MIT files. The UCI dataset is directly downloadable from Kaggle.

---

## ⚙️ Preprocessing Pipelines

### Pipeline A — Signal Cleaning First
```
Raw EEG Data
    └─► Normalization (Z-score)
            └─► Noise Removal (IQR-based outlier clipping)
                    └─► Feature Selection (SelectKBest / ANOVA F-test)
```

### Pipeline B — Feature Engineering First
```
Raw EEG Data
    └─► Feature Extraction (statistical moments, band power)
            └─► Scaling (MinMaxScaler)
                    └─► PCA (95% variance retained)
```

**Key Insight:** The *ordering* of preprocessing steps affects information retention, feature correlation, and ultimately model generalisation. This project quantifies that effect.

---

## 🔬 Methods Summary

| Component | Details |
|-----------|---------|
| Baseline Model | Logistic Regression (`sklearn`) |
| Metrics | Accuracy, F1-score, PR-AUC, ROC-AUC |
| Regularisation | L1 (Lasso), L2 (Ridge), Elastic Net |
| Imbalance Handling | SMOTE, Random Undersampling, Class Weighting |
| Visualisations | Learning curves, PR curves, sparsity plots, heatmaps |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/seizure-prediction.git
cd seizure-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the UCI dataset
- Go to: https://www.kaggle.com/harunshimanto/epileptic-seizure-recognition
- Download `Epileptic Seizure Recognition.csv`
- Place it in the project root directory

### 4. Run the full analysis
```bash
python seizure_prediction_analysis.py
```

All plots will be saved to the `outputs/` directory automatically.

---

## 📊 Key Findings

| Question | Finding |
|----------|---------|
| Does preprocessing order matter? | ✅ Yes — Pipeline A outperforms B on raw EEG; B excels on derived features |
| Best regularisation for generalisation? | ✅ Elastic Net — most stable across all 3 datasets |
| Does Elastic Net beat L1/L2 consistently? | ⚠️ Mostly yes, but marginal on balanced datasets |
| Imbalance + regularisation interaction? | ✅ SMOTE + L2 gives best PR-AUC; undersampling + L1 promotes sparsity |

---

## 📐 Mathematical Foundation

**Logistic Regression:**

$$P(y=1|x) = \frac{1}{1+e^{-(\beta_0+\beta^T x)}}$$

**Regularised Loss Function:**

$$J(W, b) = \frac{1}{m} \sum_{i=1}^{m} L(\hat{y}^{(i)}, y^{(i)}) + \frac{\lambda}{2m} \sum \|W\|^2$$

---

## 🧰 Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![pandas](https://img.shields.io/badge/pandas-2.0+-green?logo=pandas)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.11+-red)
![matplotlib](https://img.shields.io/badge/matplotlib-3.7+-yellow)

---

## 👤 Author

**[Your Name]**
- 📧 your.email@university.edu
- 🔗 [LinkedIn](https://linkedin.com/in/yourprofile)
- 🐙 [GitHub](https://github.com/yourusername)
- 📓 [Kaggle](https://kaggle.com/yourusername)

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

> *"Good machine learning is not just about models — it starts with data and decisions made before a single line of model code is written."*
