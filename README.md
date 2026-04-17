# Interpretable ML for Breast Cancer Classification

A hybrid deep learning and machine learning project that classifies breast cancer as **malignant** or **benign** while providing interpretability into model decisions — making predictions transparent and trustworthy for medical use.

---

## What This Project Does

Breast cancer is one of the most common cancers worldwide. Early and accurate classification is critical. This project:

- Trains ML and DL models to classify tumors as malignant or benign
- Applies **interpretability techniques** (like SHAP, LIME, or Grad-CAM) to explain *why* a model made a prediction
- Combines the accuracy of deep learning with the explainability needed in healthcare

---

## Dataset

Uses the **Wisconsin Breast Cancer Dataset (WBCD)** — a well-known benchmark dataset containing features computed from digitized images of fine needle aspirate (FNA) of breast masses.

- **Features**: radius, texture, perimeter, area, smoothness, compactness, concavity, symmetry, fractal dimension (mean, worst, standard error)
- **Target**: Malignant (1) / Benign (0)
- **Samples**: 569 instances, 30 features

---

## Models Used

### Machine Learning
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

### Deep Learning
- Feedforward Neural Network (FNN) built with TensorFlow / Keras

---

## Interpretability Methods

| Method | Used For |
|--------|----------|
| **SHAP** (SHapley Additive exPlanations) | Feature importance across all models |
| **LIME** | Local explanation for individual predictions |
| **Feature Importance Plots** | Tree-based model visualization |
| **Grad-CAM** *(if imaging data)* | Gradient-based visual explanation for CNNs |

These tools answer: *"Which features drove this specific prediction?"*

---

## Project Structure

```
├── data/
│   └── breast_cancer.csv
├── notebooks/
│   ├── EDA.ipynb
│   ├── ML_models.ipynb
│   └── DL_model.ipynb
├── models/
│   └── saved model files
├── interpretability/
│   ├── shap_analysis.py
│   └── lime_analysis.py
├── utils/
│   └── preprocessing.py
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/your-username/Interpretable-ML-Breast-Cancer.git
cd Interpretable-ML-Breast-Cancer

# Install dependencies
pip install -r requirements.txt

# Run notebooks
jupyter notebook
```

---

## Requirements

```
numpy
pandas
scikit-learn
tensorflow
xgboost
shap
lime
matplotlib
seaborn
jupyter
```

---

## Results (Example)

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Logistic Regression | ~96% | ~0.96 |
| Random Forest | ~97% | ~0.97 |
| SVM | ~98% | ~0.98 |
| Neural Network | ~98% | ~0.98 |

> Metrics may vary based on train/test split and hyperparameters.

---

## Why Interpretability Matters Here

In medical AI, a model that says *"this is malignant"* isn't enough. Doctors need to know **why**. Interpretability methods bridge the gap between black-box accuracy and clinical trust — making this project suitable as a foundation for real-world healthcare decision support.

---

## License

MIT License
