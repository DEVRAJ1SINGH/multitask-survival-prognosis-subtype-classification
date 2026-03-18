# 🧬 Multi-Task Survival Prognosis & Subtype Classification

This repository contains a Deep Learning framework designed to perform **Multi-Task Learning (MTL)** on breast cancer genomic data. By using a shared feature representation, the model simultaneously optimizes for two distinct clinical objectives: **Subtype Classification** and **Survival Regression**.

## 🚀 Key Features
- **Multi-Task Architecture**: Implements a shared "trunk" for feature extraction with task-specific "heads" for classification and regression.
- **Genomic Integration**: Processes high-dimensional RNA and mutation data from the METABRIC dataset.
- **Joint Optimization**: Uses a weighted combination of Cross-Entropy and Mean Squared Error (MSE) losses.

## 🏗️ Model Architecture
The network is designed with a **Hard Parameter Sharing** approach:

1. **Shared Encoder**: Two fully connected layers (512, 128 units) with ReLU activation and Dropout (0.3).
2. **Classification Head**: Output layer for `pam50 + claudin-low` subtypes.
3. **Prognosis Head**: Regression layer with Sigmoid activation to predict `overall_survival_months`.



## 📊 Evaluation Metrics
The model is evaluated using a dual-metric system:
- **Classification**: Precision, Recall, F1-Score, and Confusion Matrix.
- **Survival Prognosis**: R-Squared (R²) Score and Mean Squared Error (MSE).

## 🛠️ Setup & Installation
1. **Clone the Repo**:
   `git clone https://github.com/DEVRAJ1SINGH/multitask-survival-prognosis-subtype-classification.git`
2. **Install Dependencies**:
   `pip install -r requirements.txt`
3. **Dataset**: 
   The dataset used in this project is the **METABRIC (Molecular Taxonomy of Breast Cancer International Consortium)** dataset. You can download it here:
   - [METABRIC on Kaggle](https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric)
   - Place the `METABRIC_RNA_Mutation.csv` file inside the root directory before running the notebook.
