# Hybrid Deep Feature Extraction and Gradient Boosting for Product Defect Detection

## Project Overview

This project implements an automated system to detect defective products from images using a **hybrid approach** combining **deep feature extraction** and **gradient boosting classifiers**. The system extracts high-level visual embeddings from a pretrained ResNet-50 and uses XGBoost and Random Forest for binary classification of product images as **Good** or **Defective**.

**Key Objective:** Reduce manual inspection errors and improve throughput in quality control by leveraging deep learning representations and classical machine learning models.

---

## Methodology

### 1. Image Preprocessing and Augmentation

- Resized images to 224x224 pixels
- Applied standard augmentations (flips, rotations, brightness adjustment) to improve generalization
- Normalized pixel values for compatibility with ResNet-50

### 2. Feature Extraction with ResNet-50

- Used **pretrained ResNet-50** (ImageNet weights) with **Global Average Pooling** to generate **2048-dimensional embeddings**
- The CNN layers were **frozen** to prevent overfitting on the small dataset (~5,000 images)

### 3. Classification with XGBoost / Random Forest

- Trained classifiers on the embeddings for **binary classification**
- Optimized hyperparameters using **RandomizedSearchCV**
- Handled class imbalance and controlled overfitting with early stopping and regularization

### 4. Evaluation Metrics

- **ROC-AUC:** Measures model ranking capability across thresholds
- **Precision:** Fraction of predicted defects that are correct
- **Recall:** Fraction of actual defects correctly identified
- **F1-Score:** Harmonic mean of precision and recall
- **Threshold Tuning:** Optimal decision threshold selected to maximize F1-score

---

## Tech Stack

- Python 3.x
- TensorFlow / Keras (ResNet-50 embeddings)
- XGBoost, scikit-learn
- NumPy, Pandas, Matplotlib, Seaborn

---

## Results

- **Accuracy:** 81.6% on test set
- **ROC-AUC:** ~0.86 (indicates strong class separation)

---
