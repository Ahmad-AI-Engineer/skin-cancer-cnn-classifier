# Skin Cancer CNN Classifier — Benign vs Malignant

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://tensorflow.org)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-blue?logo=kaggle)](https://kaggle.com/ahmadaiengineer)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> CNN-based binary image classifier for skin cancer detection (Benign vs Malignant).
> Part of my AI Engineering portfolio — demonstrating deep learning + medical imaging alongside LLM/RAG systems.

---

## Problem Statement

Classify dermoscopy images as **Benign** or **Malignant** skin lesions using Convolutional Neural Networks.
Early detection of malignant lesions is critical — this model aims to assist dermatologists.

---

## Dataset

| Split | Benign | Malignant | Total |
|-------|--------|-----------|-------|
| Train | 1,440 | 1,197 | 2,637 |
| Test | 360 | 300 | 660 |
| **Total** | **1,800** | **1,497** | **3,297** |

Source: [ISIC Archive](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) | Image size: 224×224 px

---

## CNN Architecture

```
Input (224×224×3)
  → Conv2D(32) + BN + Conv2D(32) + MaxPool + Dropout(0.25)
  → Conv2D(64) + BN + Conv2D(64) + MaxPool + Dropout(0.25)
  → Conv2D(128) + BN + Conv2D(128) + MaxPool + Dropout(0.4)
  → GlobalAveragePooling2D
  → Dense(256) + BN + Dropout(0.5)
  → Dense(1, sigmoid)   ← Binary output
```

| Layer | Params |
|-------|--------|
| Total params | ~3.5M |
| Trainable | ~3.5M |
| Optimizer | Adam (lr=0.001) |
| Loss | Binary Crossentropy |
| Metrics | Accuracy, AUC |

---

## Training

| Setting | Value |
|---------|-------|
| Epochs | 25 (EarlyStopping) |
| Batch size | 32 |
| Augmentation | Rotation, H-flip, Zoom, Shift |
| Callbacks | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |

---

## Project Structure

```
skin-cancer-cnn-classifier/
├── src/
│   └── skin_cancer_cnn.py          # Clean modular script
├── notebooks/
│   └── Skin_Cancer_CNN.ipynb       # Full notebook with outputs
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/Ahmad-AI-Engineer/skin-cancer-cnn-classifier.git
cd skin-cancer-cnn-classifier
pip install -r requirements.txt
python src/skin_cancer_cnn.py
```

---

## Kaggle Notebook

Run this notebook directly on Kaggle with GPU:
🔗 [Kaggle Notebook](https://kaggle.com/code/ahmadaiengineer/skin-cancer-cnn-classifier-benign-vs-malignant)

---

## Author

**Muhammad Ahmad** | AI Engineer | MS Artificial Intelligence — Superior University Lahore
GitHub: [Ahmad-AI-Engineer](https://github.com/Ahmad-AI-Engineer) | Kaggle: [ahmadaiengineer](https://kaggle.com/ahmadaiengineer)
