# -*- coding: utf-8 -*-
"""
Skin Cancer CNN Classifier — Benign vs Malignant
=================================================
Author  : Muhammad Ahmad  |  AI Engineer
GitHub  : https://github.com/Ahmad-AI-Engineer
Kaggle  : https://kaggle.com/ahmadaiengineer
Dataset : ISIC - Skin Cancer: Malignant vs. Benign (3,297 images)
Task    : Binary Medical Image Classification
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import random
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

print(f"TensorFlow: {tf.__version__}")
print(f"GPU: {tf.config.list_physical_devices('GPU')}")

# ── Paths ──────────────────────────────────────────────
KAGGLE = os.path.exists('/kaggle/input')
if KAGGLE:
    BASE      = '/kaggle/input/skin-cancer-malignant-vs-benign'
    TRAIN_DIR = os.path.join(BASE, 'train')
    TEST_DIR  = os.path.join(BASE, 'test')
else:
    TRAIN_DIR = 'data/train'
    TEST_DIR  = 'data/test'

CLASSES    = ['benign', 'malignant']
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
SEED       = 42

# ── Data Info ──────────────────────────────────────────
print("\n📂 Dataset:")
counts = {}
for split, path in [('Train', TRAIN_DIR), ('Test', TEST_DIR)]:
    counts[split] = {}
    for cls in CLASSES:
        n = len(os.listdir(os.path.join(path, cls)))
        counts[split][cls] = n
        print(f"  {split}/{cls}: {n}")
    print(f"  → Total: {sum(counts[split].values())}")

# ── EDA ────────────────────────────────────────────────
def run_eda():
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    fig.suptitle('Sample Images — Benign vs Malignant', fontsize=16, fontweight='bold')
    for row, cls in enumerate(CLASSES):
        cls_path = os.path.join(TRAIN_DIR, cls)
        images = random.sample(os.listdir(cls_path), 5)
        for col, img_name in enumerate(images):
            img = Image.open(os.path.join(cls_path, img_name)).resize(IMG_SIZE)
            axes[row][col].imshow(img)
            color = '#27ae60' if cls == 'benign' else '#e74c3c'
            axes[row][col].set_title(cls.capitalize(), color=color, fontweight='bold')
            axes[row][col].axis('off')
    plt.tight_layout(); plt.show()

    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (split, color) in enumerate([('Train','#3498db'), ('Test','#e74c3c')]):
        vals = [counts[split][cls] for cls in CLASSES]
        bars = ax.bar(x + (i-0.5)*0.3, vals, 0.3, label=split, color=color)
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                    str(int(bar.get_height())), ha='center', fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(['Benign', 'Malignant'])
    ax.set_title('Class Distribution', fontweight='bold')
    ax.set_ylabel('Count'); ax.legend()
    plt.tight_layout(); plt.show()

# ── Generators ────────────────────────────────────────
def build_generators():
    train_aug = ImageDataGenerator(
        rescale=1./255, rotation_range=20,
        width_shift_range=0.1, height_shift_range=0.1,
        horizontal_flip=True, zoom_range=0.1,
        fill_mode='nearest', validation_split=0.15)
    test_aug = ImageDataGenerator(rescale=1./255)

    train_gen = train_aug.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', subset='training', seed=SEED, shuffle=True)
    val_gen = train_aug.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', subset='validation', seed=SEED)
    test_gen = test_aug.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='binary', shuffle=False)
    return train_gen, val_gen, test_gen

# ── Model ─────────────────────────────────────────────
def build_cnn(input_shape=(224, 224, 3)):
    model = models.Sequential([
        layers.Conv2D(32,(3,3),activation='relu',padding='same',input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32,(3,3),activation='relu',padding='same'),
        layers.MaxPooling2D(2,2), layers.Dropout(0.25),

        layers.Conv2D(64,(3,3),activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64,(3,3),activation='relu',padding='same'),
        layers.MaxPooling2D(2,2), layers.Dropout(0.25),

        layers.Conv2D(128,(3,3),activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128,(3,3),activation='relu',padding='same'),
        layers.MaxPooling2D(2,2), layers.Dropout(0.4),

        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(), layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ], name='SkinCancer_CNN')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model

# ── Train ─────────────────────────────────────────────
def train_model(model, train_gen, val_gen, epochs=25):
    cbs = [
        callbacks.EarlyStopping(monitor='val_auc',patience=5,restore_best_weights=True,mode='max'),
        callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=3,min_lr=1e-6,verbose=1),
        callbacks.ModelCheckpoint('best_cnn.keras',monitor='val_auc',save_best_only=True,mode='max',verbose=1)
    ]
    return model.fit(train_gen, epochs=epochs, validation_data=val_gen, callbacks=cbs)

# ── Evaluate ──────────────────────────────────────────
def evaluate(model, test_gen):
    loss, acc, auc = model.evaluate(test_gen, verbose=0)
    print(f"\n📊 Test → Accuracy: {acc*100:.2f}% | AUC: {auc:.4f}")
    y_pred = (model.predict(test_gen, verbose=1) > 0.5).astype(int).flatten()
    y_true = test_gen.classes
    print(classification_report(y_true, y_pred, target_names=['Benign','Malignant']))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign','Malignant'], yticklabels=['Benign','Malignant'])
    plt.title('Confusion Matrix'); plt.show()
    return acc, auc

# ── Main ──────────────────────────────────────────────
if __name__ == '__main__':
    run_eda()
    train_gen, val_gen, test_gen = build_generators()
    model = build_cnn(); model.summary()
    history = train_model(model, train_gen, val_gen)
    test_acc, test_auc = evaluate(model, test_gen)
    model.save('skin_cancer_cnn_final.keras')
    print(f"\n✅ Done! Accuracy: {test_acc*100:.2f}% | AUC: {test_auc:.4f}")
