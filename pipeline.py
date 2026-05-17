"""
pipeline.py  —  Brain Tumor Detection · Complete Data Science Pipeline
======================================================================

DATASET (Best Available — Free):
  Name    : Brain Tumor MRI Dataset  (Msoud Nickparvar, Kaggle 2021)
  Link    : https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
  Why best: ~7,000 real T1-contrast MRI images, clean balanced 4-class split,
            already separated into Training/ and Testing/ folders,
            widely cited in published research, CC0 public domain license.

  Folder structure after downloading & unzipping:
      dataset/
          Training/
              glioma/          ← 1,321 images
              meningioma/      ← 1,339 images
              notumor/         ← 1,595 images
              pituitary/       ← 1,457 images
          Testing/
              glioma/
              meningioma/
              notumor/
              pituitary/

RUN THIS ONCE before starting the Flask app:
    python pipeline.py

What happens:
    Step 1  Load MRI images from disk
    Step 2  Preprocess  →  grayscale · resize to 128×128 · normalize to [0,1]
    Step 3  Feature extraction  →  HOG (edges) + LBP (texture)
    Step 4  EDA  →  5 publication-quality plots saved to  plots/
    Step 5  Train SVM + Random Forest, evaluate, save best model to  models/
"""

import os
import warnings
import random

import cv2
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless — no display needed
import matplotlib.pyplot as plt
import seaborn as sns

from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG  (edit DATASET_PATH if your folder is somewhere else)
# ─────────────────────────────────────────────────────────────────────────────

DATASET_PATH = "dataset"
IMG_SIZE     = (128, 128)       # resize all scans to this before extracting
SEED         = 42

CLASS_NAMES  = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_LABELS = ["Glioma",  "Meningioma",  "No Tumor",  "Pituitary"]

# Soft clinical palette used in both pipeline plots and the Flask dashboard
PALETTE = ["#7EB8C9", "#F4A97F", "#85C9A4", "#C9A0DC"]

np.random.seed(SEED)
random.seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_split(folder_path):
    """
    Walk through  folder_path/class_name/*.jpg  and load every image.
    Returns:
        images  — numpy array  (N, 128, 128)  uint8 grayscale
        labels  — numpy array  (N,)           string class names
    """
    images, labels = [], []

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(folder_path, class_name)

        if not os.path.isdir(class_dir):
            print(f"  [WARNING] Directory not found, skipping: {class_dir}")
            continue

        files = [f for f in os.listdir(class_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        for fname in files:
            img = cv2.imread(os.path.join(class_dir, fname))
            if img is None:
                continue                           # skip corrupt files

            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # → grayscale
            img = cv2.resize(img, IMG_SIZE)                # → 128×128
            images.append(img)
            labels.append(class_name)

    return np.array(images), np.array(labels)


def load_dataset():
    print("\n── Step 1: Loading images from disk ──")
    X_train, y_train = load_split(os.path.join(DATASET_PATH, "Training"))
    X_test,  y_test  = load_split(os.path.join(DATASET_PATH, "Testing"))

    print(f"  Training : {len(X_train):,} images")
    print(f"  Testing  : {len(X_test):,}  images")

    return X_train, y_train, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def normalize(images):
    """Scale uint8 pixels [0–255] to float32 [0.0–1.0]."""
    return images.astype(np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_hog(img_uint8):
    """
    Histogram of Oriented Gradients.
    Captures the edge and gradient structure — great for spotting
    the irregular boundaries that tumor masses create.
    Returns a 1D feature vector and a visualisation image.
    """
    features, vis = hog(
        img_uint8,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        channel_axis=None,
    )
    return features, vis


def extract_lbp(img_uint8):
    """
    Local Binary Pattern histogram.
    Captures texture — tumors often have a different texture
    than surrounding healthy brain tissue.
    Returns a small 10-bin histogram vector.
    """
    lbp = local_binary_pattern(img_uint8, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    return hist


def build_feature_matrix(images, split_name=""):
    """
    Combine HOG + LBP for every image into one big feature matrix.
    Shape: (n_images, n_hog_features + 10_lbp_bins)
    """
    rows = []
    n    = len(images)

    for i, img in enumerate(images):
        if i % 500 == 0 and i > 0:
            print(f"    {split_name}: {i}/{n} images processed …")

        # make sure we have uint8 for skimage
        u8 = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

        hog_feats, _ = extract_hog(u8)
        lbp_feats    = extract_lbp(u8)

        rows.append(np.concatenate([hog_feats, lbp_feats]))

    print(f"    {split_name}: {n}/{n} done  →  {len(rows[0])} features per image")
    return np.array(rows)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def run_eda(X_raw, y_raw):
    """
    Generate 5 EDA visualisations and print 3 key insights.
    All plots saved to  plots/  so Flask can serve them.
    """
    os.makedirs("plots", exist_ok=True)

    label_map = dict(zip(CLASS_NAMES, CLASS_LABELS))
    BG        = "#FAFAF8"
    PANEL     = "#F2F2EE"

    # ── Plot 1: Class distribution bar chart ──────────────────────────────
    unique, counts = np.unique(y_raw, return_counts=True)
    human_labels   = [label_map[c] for c in unique]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)

    bars = ax.bar(human_labels, counts,
                  color=[PALETTE[CLASS_NAMES.index(c)] for c in unique],
                  width=0.52, edgecolor=BG, linewidth=1.5, zorder=3)

    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 25, f"{cnt:,}",
                ha="center", fontsize=11, fontweight="600", color="#4A4A4A")

    ax.set_title("Class Distribution — Training Set",
                 fontsize=14, fontweight="700", color="#2D2D2D", pad=14)
    ax.set_ylabel("Number of MRI Images", fontsize=11, color="#666")
    ax.set_ylim(0, max(counts) * 1.22)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.axhline(0, color="#CCC", linewidth=0.8)
    ax.tick_params(axis="x", labelsize=11, colors="#444")
    ax.tick_params(axis="y", labelsize=9,  colors="#888")
    ax.grid(axis="y", color="#E8E8E4", linewidth=0.8, zorder=0)
    plt.tight_layout()
    plt.savefig("plots/class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ plots/class_distribution.png")

    # ── Plot 2: Sample MRI grid (5 images × 4 classes) ────────────────────
    n_cols = 5
    fig, axes = plt.subplots(4, n_cols, figsize=(14, 9))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Sample MRI Scans per Tumor Class",
                 fontsize=14, fontweight="700", color="#2D2D2D", y=1.01)

    for row, cname in enumerate(CLASS_NAMES):
        idx    = np.where(y_raw == cname)[0]
        sample = np.random.choice(idx, min(n_cols, len(idx)), replace=False)
        for col, si in enumerate(sample):
            ax = axes[row, col]
            ax.imshow(X_raw[si], cmap="bone")
            ax.axis("off")
            if col == 0:
                ax.set_title(CLASS_LABELS[row],
                             fontsize=10, fontweight="600",
                             color=PALETTE[row], loc="left", pad=4)

    plt.tight_layout(pad=0.4)
    plt.savefig("plots/sample_grid.png", dpi=130, bbox_inches="tight")
    plt.close()
    print("  ✓ plots/sample_grid.png")

    # ── Plot 3: Pixel intensity histograms per class ───────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=False)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Pixel Intensity Distribution by Class",
                 fontsize=13, fontweight="700", color="#2D2D2D", y=1.02)

    for ax, cname, color in zip(axes, CLASS_NAMES, PALETTE):
        idx    = np.where(y_raw == cname)[0]
        pixels = X_raw[idx].astype(float).ravel() / 255.0
        ax.hist(pixels, bins=60, color=color, alpha=0.85, edgecolor="none")
        ax.set_title(label_map[cname], fontsize=11, color="#333", pad=6)
        ax.set_facecolor(PANEL)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors="#666")
        ax.set_xlabel("Intensity (0–1)", fontsize=9, color="#777")
        ax.set_ylabel("Frequency",       fontsize=9, color="#777")

    plt.tight_layout()
    plt.savefig("plots/intensity_hist.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ plots/intensity_hist.png")

    # ── Plot 4: Average MRI brain image per class ──────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Mean Brain MRI Image per Class",
                 fontsize=13, fontweight="700", color="#2D2D2D")

    for ax, cname, color in zip(axes, CLASS_NAMES, PALETTE):
        idx  = np.where(y_raw == cname)[0]
        mean = X_raw[idx].astype(float).mean(axis=0)
        ax.imshow(mean, cmap="bone")
        ax.set_title(label_map[cname],
                     fontsize=11, color=color, fontweight="600")
        ax.axis("off")
        # subtle colored frame
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
            spine.set_visible(True)

    plt.tight_layout()
    plt.savefig("plots/mean_images.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ plots/mean_images.png")

    # ── Plot 5: PCA 2D scatter ─────────────────────────────────────────────
    n_sample = min(700, len(X_raw))
    idx_s    = np.random.choice(len(X_raw), n_sample, replace=False)
    X_flat   = X_raw[idx_s].reshape(n_sample, -1).astype(float) / 255.0
    y_s      = y_raw[idx_s]

    pca = PCA(n_components=2, random_state=SEED)
    Xp  = pca.fit_transform(X_flat)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    for cname, color in zip(CLASS_NAMES, PALETTE):
        mask = y_s == cname
        ax.scatter(Xp[mask, 0], Xp[mask, 1],
                   label=label_map[cname], color=color,
                   alpha=0.5, s=20, linewidths=0)

    ax.set_title("PCA 2D Projection — Raw Pixel Space",
                 fontsize=13, fontweight="700", color="#2D2D2D", pad=10)
    ax.set_xlabel(f"PC1  ({pca.explained_variance_ratio_[0]*100:.1f}% variance)",
                  fontsize=10, color="#555")
    ax.set_ylabel(f"PC2  ({pca.explained_variance_ratio_[1]*100:.1f}% variance)",
                  fontsize=10, color="#555")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#666")
    legend = ax.legend(fontsize=10, framealpha=0.92, edgecolor="#DDD")
    legend.get_frame().set_facecolor(BG)
    plt.tight_layout()
    plt.savefig("plots/pca_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ plots/pca_scatter.png")

    # ── 3 Key Insights ────────────────────────────────────────────────────
    count_dict   = dict(zip(unique, counts))
    imbalance    = max(counts) / min(counts)
    min_cls      = CLASS_LABELS[list(CLASS_NAMES).index(unique[counts.argmin()])]
    max_cls      = CLASS_LABELS[list(CLASS_NAMES).index(unique[counts.argmax()])]
    pc1_var      = round(float(pca.explained_variance_ratio_[0]) * 100, 1)
    pc2_var      = round(float(pca.explained_variance_ratio_[1]) * 100, 1)
    brightness   = {}
    for cname in CLASS_NAMES:
        idx = np.where(y_raw == cname)[0]
        brightness[label_map[cname]] = round(float(X_raw[idx].mean() / 255.0), 3)

    print(f"""
  ┌─ 3 Key Insights from EDA ──────────────────────────────────────┐
  │                                                                  │
  │  INSIGHT 1 — Class Imbalance                                     │
  │    Ratio {max_cls} / {min_cls}: {imbalance:.2f}×                │
  │    → Use class_weight='balanced' in classifiers.                 │
  │                                                                  │
  │  INSIGHT 2 — Tumor Brightness Signature                          │
  │    Mean intensities: {brightness}
  │    → Tumors (especially pituitary) appear brighter in            │
  │      T1-contrast MRI; intensity is a weak but real signal.       │
  │                                                                  │
  │  INSIGHT 3 — PCA Partial Separability                            │
  │    PC1 = {pc1_var}%,  PC2 = {pc2_var}% explained variance      │
  │    → Raw pixels show partial clustering; "No Tumor" is most      │
  │      distinct. Glioma/Meningioma overlap → need texture feats.   │
  │                                                                  │
  └──────────────────────────────────────────────────────────────────┘
""")

    return {
        "imbalance":   round(imbalance, 2),
        "min_class":   min_cls,
        "max_class":   max_cls,
        "pc1_var":     pc1_var,
        "pc2_var":     pc2_var,
        "brightness":  brightness,
        "counts":      {label_map[c]: int(n) for c, n in zip(unique, counts)},
    }


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — MODELLING
# ─────────────────────────────────────────────────────────────────────────────

def _save_confusion_matrix(y_true, y_pred, display_names, title, filename):
    """Helper that saves one styled confusion matrix to plots/."""
    cm   = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=display_names)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    fig.patch.set_facecolor("#FAFAF8")
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(title, fontsize=12, fontweight="700", color="#2D2D2D", pad=10)
    ax.tick_params(colors="#555", labelsize=9)
    ax.set_xlabel("Predicted Label",  color="#555")
    ax.set_ylabel("True Label",       color="#555")
    plt.tight_layout()
    plt.savefig(f"plots/{filename}", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ plots/{filename}")


def train_and_evaluate(X_train_raw, y_train, X_test_raw, y_test):
    os.makedirs("models", exist_ok=True)

    # ── encode string labels to integers ────────────────────────────────
    le = LabelEncoder()
    y_tr_enc = le.fit_transform(y_train)
    y_te_enc = le.transform(y_test)

    # ── normalise ────────────────────────────────────────────────────────
    print("\n  Normalizing images …")
    X_tr_norm = normalize(X_train_raw)
    X_te_norm = normalize(X_test_raw)

    # ── extract HOG + LBP features ───────────────────────────────────────
    print("\n  Extracting HOG + LBP features …")
    X_tr_feats = build_feature_matrix(X_tr_norm, "train")
    X_te_feats = build_feature_matrix(X_te_norm, "test ")

    # ── scale features (critical for SVM) ───────────────────────────────
    scaler     = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_feats)
    X_te_scaled = scaler.transform(X_te_feats)

    # ── define classifiers ───────────────────────────────────────────────
    classifiers = {
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
    }

    # human-readable names for confusion matrix ticks
    display_names = [CLASS_LABELS[CLASS_NAMES.index(c)]
                     if c in CLASS_NAMES else c for c in le.classes_]

    results  = {}
    best_acc = 0.0
    best_name, best_model = None, None
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for name, clf in classifiers.items():
        print(f"\n  ── Training {name} ──")
        clf.fit(X_tr_scaled, y_tr_enc)

        y_pred    = clf.predict(X_te_scaled)
        test_acc  = accuracy_score(y_te_enc, y_pred)
        cv_scores = cross_val_score(clf, X_tr_scaled, y_tr_enc,
                                    cv=cv, scoring="accuracy", n_jobs=-1)
        report    = classification_report(
            y_te_enc, y_pred,
            target_names=display_names, digits=3
        )

        print(f"  Test accuracy : {test_acc*100:.2f}%")
        print(f"  CV  accuracy  : {cv_scores.mean()*100:.2f}% "
              f"± {cv_scores.std()*100:.2f}%")
        print(f"\n{report}")

        _save_confusion_matrix(
            y_te_enc, y_pred, display_names,
            f"Confusion Matrix — {name}",
            f"cm_{name.replace(' ','_').replace('(','').replace(')','')}.png",
        )

        results[name] = {
            "test_acc": round(float(test_acc), 4),
            "cv_mean":  round(float(cv_scores.mean()), 4),
            "cv_std":   round(float(cv_scores.std()),  4),
            "report":   report,
        }

        if test_acc > best_acc:
            best_acc, best_name, best_model = test_acc, name, clf

    # ── model comparison bar chart ───────────────────────────────────────
    names  = list(results.keys())
    t_accs = [results[n]["test_acc"] * 100 for n in names]
    c_accs = [results[n]["cv_mean"]  * 100 for n in names]
    c_errs = [results[n]["cv_std"]   * 100 for n in names]

    x, w = np.arange(len(names)), 0.33
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#FAFAF8")
    ax.set_facecolor("#F2F2EE")

    b1 = ax.bar(x - w/2, t_accs, w, label="Test accuracy",
                color="#7EB8C9", edgecolor="white", linewidth=0.8, zorder=3)
    b2 = ax.bar(x + w/2, c_accs, w, label="CV accuracy (5-fold)",
                color="#85C9A4", edgecolor="white", linewidth=0.8, zorder=3,
                yerr=c_errs, capsize=5,
                error_kw={"ecolor": "#999", "lw": 1.2, "capthick": 1.2})

    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11, color="#333")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)", fontsize=11, color="#555")
    ax.set_title("Model Comparison", fontsize=13,
                 fontweight="700", color="#2D2D2D", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", colors="#888")
    ax.grid(axis="y", color="#E8E8E4", linewidth=0.8, zorder=0)
    ax.legend(fontsize=10, framealpha=0.95, edgecolor="#DDD")

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.2,
                f"{bar.get_height():.1f}%",
                ha="center", fontsize=9, color="#444")

    plt.tight_layout()
    plt.savefig("plots/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ plots/model_comparison.png")

    # ── save best model ──────────────────────────────────────────────────
    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(scaler,     "models/scaler.pkl")
    joblib.dump(le,         "models/label_encoder.pkl")

    print(f"\n  ★ Best model: {best_name}  ({best_acc*100:.2f}%)")
    print("  Saved → models/best_model.pkl · scaler.pkl · label_encoder.pkl")

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  Brain Tumor Detection — Data Science Pipeline")
    print("  Dataset: Nickparvar Brain Tumor MRI  (Kaggle, ~7 k images)")
    print("=" * 65)

    X_tr, y_tr, X_te, y_te = load_dataset()

    print("\n── Step 4: Exploratory Data Analysis ──")
    insights = run_eda(X_tr, y_tr)

    print("\n── Steps 2–3–5: Preprocessing · Features · Training ──")
    results = train_and_evaluate(X_tr, y_tr, X_te, y_te)

    print("\n" + "=" * 65)
    print("  Pipeline complete!")
    print("  Now start the dashboard:  python app.py")
    print("=" * 65)
