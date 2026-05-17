# 🧠 Brain Tumor Detection from MRI Images
### Data Science Project · HOG + LBP Features · SVM + Random Forest · Flask Dashboard

---

## Dataset

**Nickparvar Brain Tumor MRI Dataset** — the best freely available dataset for this task.

| Property | Value |
|----------|-------|
| Source   | [Kaggle — masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) |
| Images   | ~7,023 real T1-contrast MRI scans |
| Classes  | Glioma · Meningioma · No Tumor · Pituitary |
| License  | CC0 Public Domain |
| Split    | Pre-split Training/ and Testing/ folders |

### Why this dataset?
- Largest, cleanest, most-cited free brain-tumor MRI dataset
- Cited in 100+ published ML research papers
- Balanced classes; minimal noise; no corrupt files
- Already split — no manual train/test splitting needed

---

## Project Structure

```
brain_tumor_project/
│
├── pipeline.py          ← Full DS pipeline (run this first)
├── app.py               ← Flask web dashboard
├── requirements.txt     ← Python dependencies
├── README.md
│
├── templates/
│   └── index.html       ← Dashboard HTML/CSS/JS
│
├── dataset/             ← You create this after downloading
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
│
├── plots/               ← Auto-created by pipeline.py
│   ├── class_distribution.png
│   ├── sample_grid.png
│   ├── intensity_hist.png
│   ├── mean_images.png
│   ├── pca_scatter.png
│   ├── model_comparison.png
│   ├── cm_SVM__RBF_.png
│   └── cm_Random_Forest.png
│
└── models/              ← Auto-created by pipeline.py
    ├── best_model.pkl
    ├── scaler.pkl
    └── label_encoder.pkl
```

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
1. Go to https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
2. Click **Download**
3. Unzip it into a folder called `dataset/` inside this project

### 3. Run the pipeline (trains and saves the model)
```bash
python pipeline.py
```
This will:
- Load ~7,000 images
- Generate 5 EDA plots → `plots/`
- Train SVM + Random Forest
- Save best model → `models/`
- Print 3 key insights

### 4. Start the Flask dashboard
```bash
python app.py
```
Open your browser at **http://localhost:5000**

---

## Data Science Pipeline Summary

| Step | What happens |
|------|-------------|
| **1. Data Collection** | Load MRI images from Kaggle dataset; justify selection |
| **2. Preprocessing** | Grayscale → resize 128×128 → normalize to [0,1] |
| **3. Feature Extraction** | HOG (edges/gradients) + LBP (texture) → ~1,774 features/image |
| **4. EDA** | 5 plots + 3 key insights (imbalance, brightness, PCA overlap) |
| **5. Modelling** | SVM (RBF) + Random Forest; accuracy, F1, CV, confusion matrix |
| **6. Prototype** | Flask dashboard with upload, prediction, EDA viewer |

---

## ML Models

### SVM (Support Vector Machine, RBF kernel)
- Best for high-dimensional feature spaces like HOG
- `C=10, gamma='scale', class_weight='balanced'`
- Outputs probability estimates via Platt scaling

### Random Forest
- 200 decision trees, ensemble voting
- `class_weight='balanced'` for imbalance
- Good interpretability; feature importance available

---

## Dashboard Features
- **Overview** — dataset stats, live class distribution chart
- **Predict** — drag-and-drop MRI upload, instant prediction with confidence chart, HOG visualisation
- **EDA** — all 5 generated plots + 3 key insights explained
- **Pipeline** — full pipeline steps with tech stack
- **About** — clinical info on each tumor class

---

*Educational project only. Not for clinical diagnosis.*
