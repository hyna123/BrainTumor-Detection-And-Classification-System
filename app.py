"""
app.py  —  Brain Tumor Detection · Flask Dashboard
===================================================
Run:  python app.py
Then open:  http://localhost:5000

Requires pipeline.py to have been run first so  models/  exists.
Without models the app runs in DEMO MODE (random predictions) so
the full UI is still visible during development.
"""

import base64
import io
import os

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from skimage.feature import hog, local_binary_pattern

# ─────────────────────────────────────────────────────────────────────────────
#  FLASK SETUP
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024   # 12 MB upload cap

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

IMG_SIZE     = (128, 128)
CLASS_NAMES  = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_LABELS = ["Glioma",  "Meningioma",  "No Tumor",  "Pituitary"]
PALETTE      = ["#7EB8C9", "#F4A97F",     "#85C9A4",   "#C9A0DC"]

CLASS_INFO = {
    "Glioma": {
        "icon":  "🔵",
        "risk":  "High",
        "color": "#7EB8C9",
        "desc":  "Arises from glial (support) cells. Most common primary brain tumor. "
                 "Ranges from slow-growing (grade II) to highly aggressive (grade IV, glioblastoma).",
        "note":  "Consult a neuro-oncologist immediately.",
    },
    "Meningioma": {
        "icon":  "🟠",
        "risk":  "Low – Medium",
        "color": "#F4A97F",
        "desc":  "Grows from the meninges (brain lining). Usually benign and slow-growing. "
                 "Often found incidentally and may need only monitoring.",
        "note":  "Regular MRI follow-up recommended.",
    },
    "No Tumor": {
        "icon":  "🟢",
        "risk":  "None",
        "color": "#85C9A4",
        "desc":  "No tumor tissue detected in the scan. Brain structures appear within normal range.",
        "note":  "Continue routine check-ups.",
    },
    "Pituitary": {
        "icon":  "🟣",
        "risk":  "Low – Medium",
        "color": "#C9A0DC",
        "desc":  "Grows on the pituitary gland at the brain's base. Usually benign (adenoma). "
                 "May affect hormones or vision if it presses on the optic nerve.",
        "note":  "Endocrinology review advised.",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
#  LOAD MODELS  (graceful DEMO MODE fallback)
# ─────────────────────────────────────────────────────────────────────────────

DEMO_MODE = False
MODEL = SCALER = LE = None

try:
    MODEL  = joblib.load("models/best_model.pkl")
    SCALER = joblib.load("models/scaler.pkl")
    LE     = joblib.load("models/label_encoder.pkl")
    print("✓ Models loaded.")
except Exception:
    DEMO_MODE = True
    print("⚠  models/ not found — DEMO MODE active.")
    print("   Run  python pipeline.py  to train the real model.")


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def decode_upload(file_bytes):
    """Decode raw bytes → grayscale uint8 numpy array (128×128)."""
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode image. Please upload a valid JPG/PNG.")
    return cv2.resize(img, IMG_SIZE)


def get_features_and_vis(img_u8):
    """HOG + LBP features + HOG visualisation image."""
    feats_hog, hog_vis = hog(
        img_u8,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        channel_axis=None,
    )
    lbp = local_binary_pattern(img_u8, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    features = np.concatenate([feats_hog, hist])
    return features, hog_vis


def fig_to_base64(fig):
    """Convert a Matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def array_to_base64(arr_2d, cmap="bone"):
    """Convert a 2D numpy array to a base64 PNG (for MRI / HOG previews)."""
    fig, ax = plt.subplots(figsize=(3, 3))
    fig.patch.set_facecolor("#FAFAF8")
    ax.imshow(arr_2d, cmap=cmap)
    ax.axis("off")
    return fig_to_base64(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", demo_mode=DEMO_MODE)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file attached."}), 400

    raw_bytes = request.files["file"].read()

    try:
        img_gray = decode_upload(raw_bytes)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    features, hog_vis = get_features_and_vis(img_gray)

    # ── run prediction ────────────────────────────────────────────────────
    if DEMO_MODE:
        # random but realistic-looking demo output
        probs      = np.random.dirichlet([1, 1, 3, 1])   # bias toward "no tumor"
        pred_idx   = int(np.argmax(probs))
        pred_label = CLASS_LABELS[pred_idx]
    else:
        feats_scaled = SCALER.transform(features.reshape(1, -1))
        pred_enc     = MODEL.predict(feats_scaled)[0]
        pred_raw     = LE.inverse_transform([pred_enc])[0]

        pred_label = (CLASS_LABELS[CLASS_NAMES.index(pred_raw)]
                      if pred_raw in CLASS_NAMES else pred_raw)

        # build probability array aligned to CLASS_LABELS order
        probs = np.zeros(4)
        if hasattr(MODEL, "predict_proba"):
            raw_probs = MODEL.predict_proba(feats_scaled)[0]
            for enc_i, cls_raw in enumerate(LE.classes_):
                if cls_raw in CLASS_NAMES:
                    probs[CLASS_NAMES.index(cls_raw)] = raw_probs[enc_i]
        else:
            probs[CLASS_LABELS.index(pred_label)] = 1.0

    # ── confidence bar chart ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    fig.patch.set_facecolor("#FAFAF8")
    ax.set_facecolor("#F2F2EE")

    bars = ax.barh(CLASS_LABELS, probs * 100,
                   color=PALETTE, height=0.46, edgecolor="none")
    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{p*100:.1f}%",
                va="center", fontsize=9.5, color="#444")

    ax.set_xlim(0, 115)
    ax.set_xlabel("Confidence (%)", color="#666", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", colors="#444", labelsize=10, left=False)
    ax.tick_params(axis="x", colors="#aaa", labelsize=8)
    ax.invert_yaxis()
    plt.tight_layout()
    conf_chart = fig_to_base64(fig)

    info = CLASS_INFO.get(pred_label, {})

    return jsonify({
        "label":       pred_label,
        "icon":        info.get("icon",  ""),
        "risk":        info.get("risk",  "Unknown"),
        "color":       info.get("color", "#aaa"),
        "desc":        info.get("desc",  ""),
        "note":        info.get("note",  ""),
        "probs":       [round(float(p) * 100, 1) for p in probs],
        "class_labels": CLASS_LABELS,
        "orig_b64":    array_to_base64(img_gray,  "bone"),
        "hog_b64":     array_to_base64(hog_vis,   "magma"),
        "conf_chart":  conf_chart,
        "demo_mode":   DEMO_MODE,
    })


@app.route("/eda_counts")
def eda_counts():
    """Return class counts so the JS dashboard can draw a live bar chart."""
    counts = {}
    train_path = os.path.join("dataset", "Training")
    if os.path.isdir(train_path):
        for cls, lbl in zip(CLASS_NAMES, CLASS_LABELS):
            p = os.path.join(train_path, cls)
            if os.path.isdir(p):
                counts[lbl] = len([f for f in os.listdir(p)
                                   if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    else:
        # demo numbers matching the real dataset
        counts = {"Glioma": 1321, "Meningioma": 1339,
                  "No Tumor": 1595, "Pituitary": 1457}

    return jsonify({
        "labels":  CLASS_LABELS,
        "counts":  [counts.get(l, 0) for l in CLASS_LABELS],
        "palette": PALETTE,
    })


@app.route("/plot/<name>")
def serve_plot(name):
    """Serve a pre-generated pipeline plot by name."""
    allowed = {
        "class_distribution", "sample_grid", "intensity_hist",
        "mean_images", "pca_scatter", "model_comparison",
        "cm_SVM_RBF", "cm_Random_Forest",
    }
    if name not in allowed:
        return "Plot not found", 404
    path = os.path.join("plots", f"{name}.png")
    if not os.path.exists(path):
        return (f"Plot '{name}.png' not generated yet. "
                "Run pipeline.py first."), 404
    return send_file(path, mimetype="image/png")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
