import requests
import os
import traceback
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import shutil
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ================================
# Configuration
# ================================
UPLOAD_FOLDER = "uploads"
FEATURES_CSV = "data/features/eeg_features.csv"
ENROLL_PREPROCESSED_DIR = os.path.join("data", "preprocessed")

# 🔌 NodeMCU configuration
NODEMCU_IP = "http://10.25.31.235"
NODEMCU_TIMEOUT = 2  # seconds

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ENROLL_PREPROCESSED_DIR, exist_ok=True)

# ================================
# Helpers
# ================================
def normalize_name(name):
    base = os.path.basename(str(name)).lower().strip()
    base = base.replace("_preprocessed", "")
    return os.path.splitext(base)[0]


def extract_features_from_file(file_path, sampling_rate=256, duration_secs=6):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline()

    delimiter = ";" if ";" in first_line else ","
    df = pd.read_csv(file_path, sep=delimiter)

    df = df.select_dtypes(include="number")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    if df.empty:
        raise ValueError("No numeric EEG data found")

    df = df.head(int(sampling_rate * duration_secs)).fillna(0)

    features = {}
    for col in df.columns:
        features[f"{col}_mean"] = float(df[col].mean())
        features[f"{col}_std"] = float(df[col].std())

    return pd.DataFrame([features])


# ================================
# NodeMCU Trigger Functions
# ================================
def trigger_nodemcu_auth(user_label):
    """Turn ON LED + show authenticated user"""
    try:
        url = f"{NODEMCU_IP}/on"
        requests.get(url, params={"user": user_label}, timeout=NODEMCU_TIMEOUT)
        print(f"[NodeMCU] Authenticated → {user_label}", flush=True)
    except Exception as e:
        print("[NodeMCU] Auth trigger failed:", e, flush=True)


def trigger_nodemcu_fail():
    """Turn OFF LED + show failure"""
    try:
        url = f"{NODEMCU_IP}/off"
        requests.get(url, timeout=NODEMCU_TIMEOUT)
        print("[NodeMCU] Authentication failed", flush=True)
    except Exception as e:
        print("[NodeMCU] Fail trigger failed:", e, flush=True)


# ================================
# Global Error Handler
# ================================
@app.errorhandler(Exception)
def handle_all_exceptions(e):
    print(traceback.format_exc(), flush=True)
    return jsonify({
        "status": "fail",
        "message": "Internal server error",
        "detail": str(e),
        "feature_labels": [],
        "uploaded_vector": [],
        "enrolled_vector": []
    }), 500


# ================================
# Routes
# ================================
@app.route("/")
def index():
    return render_template("index.html")


# ============================================================
# AUTHENTICATION + GRAPH + HARDWARE
# ============================================================
@app.route("/upload_csv", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return jsonify({"status": "fail", "message": "No file uploaded"})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"status": "fail", "message": "No file selected"})

    temp_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(temp_path)

    if not os.path.exists(FEATURES_CSV):
        trigger_nodemcu_fail()
        return jsonify({
            "status": "fail",
            "message": "No enrolled users found",
            "feature_labels": [],
            "uploaded_vector": [],
            "enrolled_vector": []
        })

    enrolled_df = pd.read_csv(FEATURES_CSV)
    if enrolled_df.empty:
        trigger_nodemcu_fail()
        return jsonify({
            "status": "fail",
            "message": "No enrolled users found",
            "feature_labels": [],
            "uploaded_vector": [],
            "enrolled_vector": []
        })

    uploaded_features = extract_features_from_file(temp_path)

    feature_cols = sorted(
        c for c in enrolled_df.columns
        if c not in ("label", "filename")
    )

    uploaded_features = uploaded_features.reindex(
        columns=feature_cols,
        fill_value=0
    )

    enrolled_vectors = enrolled_df[feature_cols].fillna(0)

    similarities = cosine_similarity(
        uploaded_features.values,
        enrolled_vectors.values
    )[0]

    best_idx = int(np.argmax(similarities))
    best_score = float(similarities[best_idx])
    best_label = enrolled_df.iloc[best_idx]["label"]

    # ================================
    # 📊 Graph Data
    # ================================
    MAX_FEATURES = 20
    feature_labels = feature_cols[:MAX_FEATURES]

    uploaded_vector = (
        uploaded_features[feature_labels]
        .iloc[0]
        .astype(float)
        .tolist()
    )

    enrolled_vector = (
        enrolled_df.loc[best_idx, feature_labels]
        .astype(float)
        .tolist()
    )

    THRESHOLD = 0.90

    response = {
        "similarity": best_score,
        "feature_labels": feature_labels,
        "uploaded_vector": uploaded_vector,
        "enrolled_vector": enrolled_vector
    }

    if best_score >= THRESHOLD:
        trigger_nodemcu_auth(best_label)
        response.update({
            "status": "success",
            "message": "Authenticated (cosine similarity)",
            "predicted_label": best_label
        })
    else:
        trigger_nodemcu_fail()
        response.update({
            "status": "fail",
            "message": "Authentication failed — EEG not matched"
        })

    return jsonify(response)


# ============================================================
# ENROLLMENT
# ============================================================
@app.route("/enroll", methods=["GET"])
def enroll_form():
    return render_template("enroll.html")


@app.route("/enroll", methods=["POST"])
def enroll_user():
    if "file" not in request.files:
        return jsonify({"status": "fail", "message": "No file uploaded"})

    file = request.files["file"]
    label = request.form.get("label", "").strip()

    if not label:
        return jsonify({"status": "fail", "message": "Label required"})

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    safe_name = f"{normalize_name(file.filename)}_{timestamp}.csv"
    raw_path = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(raw_path)

    preproc_name = normalize_name(file.filename) + "_preprocessed.csv"
    preproc_path = os.path.join(ENROLL_PREPROCESSED_DIR, preproc_name)
    shutil.copyfile(raw_path, preproc_path)

    features = extract_features_from_file(preproc_path)
    features["filename"] = preproc_name
    features["label"] = label

    if os.path.exists(FEATURES_CSV):
        df = pd.read_csv(FEATURES_CSV)
        df = pd.concat([df, features], ignore_index=True)
    else:
        os.makedirs(os.path.dirname(FEATURES_CSV), exist_ok=True)
        df = features

    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.to_csv(FEATURES_CSV, index=False)

    return jsonify({
        "status": "success",
        "message": f"User '{label}' enrolled successfully"
    })


# ============================================================
# DASHBOARD
# ============================================================
@app.route("/dashboard")
def dashboard():
    if not os.path.exists(FEATURES_CSV):
        users = []
    else:
        df = pd.read_csv(FEATURES_CSV)
        users = (
            df[["label", "filename"]]
            .dropna()
            .to_dict(orient="records")
            if not df.empty else []
        )

    return render_template("dashboard.html", users=users)


# ================================
# Run Server
# ================================
if __name__ == "__main__":
    print(">>> EEG AUTHENTICATION SERVER RUNNING <<<", flush=True)
    app.run(debug=True, host="0.0.0.0", port=5000)
