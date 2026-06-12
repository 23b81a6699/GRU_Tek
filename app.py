import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import os
import time

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HAR · GRU Classifier",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght=300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Gradient header */
.hero-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(102,126,234,0.35);
}
.hero-header h1 { color: #fff; font-size: 2.4rem; font-weight: 700; margin: 0; }
.hero-header p  { color: rgba(255,255,255,.85); font-size: 1.05rem; margin: .5rem 0 0; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg,#f8f9ff 0%,#e8ecff 100%);
    border: 1px solid #d0d8ff;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    box-shadow: 0 2px 12px rgba(100,110,200,.1);
}
.metric-card .val { font-size: 2rem; font-weight: 700; color: #4c63d2; }
.metric-card .lbl { font-size: .8rem; color: #666; text-transform: uppercase; letter-spacing: .05em; }

/* Activity badge */
.activity-badge {
    display: inline-block;
    padding: .55rem 1.4rem;
    border-radius: 50px;
    font-weight: 600;
    font-size: 1.1rem;
    letter-spacing: .03em;
}

/* Confidence bar container */
.conf-bar-wrap {
    background: #e9ecef;
    border-radius: 8px;
    height: 22px;
    overflow: hidden;
    margin: 4px 0;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 8px;
    font-size: .75rem;
    font-weight: 600;
    color: #fff;
    transition: width .6s ease;
}

/* Section headings */
.section-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: #2d3748;
    border-left: 4px solid #667eea;
    padding-left: .75rem;
    margin-bottom: 1rem;
}

/* Sidebar labels */
.sidebar-label { font-size: .8rem; color: #888; margin-bottom: .25rem; }

/* File upload area */
.uploadedFile { border-radius: 10px !important; }

/* Prediction result box */
.pred-box {
    background: linear-gradient(135deg,#667eea 0%,#764ba2 100%);
    border-radius: 14px;
    padding: 1.8rem;
    text-align: center;
    color: #fff;
    box-shadow: 0 6px 24px rgba(102,126,234,.35);
}
.pred-box .big { font-size: 2rem; font-weight: 700; }
.pred-box .sub { font-size: .95rem; opacity: .85; margin-top: .4rem; }
</style>
""", unsafe_allow_html=True)

# ── PyTorch Architecture Setup ────────────────────────────────────────────────
class GRUClassifier(nn.Module):
    def __init__(self, input_size, hidden_size_1, hidden_size_2, num_classes):
        super().__init__()
        
        # Exact layer definitions matched to your trained weights file
        self.gru1 = nn.GRU(input_size, hidden_size_1, batch_first=True)
        self.bn1 = nn.BatchNorm1d(hidden_size_1)
        
        self.gru2 = nn.GRU(hidden_size_1, hidden_size_2, batch_first=True)
        self.bn2 = nn.BatchNorm1d(hidden_size_2)
        
        self.fc1 = nn.Linear(hidden_size_2, hidden_size_2) 
        self.fc2 = nn.Linear(hidden_size_2, num_classes)

    def forward(self, x):
        # Layer 1
        out, _ = self.gru1(x)
        out = out.transpose(1, 2)
        out = self.bn1(out)
        out = out.transpose(1, 2)
        
        # Layer 2
        out, h2 = self.gru2(out)
        
        # Batch normalization on the final hidden state element
        h_last = h2[-1]
        h_last = self.bn2(h_last)
        
        # Dense stack
        out = torch.relu(self.fc1(h_last))
        out = self.fc2(out)
        return out

# ── Load artifacts ────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

@st.cache_resource(show_spinner="Loading PyTorch model & metadata…")
def load_artifacts():
    # Load parameters structure out of metadata.json
    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        meta = json.load(f)
        
    input_size = int(meta["num_features"])
    num_classes = len(meta["classes"])
    
    # Hidden configurations confirmed by layer diagnostics
    hidden_size_1 = 128
    hidden_size_2 = 64

    # Build the matching model shell
    model = GRUClassifier(
        input_size=input_size, 
        hidden_size_1=hidden_size_1, 
        hidden_size_2=hidden_size_2, 
        num_classes=num_classes
    )
    
    # Load training checkpoint file directly to CPU
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "gru_model.pth"), map_location="cpu"))
    model.eval()
    
    return model, meta

try:
    model, meta = load_artifacts()
    CLASSES = meta["classes"]
    NUM_FEATURES = meta["num_features"]
except Exception as e:
    st.error("⚠️ Model compilation failed. Verify artifacts structure matches configuration weights.")
    st.exception(e)
    st.stop()

# ── Helpers ───────────────────────────────────────────────────────────────────
ACTIVITY_COLORS = {
    "LAYING":             "#6c63ff",
    "SITTING":            "#f59e0b",
    "STANDING":           "#10b981",
    "WALKING":            "#3b82f6",
    "WALKING_DOWNSTAIRS": "#ef4444",
    "WALKING_UPSTAIRS":   "#8b5cf6",
}
ACTIVITY_ICONS = {
    "LAYING":"🛌","SITTING":"🪑","STANDING":"🧍",
    "WALKING":"🚶","WALKING_DOWNSTAIRS":"⬇️","WALKING_UPSTAIRS":"⬆️"
}

def predict(features: np.ndarray):
    # Ensure raw input reaches exact input_size length via trailing zero pads
    if len(features) < NUM_FEATURES:
        padding_size = NUM_FEATURES - len(features)
        features = np.pad(features, (0, padding_size), 'constant', constant_values=0)
    elif len(features) > NUM_FEATURES:
        features = features[:NUM_FEATURES]
        
    # Shape raw tensor data structure into: (batch_size, sequence_length, features)
    input_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    with torch.no_grad():
        logits = model(input_tensor)
        # Apply Softmax to raw logits outputs to construct genuine percentage distributions
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
        idx = int(np.argmax(probs))
        
    return CLASSES[idx], probs, idx

def conf_bar(label, pct, color):
    width = max(int(pct * 100), 2)
    st.markdown(f"""
    <div style="display:flex;align-items:center;margin:4px 0;">
      <span style="width:170px;font-size:.82rem;color:#444;">{ACTIVITY_ICONS.get(label,'')} {label}</span>
      <div class="conf-bar-wrap" style="flex:1;">
        <div class="conf-bar-fill" style="width:{width}%;background:{color};">{pct*100:.1f}%</div>
      </div>
    </div>""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Navigation")
    page = st.radio("", ["🏠 Home", "📊 Batch Predict", "📈 Model Insights", "ℹ️ About"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### 🔬 Model Summary")
    st.markdown(f"""
    | Property | Value |
    |---|---|
    | Architecture | PyTorch Stacked GRU |
    | Input Features | {NUM_FEATURES} |
    | Classes | {len(CLASSES)} |
    | Test Accuracy | **{meta['test_accuracy']*100:.2f}%** |
    """)
    st.markdown("---")
    st.markdown("<small>Built with PyTorch · Streamlit</small>", unsafe_allow_html=True)

# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <h1>🏃 Human Activity Recognition</h1>
  <p>GRU-powered deep learning · 6-class activity classification from smartphone sensor data</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    # Top KPI cards
    r = meta["report"]
    col1, col2, col3, col4 = st.columns(4)
    for col, val, lbl in [
        (col1, f"{meta['test_accuracy']*100:.2f}%", "Test Accuracy"),
        (col2, f"{r['macro avg']['precision']*100:.2f}%", "Macro Precision"),
        (col3, f"{r['macro avg']['recall']*100:.2f}%", "Macro Recall"),
        (col4, f"{r['macro avg']['f1-score']*100:.2f}%", "Macro F1"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <div class="val">{val}</div>
              <div class="lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two-column layout: input + result ─────────────────────────────────────
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="section-title">🎛️ Single Prediction</div>', unsafe_allow_html=True)
        input_mode = st.radio("Input Mode", ["Upload CSV row", "Random test sample", "Manual Fields (8 Features)"],
                             horizontal=True)

        features = None

        if input_mode == "Upload CSV row":
            f = st.file_uploader("Upload a CSV file (one row, no label)", type="csv", key="single")
            if f:
                try:
                    df_up = pd.read_csv(f)
                    if "Activity" in df_up.columns:
                        df_up = df_up.drop("Activity", axis=1)
                    features = df_up.iloc[0].values.astype(float)
                    st.success(f"✅ Loaded row with {len(features)} features")
                except Exception as e:
                    st.error(f"Error: {e}")

        elif input_mode == "Random test sample":
            if st.button("🎲 Pick Random Sample", use_container_width=True):
                try:
                    test_df = pd.read_csv(os.path.join(os.path.dirname(__file__), "data", "test.csv"))
                    true_label = None
                    if "Activity" in test_df.columns:
                        row = test_df.sample(1)
                        true_label = row["Activity"].values[0]
                        features = row.drop("Activity", axis=1).values[0].astype(float)
                    else:
                        features = test_df.sample(1).values[0].astype(float)
                    st.session_state["random_features"] = features
                    st.session_state["true_label"]      = true_label
                except Exception as e:
                    st.error(f"Could not load test data: {e}")

            if "random_features" in st.session_state:
                features = st.session_state["random_features"]
                if st.session_state.get("true_label"):
                    st.info(f"🏷️ True label: **{st.session_state['true_label']}**")

        else:  # Manual Grid Layout for 8 features (zero padded)
            st.caption(f"Configure the primary 8 parameters. Remaining {NUM_FEATURES - 8} features will be auto-filled.")
            vals = []
            grid_cols = st.columns(2)
            for i in range(8):
                with grid_cols[i % 2]:
                    vals.append(st.number_input(f"Feature {i+1}", value=0.0, step=0.1, key=f"f_manual_{i}"))
            features = np.array(vals)

        if features is not None:
            if st.button("🔍 Predict Activity", type="primary", use_container_width=True):
                with st.spinner("Classifying…"):
                    time.sleep(0.4)
                    pred, probs, idx = predict(features)
                    st.session_state["last_pred"]  = pred
                    st.session_state["last_probs"] = probs

    with right:
        st.markdown('<div class="section-title">🎯 Prediction Result</div>', unsafe_allow_html=True)
        if "last_pred" in st.session_state:
            pred  = st.session_state["last_pred"]
            probs = st.session_state["last_probs"]
            color = ACTIVITY_COLORS.get(pred, "#667eea")
            icon  = ACTIVITY_ICONS.get(pred, "🏃")

            st.markdown(f"""
            <div class="pred-box" style="background:linear-gradient(135deg,{color}cc 0%,{color} 100%);">
              <div style="font-size:3rem;">{icon}</div>
              <div class="big">{pred}</div>
              <div class="sub">Confidence: {max(probs)*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">📊 Confidence Distribution</div>', unsafe_allow_html=True)
            for cls, p in sorted(zip(CLASSES, probs), key=lambda x: -x[1]):
                conf_bar(cls, float(p), ACTIVITY_COLORS.get(cls, "#667eea"))
        else:
            st.markdown("""
            <div style="border:2px dashed #d0d8ff;border-radius:14px;padding:3rem;text-align:center;color:#aaa;">
              <div style="font-size:3rem;">🎯</div>
              <div style="margin-top:.5rem;">Prediction result will appear here</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: BATCH PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Batch Predict":
    st.markdown('<div class="section-title">📦 Batch Prediction from CSV</div>', unsafe_allow_html=True)
    st.info("Upload a CSV file with sensor features (with or without an 'Activity' label column).")

    uploaded = st.file_uploader("Upload CSV", type="csv", key="batch")
    max_rows  = st.slider("Max rows to predict", 10, 500, 100)

    if uploaded:
        df = pd.read_csv(uploaded)
        true_labels = None
        if "Activity" in df.columns:
            true_labels = df["Activity"].values
            df = df.drop("Activity", axis=1)

        df = df.head(max_rows)
        st.write(f"Shape: **{df.shape}** — predicting {len(df)} rows…")

        X = df.values.astype(float)
        
        # Adjust dimensions safely on structural bulk arrays
        if X.shape[1] < NUM_FEATURES:
            pad_width = ((0, 0), (0, NUM_FEATURES - X.shape[1]))
            X = np.pad(X, pad_width, 'constant', constant_values=0)
        elif X.shape[1] > NUM_FEATURES:
            X = X[:, :NUM_FEATURES]

        # Shape matrix directly into batches of shapes -> (batch_size, 1, 562)
        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1)

        with st.spinner("Running batch inference…"):
            with torch.no_grad():
                logits_all = model(X_tensor)
                probs_all = torch.softmax(logits_all, dim=1).numpy()
                
        preds = [CLASSES[i] for i in np.argmax(probs_all, axis=1)]
        confs = np.max(probs_all, axis=1)

        result_df = pd.DataFrame({"Predicted": preds, "Confidence": (confs*100).round(2)})
        if true_labels is not None:
            result_df.insert(0, "True Label", true_labels[:max_rows])
            result_df["Correct"] = result_df["True Label"] == result_df["Predicted"]
            acc = result_df["Correct"].mean()
            st.success(f"✅ Batch accuracy: **{acc*100:.2f}%**")

        st.dataframe(result_df, use_container_width=True, height=400)

        # Distribution bar chart
        vc = result_df["Predicted"].value_counts().reset_index()
        vc.columns = ["Activity", "Count"]
        st.markdown('<div class="section-title">📊 Predicted Class Distribution</div>', unsafe_allow_html=True)
        st.bar_chart(vc.set_index("Activity"))

        csv_bytes = result_df.to_csv(index=False).encode()
        st.download_button("⬇️ Download Results CSV", csv_bytes, "predictions.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Insights":
    st.markdown('<div class="section-title">📈 Training History</div>', unsafe_allow_html=True)

    hist = meta["history"]
    # Check for common key variations like 'accuracy', 'train_acc', or 'acc'
    acc_key = "accuracy" if "accuracy" in hist else ("train_acc" if "train_acc" in hist else "acc")

    if acc_key in hist:
        epochs = list(range(1, len(hist[acc_key]) + 1))
    else:
        # If no recognized accuracy list exists, safely fallback to tracking lengths of any other metric list (e.g., loss)
        epochs = list(range(1, len(next(iter(hist.values()))) + 1))

    tab1, tab2 = st.tabs(["Accuracy", "Loss"])
    with tab1:
        df_acc = pd.DataFrame({
            "Train Accuracy": hist["accuracy"],
            "Val Accuracy":   hist["val_accuracy"],
        }, index=epochs)
        st.line_chart(df_acc)
    with tab2:
        df_loss = pd.DataFrame({
            "Train Loss": hist["loss"],
            "Val Loss":   hist["val_loss"],
        }, index=epochs)
        st.line_chart(df_loss)

    st.markdown('<div class="section-title">📋 Per-Class Metrics</div>', unsafe_allow_html=True)
    r = meta["report"]
    rows = []
    for cls in CLASSES:
        if cls in r:
            rows.append({
                "Activity":  f"{ACTIVITY_ICONS.get(cls,'')} {cls}",
                "Precision": f"{r[cls]['precision']*100:.2f}%",
                "Recall":    f"{r[cls]['recall']*100:.2f}%",
                "F1-Score":  f"{r[cls]['f1-score']*100:.2f}%",
                "Support":   int(r[cls]["support"]),
            })
    st.dataframe(pd.DataFrame(rows).set_index("Activity"), use_container_width=True)

    st.markdown('<div class="section-title">🏗️ GRU Architecture</div>', unsafe_allow_html=True)
    st.code("""
Model: Sequential (PyTorch GRU-based)
─────────────────────────────────────────────
 Layer                     Output Shape
─────────────────────────────────────────────
 gru1 (GRU)                 (None, 1, 128)
 bn1 (BatchNorm1d)          (None, 1, 128)
 gru2 (GRU)                 (None, 64)
 bn2 (BatchNorm1d)          (None, 64)
 fc1 (Linear + ReLU)        (None, 64)
 fc2 (Linear + Logits)      (None, 6)
─────────────────────────────────────────────
Optimizer : Adam
Loss      : CrossEntropyLoss
""", language="text")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Insights":
    st.markdown('<div class="section-title">📈 Training History</div>', unsafe_allow_html=True)

    hist = meta["history"]
    
    # Safely identify metric keys (PyTorch commonly names them 'train_acc', 'val_acc', 'train_loss', etc.)
    acc_key = "accuracy" if "accuracy" in hist else ("train_acc" if "train_acc" in hist else "acc")
    val_acc_key = "val_accuracy" if "val_accuracy" in hist else ("val_acc" if "val_acc" in hist else None)
    
    loss_key = "loss" if "loss" in hist else ("train_loss" if "train_loss" in hist else "loss")
    val_loss_key = "val_loss" if "val_loss" in hist else None

    # Determine number of epochs based on whatever key is present
    base_key = acc_key if acc_key in hist else loss_key
    epochs = list(range(1, len(hist[base_key]) + 1))

    tab1, tab2 = st.tabs(["Accuracy", "Loss"])
    with tab1:
        acc_dict = {"Train Accuracy": hist[acc_key]}
        if val_acc_key and val_acc_key in hist:
            acc_dict["Val Accuracy"] = hist[val_acc_key]
            
        df_acc = pd.DataFrame(acc_dict, index=epochs)
        st.line_chart(df_acc)
        
    with tab2:
        loss_dict = {"Train Loss": hist[loss_key]}
        if val_loss_key and val_loss_key in hist:
            loss_dict["Val Loss"] = hist[val_loss_key]
            
        df_loss = pd.DataFrame(loss_dict, index=epochs)
        st.line_chart(df_loss)

    st.markdown('<div class="section-title">📋 Per-Class Metrics</div>', unsafe_allow_html=True)
    r = meta["report"]
    rows = []
    for cls in CLASSES:
        if cls in r:
            rows.append({
                "Activity":  f"{ACTIVITY_ICONS.get(cls,'')} {cls}",
                "Precision": f"{r[cls]['precision']*100:.2f}%",
                "Recall":    f"{r[cls]['recall']*100:.2f}%",
                "F1-Score":  f"{r[cls]['f1-score']*100:.2f}%",
                "Support":   int(r[cls]["support"]),
            })
    st.dataframe(pd.DataFrame(rows).set_index("Activity"), use_container_width=True)

    st.markdown('<div class="section-title">🏗️ GRU Architecture</div>', unsafe_allow_html=True)
    st.code("""
Model: Sequential (PyTorch GRU-based)
─────────────────────────────────────────────
 Layer                     Output Shape
─────────────────────────────────────────────
 gru1 (GRU)                 (None, 1, 128)
 bn1 (BatchNorm1d)          (None, 1, 128)
 gru2 (GRU)                 (None, 64)
 bn2 (BatchNorm1d)          (None, 64)
 fc1 (Linear + ReLU)        (None, 64)
 fc2 (Linear + Logits)      (None, 6)
─────────────────────────────────────────────
Optimizer : Adam
Loss      : CrossEntropyLoss
""", language="text")
    
    
# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown("""
    ## 🏃 Human Activity Recognition with GRU

    ### Dataset
    The **UCI HAR Dataset** contains 10,299 instances collected from 30 volunteers
    performing 6 daily activities while wearing a Samsung Galaxy S II smartphone.

    | Activity | Description |
    |---|---|
    | 🛌 LAYING | Lying flat |
    | 🪑 SITTING | Seated |
    | 🧍 STANDING | Standing upright |
    | 🚶 WALKING | Walking on flat surface |
    | ⬇️ WALKING_DOWNSTAIRS | Descending stairs |
    | ⬆️ WALKING_UPSTAIRS | Ascending stairs |

    ### Sensor Features
    **561 → 562** features derived from accelerometer and gyroscope readings:
    - Time-domain signals (tBodyAcc, tGravityAcc, tBodyGyro, …)
    - Frequency-domain signals (fBodyAcc, fBodyGyro, …)
    - Statistical measures: mean, std, max, min, MAD, energy, entropy, …

    ### Model: Gated Recurrent Unit (GRU)
    GRU is a lightweight variant of LSTM that uses **Update** and **Reset** gates
    to model sequential dependencies efficiently.

    ### Tech Stack
    `PyTorch` · `scikit-learn` · `Streamlit` · `Python 3.10+`
    """)