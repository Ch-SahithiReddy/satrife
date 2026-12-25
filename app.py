"""
Satellite Temporal Resolution Enhancement — Streamlit Demo (real model)

Run with: streamlit run app.py

Before running, make sure this folder has:
  model/IFNet_HDv3.py
  model/RIFE_HDv3.py
  checkpoints/flownet_finetuned.pkl
"""

import io
import os
import sys

import numpy as np
import streamlit as st
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

st.set_page_config(page_title="Satellite Temporal Enhancement", layout="wide")

TARGET_SIZE = (256, 256)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoints", "flownet_finetuned.pkl")

sys.path.insert(0, BASE_DIR)


@st.cache_resource
def load_model():
    from model.RIFE_HDv3 import Model

    m = Model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    m.flownet.load_state_dict(state_dict)
    m.eval()
    return m, device


def load_image(uploaded_file):
    img = Image.open(uploaded_file).convert("RGB").resize(TARGET_SIZE)
    return np.array(img)


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def to_numpy_img(t: torch.Tensor) -> np.ndarray:
    return (t.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


def score(pred: np.ndarray, gt: np.ndarray):
    p = psnr_fn(gt, pred, data_range=255)
    s = ssim_fn(gt, pred, channel_axis=2, data_range=255)
    return p, s


# --- Load model once, cached across reruns ---
model_error = None
model, device = None, None
try:
    model, device = load_model()
except Exception as e:
    model_error = str(e)


st.title("🛰️ Satellite Temporal Resolution Enhancement")
st.caption("Fine-tuned RIFE reconstructs the missing frame between two satellite observations.")

if model_error:
    st.error(
        f"Model failed to load: {model_error}\n\n"
        "Check that model/IFNet_HDv3.py, model/RIFE_HDv3.py, and "
        "checkpoints/flownet_finetuned.pkl are all present."
    )
    st.stop()
else:
    st.success(f"Fine-tuned RIFE model loaded ({device.upper()}).")

col1, col2, col3 = st.columns(3)
with col1:
    t0_file = st.file_uploader("Upload Frame T0 (earlier)", type=["jpg", "jpeg", "png"], key="t0")
with col2:
    t1_file = st.file_uploader("Upload Frame T1 — ground truth (optional, for scoring)", type=["jpg", "jpeg", "png"], key="t1")
with col3:
    t2_file = st.file_uploader("Upload Frame T2 (later)", type=["jpg", "jpeg", "png"], key="t2")

if t0_file and t2_file:
    t0 = load_image(t0_file)
    t2 = load_image(t2_file)

    st.divider()
    generate = st.button("Generate T1", type="primary")

    if generate:
        with st.spinner("Running fine-tuned RIFE inference..."):
            t0_tensor = to_tensor(t0).unsqueeze(0).to(device)
            t2_tensor = to_tensor(t2).unsqueeze(0).to(device)
            with torch.no_grad():
                pred_tensor = model.inference(t0_tensor, t2_tensor)
            pred = to_numpy_img(pred_tensor.squeeze(0).cpu())

        display_cols = st.columns(3)
        display_cols[0].image(t0, caption="Frame T0", use_container_width=True)
        display_cols[1].image(pred, caption="Predicted T1 (fine-tuned RIFE)", use_container_width=True)
        display_cols[2].image(t2, caption="Frame T2", use_container_width=True)

        if t1_file:
            gt = load_image(t1_file)
            p, s = score(pred, gt)

            st.divider()
            st.subheader("Evaluation against real T1")
            m1, m2 = st.columns(2)
            m1.metric("PSNR", f"{p:.2f} dB")
            m2.metric("SSIM", f"{s:.4f}")

            st.subheader("Actual T1 vs Predicted T1")
            gt_cols = st.columns(2)
            gt_cols[0].image(gt, caption="Actual T1 (ground truth)", use_container_width=True)
            gt_cols[1].image(pred, caption="Predicted T1", use_container_width=True)
        else:
            st.caption("Upload a ground-truth T1 as well to see PSNR/SSIM scoring.")
else:
    st.info("Upload Frame T0 and Frame T2 to begin. T1 is optional and only used for scoring.")
