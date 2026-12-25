# SatRIFE — Satellite Temporal Resolution Enhancement

> **Try the Live Model:** [satrife-app-earth.streamlit.app](https://satrife-app-earth.streamlit.app/)

Earth-observation satellites revisit a given region at fixed orbital intervals, leaving temporal blind spots during fast-changing events such as flooding, weather fronts, and coastal or urban shifts. **SatRIFE** addresses this by framing temporal enhancement as **optical-flow frame interpolation**: given two consecutive satellite captures ($T_0$ and $T_2$), a fine-tuned deep neural network synthesizes the missing intermediate observation ($T_1$) and quantitatively evaluates reconstruction fidelity against ground truth.

---

## Why This Matters
Acquiring higher temporal frequency through additional satellite passes is expensive and constrained by orbital mechanics. Learned intermediate-flow interpolation recovers smooth spatial transitions between existing passes—preserving terrain edges, coastlines, and structural continuity far better than linear pixel blending.

---

## Deep Learning Architecture (`IFNet_HDv3` / `RIFE`)

Rather than predicting pixels directly from scratch, SatRIFE estimates dense **bidirectional optical flow** in a coarse-to-fine pyramid and warps both endpoint frames before adaptive fusion:

```text
Input Pair (T0, T2) [256×256 RGB]
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  IFNet — 3 Cascaded IFBlocks (scales: 4 → 2 → 1)         │
│  • 90-channel residual conv blocks with PReLU            │
│  • Bidirectional symmetry-enforced flow (T0→T2 & T2→T0)  │
│  • Transposed-conv upsampling of flow + occlusion mask   │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
        Differentiable Backward Warping of T0 & T2
                           │
                           ▼
     Learned Sigmoid Mask Fusion:  M ⊙ Warp(T0) + (1 − M) ⊙ Warp(T2)
                           │
                           ▼
     Predicted Mid-Frame T1  ──►  PSNR (dB) & SSIM Scoring
```

### Key Technical Details
- **Multi-Scale Residual Flow Blocks (`model/IFNet_HDv3.py`):** Three `IFBlock` stages refine intermediate motion fields from coarse (`1/4` scale) to full resolution (`1/1`), allowing the network to handle both broad cloud/atmospheric drift and fine ground geometry.
- **Symmetry-Enforced Bidirectional Estimation:** Each stage runs forward (`T0 → T2`) and swapped (`T2 → T0`) passes and averages the reversed flows and masks, enforcing temporal symmetry and reducing warping artifacts.
- **Optimization & Regularization (`model/RIFE_HDv3.py`):** Uses `AdamW` with L1 reconstruction error, Sobel edge-aware flow smoothness regularization, and end-point error (`EPE`) tracking, with PyTorch `DistributedDataParallel (DDP)` support for multi-GPU training.
- **Quantitative Evaluation (`app.py`):** When an optional ground-truth mid-frame $T_1$ is uploaded, the Streamlit app computes **PSNR** (signal fidelity in dB) and **SSIM** (structural similarity) via `scikit-image` alongside a visual comparison.

---

## Repository Structure
```text
satrife/
├── app.py                  # Streamlit UI, tensor pipeline, inference & PSNR/SSIM metrics
├── model/
│   ├── IFNet_HDv3.py       # 3-stage coarse-to-fine intermediate flow network
│   └── RIFE_HDv3.py        # Model wrapper, AdamW + Sobel/EPE training & inference logic
├── checkpoints/            # Fine-tuned checkpoint path (weights excluded from public repo)
├── requirements.txt
└── LICENSE
```

> **Note on model weights:** Trained weights (`checkpoints/flownet_finetuned.pkl`) are intentionally excluded from this public repository. You can test the live fine-tuned model directly at [satrife-app-earth.streamlit.app](https://satrife-app-earth.streamlit.app/).

---

## Running Locally
```bash
pip install -r requirements.txt
# Place your trained flownet checkpoint at checkpoints/flownet_finetuned.pkl
streamlit run app.py
```
The inference pipeline automatically selects CUDA when a GPU is available and falls back to CPU otherwise.

## Technologies
`Python` · `PyTorch` · `Optical Flow / CNNs` · `scikit-image` · `NumPy` · `Streamlit`

## License
All rights reserved. See [`LICENSE`](./LICENSE).
