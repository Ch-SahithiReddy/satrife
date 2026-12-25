# SatRIFE — Satellite Temporal Resolution Enhancement

> **Live Demo:** [satrife-app-earth.streamlit.app](https://satrife-app-earth.streamlit.app/)

Satellite imagery often has temporal gaps between consecutive passes. **SatRIFE** uses a fine-tuned **RIFE** (`IFNet_HDv3` / `RIFE_HDv3`) optical-flow model in PyTorch to synthesize intermediate satellite frames from a pair of consecutive captures, paired with a Streamlit interface for visual inspection and quantitative scoring.

## How It Works
Given two `256×256` RGB satellite frames ($t=0$ and $t=1$), the flow network estimates bi-directional intermediate optical flow and warps both inputs to reconstruct the mid-frame ($t=0.5$). When a ground-truth middle frame is supplied, the app computes **PSNR** and **SSIM** (`scikit-image`) directly alongside the visual comparison.

## Repository Layout
```text
satrife/
├── app.py                  # Streamlit interface, tensor preprocessing & PSNR/SSIM scoring
├── model/
│   ├── IFNet_HDv3.py       # Multi-scale intermediate flow network
│   └── RIFE_HDv3.py        # Model wrapper and inference logic
├── checkpoints/            # Place fine-tuned weights here (excluded from repo)
├── requirements.txt
└── LICENSE
```

> **Note on model weights:** Trained checkpoint weights (`checkpoints/flownet_finetuned.pkl`) are intentionally excluded from this public repository.

## Running Locally
```bash
pip install -r requirements.txt
# Place your trained flownet checkpoint at checkpoints/flownet_finetuned.pkl
streamlit run app.py
```

The app automatically selects CUDA when a GPU is available and falls back to CPU otherwise.

## License
All rights reserved. See [`LICENSE`](./LICENSE).
