# Beyond Real vs. Fake: Loss Function and Encoder Analysis for Intent-Aware Video Classification

Experimental study based on **"Beyond Real versus Fake: Towards Intent-Aware Video Analysis"** (IEEE TBIOM, 2026) by Atreya et al. We investigate two underexplored dimensions of multimodal intent recognition: **loss function design** and **visual encoder backbone choice** on the IntentHQ benchmark.

---

## Overview

Existing deepfake detection frames the problem as binary (real vs. fake). This work follows Atreya et al.'s paradigm shift — predicting the **intent** behind a video across 23 fine-grained categories (e.g., Financial Fraud, Fear-mongering, Tutorial, Whistle-blowing).

We run two controlled experiments on a reconstructed subset of 3,200 IntentHQ videos:

| Experiment | Encoder | Best Loss | Accuracy | F1 |
|---|---|---|---|---|
| Base Paper | CLIP ViT-L/14 | Cross-Entropy | 52.5% | 0.445 |
| Experiment 1 (ours) | CLIP ViT-L/14 | SphereFace + Label Smoothing | 51.14% | 0.500 |
| Experiment 2 (ours) | CLIP ViT-B/32 | SphereFace | **55.20%** | 0.487 |

Our best result (ViT-B/32 + SphereFace) **surpasses the base paper by +2.7%** despite training on only 62% of the original dataset.

---

## Repository Structure

```
INTENTRECOGNITION/
├── clip_b32_evaluation_praposed_approach.py   # Experiment 2: ViT-B/32 + all loss functions
├── clip_l4_evaluation_paper_approach.py       # Experiment 1: ViT-L/14 + all loss functions
├── extract_embeddings_from_youtube_videp.py   # Download videos + extract ViT-B/32 features
├── extract_embeddings_vitl4.py                # Download videos + extract ViT-L/14 features
└── README.md
```


## Dataset: IntentHQ

IntentHQ (Atreya et al., 2026) contains 5,168 YouTube videos across 23 intent categories under five macro-groups:

| Macro-Group | Categories |
|---|---|
| Deception | Fake expertise, Financial fraud, Social engineering |
| Emotional Engagement | Comedy, Drama, Fear-mongering, Outrage, Viral sensationalism |
| Information Delivery | Academic, Tutorial, Conspiracy, Pseudoscience, News |
| Persuasion | Direct/Indirect/Influencer marketing, Political propaganda, Religious proselytizing, Social movement advocacy |
| Reputation | Character assassination, Whistle-blowing, Life documentation, Personal promotion |

> **Note on reproducibility:** The dataset is distributed as YouTube video IDs only — no hosted video files. At the time of our access, ~38% of URLs were unavailable (removed, restricted, or geo-blocked), yielding **3,200 of 5,168 videos**. Our reconstruction pipeline is documented below.

---

## Installation

```bash
git clone https://github.com/TalakshRabari/BeyondRealvsFake-Towards-Intent-AwareVideoAnalysis
cd your-repo-name
pip install -r requirements.txt
```

**requirements.txt includes:**
```
torch>=2.1
transformers>=4.40
openai-clip
yt-dlp
openai-whisper
ffmpeg-python
```

> Hardware used: Kaggle notebooks with NVIDIA T4 GPU (16GB VRAM), mixed-precision fp16.

---

## Usage

### 1. Extract Features

```bash
# For Experiment 2 (ViT-B/32)
python extract_embeddings_from_youtube_videp.py

# For Experiment 1 (ViT-L/14)
python extract_embeddings_vitl4.py
```

### 2. Run Experiments

```bash
# Experiment 1 — Base paper approach (CLIP ViT-L/14)
python clip_l4_evaluation_paper_approach.py

# Experiment 2 — Proposed approach (CLIP ViT-B/32)
python clip_b32_evaluation_praposed_approach.py
```
## Loss Functions

| Loss | Key Idea | Hyperparameters |
|---|---|---|
| Cross-Entropy | Standard softmax baseline | — |
| Label Smoothing | Softens one-hot targets | ε = 0.1 |
| Focal Loss | Down-weights easy examples | γ = 2 |
| ArcFace | Additive angular margin | m = 0.5, s = 64 |
| CosFace | Additive cosine margin | m = 0.35, s = 64 |
| SphereFace | Multiplicative angular margin | m = 4, s = 64 |
| SphereFace + LS | Angular margin + regularization | m = 4, s = 64, ε = 0.1 |

---

## Results

### Experiment 1 — CLIP ViT-L/14

| Loss Function | Accuracy | F1 Score |
|---|---|---|
| SphereFace + Label Smoothing | 51.14% | 0.5002 |
| ArcFace | 50.96%  | 0.5001  |
| CosFace |  50.86%   | 0.4921 |
| SphereFace |  49.99%  | 0.4881 |
| Label Smoothing | 49.53%  | 0.4752 |
| Cross-Entropy  | 48.95% | 0.4722 |


paper's best : 52.50%

### Experiment 2 — CLIP ViT-B/32

| Loss Function | Accuracy | F1 Score |
|---|---|---|
| **SphereFace** | **55.20%** | **0.4865** |
| Focal + LabelSmoothing  | 53.50% | 0.4680 |
| Label Smoothing | 54.37% | 0.4834 |
| CosFace | 54.12% | 0.4710 |
| Focal   | 53.69% |  0.4795 |
| ArcFace | 41.81% | 0.3304 |

paper's best : 52.50%

> ArcFace collapses with ViT-B/32 — its fixed margin (m=0.5) is poorly matched to ViT-B/32's embedding geometry. Angular margin hyperparameters should be tuned per encoder.

---

## Key Findings

- Angular margin losses consistently outperform cross-entropy for intent recognition (+2–2.2 pp with ViT-L/14).
- CLIP ViT-B/32 outperforms the larger ViT-L/14 across nearly all loss functions — coarser 32×32 patches capture more global, scene-level semantics better aligned with high-level intent cues.
- The combined SphereFace + Label Smoothing addresses both inter-class discrimination and prediction calibration.
- ArcFace's performance is highly sensitive to encoder choice — hyperparameters must not be transferred across backbones.

---

## Architecture

The model aligns three modalities via three-way InfoNCE contrastive pretraining, then fine-tunes an MLP classifier:

```
Video  → CLIP ViT-B/32 (512d)  ─┐
Audio  → WavLM (768d → 512d)   ─┼─ Shared Latent Space → MLP → 23-class Intent
Text   → CLIP Text Encoder     ─┘
```

---

## Citation

If you use this code or findings, please cite the base paper:

```
@article{atreya2026intenthq,
  title={Beyond Real versus Fake: Towards Intent-Aware Video Analysis},
  journal={IEEE Transactions on Biometrics, Behavior, and Identity Science},
  year={2026}
}
```

---

## Report & Resources

- 📝 [Overleaf / LaTeX Source](https://www.overleaf.com/project/6a053837fc8b7dd6fc759130)

---

## Authors

Talaksh Rabari — talakshrabari2017@gmail.com
Swayam Patel— swayam0413@gmail.com 
*M.Tech (Software Systems) 2025-27, Dhirubhai Ambani University*