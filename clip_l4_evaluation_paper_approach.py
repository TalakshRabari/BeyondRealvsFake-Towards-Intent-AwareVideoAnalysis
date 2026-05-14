"""
================================================================================
  IntentHQ — Multimodal Intent Recognition
  Merge Embeddings + 5-Fold CV Evaluation
================================================================================

BEFORE RUNNING:
  1. Upload these to a NEW Kaggle dataset called "embeddings-vitl14":
       - video_embs_vitl14.pt
       - text_embs_vitl14.pt

  2. Your existing audio .pt files stay in their current dataset

  3. Set AUDIO_PATH to your existing WavLM embeddings path

  4. Internet: OFF (not needed for training)
     GPU: T4 ON
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 0 — CONFIG  (only edit these paths)
# ══════════════════════════════════════════════════════════════════════════════

# ── Your existing WavLM audio embeddings ──────────────────────────────────────
AUDIO_PATH = "/kaggle/input/embeddings-feature/audio_embs.pt"

# ── Newly extracted CLIP ViT-L/14 embeddings ─────────────────────────────────
VIDEO_PATH = "/kaggle/input/datasets/your-username/embeddings-vitl114/embeddings_vitl14/text_embs_vitl14.pt"
TEXT_PATH  = "/kaggle/input/datasets/your-username/embeddings-vitl114/embeddings_vitl14/text_embs_vitl14.pt"

# ── Dataset CSV ───────────────────────────────────────────────────────────────
CSV_URL    = "https://raw.githubusercontent.com/atrey-a/intent-hq/main/dataset.csv"

# ── Hyperparameters (matching paper Section V-D) ─────────────────────────────
EMBED_DIM   = 768
NUM_CLASSES = 23
BATCH_SIZE  = 32
EPOCHS      = 30
LR          = 1e-4
WEIGHT_DECAY= 1e-5
DROPOUT     = 0.3
N_SPLITS    = 5
SEED        = 42
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device : {DEVICE}")
print(f"Config : embed={EMBED_DIM}, classes={NUM_CLASSES}, "
      f"epochs={EPOCHS}, lr={LR}, folds={N_SPLITS}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — LOAD EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("STEP 1: Loading embeddings")
print("="*60)

audio_embs = torch.load(AUDIO_PATH, map_location='cpu')
video_embs = torch.load(VIDEO_PATH, map_location='cpu')
text_embs  = torch.load(TEXT_PATH,  map_location='cpu')

print(f"Audio embeddings : {len(audio_embs)} videos")
print(f"Video embeddings : {len(video_embs)} videos")
print(f"Text  embeddings : {len(text_embs)} videos")

# Check one sample to confirm dimensions
sample_key = list(video_embs.keys())[0]
print(f"\nSample video emb shape : {video_embs[sample_key].shape}")
print(f"Sample text  emb shape : {text_embs[sample_key].shape}")
sample_key_a = list(audio_embs.keys())[0]
print(f"Sample audio emb shape : {audio_embs[sample_key_a].shape}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — ALIGN WITH CSV  (keep only common video IDs)
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("STEP 2: Aligning with CSV labels")
print("="*60)

df = pd.read_csv(CSV_URL)
print(f"CSV total videos : {len(df)}")
print(f"Columns          : {df.columns.tolist()}")

# Normalize all keys to string for safe comparison
audio_keys = set(str(k) for k in audio_embs.keys())
video_keys = set(str(k) for k in video_embs.keys())
text_keys  = set(str(k) for k in text_embs.keys())
csv_keys   = set(df['link_hash'].astype(str))

common_ids = audio_keys & video_keys & text_keys & csv_keys
print(f"\nAudio keys   : {len(audio_keys)}")
print(f"Video keys   : {len(video_keys)}")
print(f"Text  keys   : {len(text_keys)}")
print(f"CSV   keys   : {len(csv_keys)}")
print(f"Common (all 3 modalities) : {len(common_ids)}")

# If there's a key format mismatch, show examples
if len(common_ids) < 100:
    print("\n⚠ WARNING: Very few common IDs found!")
    print(f"  Audio key example  : {list(audio_keys)[:3]}")
    print(f"  Video key example  : {list(video_keys)[:3]}")
    print(f"  CSV key example    : {list(csv_keys)[:3]}")
    print("\n  → Check if audio keys need reformatting (see KEY MISMATCH FIX below)")

# Filter CSV to common IDs only
df_filtered = df[df['link_hash'].astype(str).isin(common_ids)].reset_index(drop=True)
print(f"\nFiltered dataset : {len(df_filtered)} videos")

# Class distribution check
print(f"Class distribution (min/max per class):")
class_counts = df_filtered['class_index'].value_counts()
print(f"  Min : {class_counts.min()} | Max : {class_counts.max()} | "
      f"Mean : {class_counts.mean():.1f}")


# ══════════════════════════════════════════════════════════════════════════════
#  KEY MISMATCH FIX — run this block if common_ids < 100
#  (uncomment if needed)
# ══════════════════════════════════════════════════════════════════════════════

# # If audio keys are integers or different format, remap them:
# # Option A: audio keys are integers → convert to string
# audio_embs = {str(k): v for k, v in audio_embs.items()}
#
# # Option B: audio keys are full URLs → extract video ID
# import re
# audio_embs = {
#     re.search(r'(?:v=|/)([a-zA-Z0-9_-]{11})', k).group(1)
#     if re.search(r'(?:v=|/)([a-zA-Z0-9_-]{11})', k) else k: v
#     for k, v in audio_embs.items()
# }
#
# # Option C: audio keys are row indices → map via CSV order
# # audio_embs = {df['link_hash'].iloc[i]: v for i, v in enumerate(audio_embs.values())}


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — BUILD ALIGNED TENSORS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("STEP 3: Building aligned tensors")
print("="*60)

video_ids = df_filtered['link_hash'].astype(str).tolist()
labels    = df_filtered['class_index'].tolist()

V = torch.stack([video_embs[vid] for vid in video_ids])   # (N, 768)
A = torch.stack([audio_embs[vid] for vid in video_ids])   # (N, 768)
T = torch.stack([text_embs[vid]  for vid in video_ids])   # (N, 768)
Y = torch.tensor(labels, dtype=torch.long)                 # (N,)

print(f"V (video) : {V.shape}")
print(f"A (audio) : {A.shape}")
print(f"T (text)  : {T.shape}")
print(f"Y (label) : {Y.shape}")
print(f"\nAll NaN check — V:{torch.isnan(V).any()} "
      f"A:{torch.isnan(A).any()} T:{torch.isnan(T).any()}")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — DATASET
# ══════════════════════════════════════════════════════════════════════════════

class IntentDataset(Dataset):
    def __init__(self, V, A, T, Y):
        self.V, self.A, self.T, self.Y = V, A, T, Y

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, i):
        return self.V[i], self.A[i], self.T[i], self.Y[i]


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — MODEL  (matches paper Section V-C)
# ══════════════════════════════════════════════════════════════════════════════

class IntentMLP(nn.Module):
    """
    Paper: freeze encoders → projection heads → concatenate → MLP classifier
    Projection head: 2-layer MLP with ReLU → shared 768-dim latent space
    Classifier: lightweight MLP on concatenated [V+A+T]
    """
    def __init__(self, embed_dim=768, num_classes=23, dropout=0.3):
        super().__init__()

        # 2-layer projection heads (paper Section V-D: "two-layer projection
        # head with ReLU activation, mapping embeddings into shared 768-dim")
        def make_proj(in_dim):
            return nn.Sequential(
                nn.Linear(in_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, embed_dim)
            )

        self.video_proj = make_proj(embed_dim)
        self.audio_proj = make_proj(embed_dim)
        self.text_proj  = make_proj(embed_dim)

        # MLP classifier on concatenated embeddings: 768*3 = 2304
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 3, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, v, a, t):
        v = F.normalize(self.video_proj(v), dim=-1)
        a = F.normalize(self.audio_proj(a), dim=-1)
        t = F.normalize(self.text_proj(t),  dim=-1)
        fused = torch.cat([v, a, t], dim=-1)   # (B, 2304)
        return self.classifier(fused)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 6 — LOSS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes=23, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.cls = classes

    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        smooth_val = self.smoothing / (self.cls - 1)
        one_hot = torch.full_like(pred, smooth_val)
        one_hot.scatter_(1, target.unsqueeze(1), confidence)
        log_prob = F.log_softmax(pred, dim=-1)
        return -(one_hot * log_prob).sum(dim=-1).mean()


class SphereFaceLoss(nn.Module):
    """Multiplicative angular margin"""
    def __init__(self, num_classes=23, in_features=256, m=1.35, s=64.0):
        super().__init__()
        self.m = m
        self.s = s
        self.W = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.W)

    def forward(self, x, labels):
        # Normalize weights and features
        W = F.normalize(self.W, dim=1)
        x = F.normalize(x, dim=1)
        cos_theta = torch.clamp(x @ W.T, -1 + 1e-7, 1 - 1e-7)
        return F.cross_entropy(self.s * cos_theta, labels)


class ArcFaceLoss(nn.Module):
    """Additive angular margin — unstable, use smaller m"""
    def __init__(self, num_classes=23, in_features=256, m=0.20, s=64.0):
        super().__init__()
        self.m = m
        self.s = s
        self.W = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.W)

    def forward(self, x, labels):
        W = F.normalize(self.W, dim=1)
        x = F.normalize(x, dim=1)
        cos_theta = torch.clamp(x @ W.T, -1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos_theta)
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        output = torch.cos(theta + self.m * one_hot)
        return F.cross_entropy(self.s * output, labels)


class CosFaceLoss(nn.Module):
    """Additive cosine margin"""
    def __init__(self, num_classes=23, in_features=256, m=0.35, s=64.0):
        super().__init__()
        self.m = m
        self.s = s
        self.W = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.W)

    def forward(self, x, labels):
        W = F.normalize(self.W, dim=1)
        x = F.normalize(x, dim=1)
        cos_theta = x @ W.T
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        output = self.s * (cos_theta - self.m * one_hot)
        return F.cross_entropy(output, labels)


class CombinedLoss(nn.Module):
    """SphereFace + Label Smoothing — try this for best result"""
    def __init__(self, alpha=0.6, num_classes=23, in_features=256):
        super().__init__()
        self.alpha  = alpha
        self.sphere = SphereFaceLoss(num_classes, in_features)
        self.smooth = LabelSmoothingLoss(num_classes, smoothing=0.1)

    def forward(self, x, labels):
        return (self.alpha * self.sphere(x, labels) +
                (1 - self.alpha) * self.smooth(x, labels))


# ── Pick which loss to use ────────────────────────────────────────────────────
# Options: 'cross_entropy', 'label_smooth', 'sphereface',
#          'arcface', 'cosface', 'combined'
LOSS_FN = 'combined'

def get_loss(name, num_classes=NUM_CLASSES, in_features=256):
    losses = {
        'cross_entropy' : nn.CrossEntropyLoss(),
        'label_smooth'  : LabelSmoothingLoss(num_classes, 0.1),
        'sphereface'    : SphereFaceLoss(num_classes, in_features),
        'arcface'       : ArcFaceLoss(num_classes, in_features, m=0.20, s=64.0),
        'cosface'       : CosFaceLoss(num_classes, in_features),
        'combined'      : CombinedLoss(0.6, num_classes, in_features),
    }
    return losses[name]


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 7 — TRAIN + EVAL ONE FOLD
# ══════════════════════════════════════════════════════════════════════════════

def run_fold(fold, train_idx, val_idx):
    print(f"\n{'='*60}")
    print(f"  FOLD {fold+1}/{N_SPLITS}  |  "
          f"train={len(train_idx)}  val={len(val_idx)}")
    print(f"{'='*60}")

    # Datasets & loaders
    train_ds = IntentDataset(V[train_idx], A[train_idx],
                              T[train_idx], Y[train_idx])
    val_ds   = IntentDataset(V[val_idx],   A[val_idx],
                              T[val_idx],   Y[val_idx])

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=2, pin_memory=True)

    # Model & optimizer
    model     = IntentMLP(EMBED_DIM, NUM_CLASSES, DROPOUT).to(DEVICE)
    criterion = get_loss(LOSS_FN).to(DEVICE)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters())
        if hasattr(criterion, 'parameters') else model.parameters(),
        lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    best_val_acc = 0.0
    best_state   = None

    for epoch in range(EPOCHS):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss = train_correct = train_total = 0

        for v, a, t, y in train_dl:
            v, a, t, y = (v.to(DEVICE), a.to(DEVICE),
                          t.to(DEVICE), y.to(DEVICE))
            optimizer.zero_grad()
            logits = model(v, a, t)
            loss   = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss    += loss.item() * len(y)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total   += len(y)

        scheduler.step()
        train_acc = train_correct / train_total

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for v, a, t, y in val_dl:
                v, a, t = v.to(DEVICE), a.to(DEVICE), t.to(DEVICE)
                logits  = model(v, a, t)
                val_preds.extend(logits.argmax(1).cpu().tolist())
                val_true.extend(y.tolist())

        val_acc = accuracy_score(val_true, val_preds)
        val_f1  = f1_score(val_true, val_preds, average='weighted')

        print(f"  Ep {epoch+1:2d}/{EPOCHS} | "
              f"loss={train_loss/train_total:.4f} | "
              f"train_acc={train_acc:.4f} | "
              f"val_acc={val_acc:.4f} | "
              f"val_f1={val_f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone()
                            for k, v in model.state_dict().items()}

    # ── Final eval on best checkpoint ─────────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()
    final_preds, final_true = [], []
    with torch.no_grad():
        for v, a, t, y in val_dl:
            v, a, t = v.to(DEVICE), a.to(DEVICE), t.to(DEVICE)
            logits  = model(v, a, t)
            final_preds.extend(logits.argmax(1).cpu().tolist())
            final_true.extend(y.tolist())

    fold_acc = accuracy_score(final_true, final_preds)
    fold_f1  = f1_score(final_true, final_preds, average='weighted')
    fold_cm  = confusion_matrix(final_true, final_preds)

    print(f"\n  ✓ Fold {fold+1} best → acc={fold_acc:.4f} | f1={fold_f1:.4f}")
    return fold_acc, fold_f1, fold_cm


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 8 — 5-FOLD CROSS VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print(f"STEP 8: 5-Fold CV  |  Loss: {LOSS_FN}")
print("="*60)

skf       = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
labels_np = Y.numpy()

fold_accs, fold_f1s, fold_cms = [], [], []

for fold, (train_idx, val_idx) in enumerate(
        skf.split(np.zeros(len(Y)), labels_np)):

    train_idx = torch.tensor(train_idx)
    val_idx   = torch.tensor(val_idx)
    acc, f1, cm = run_fold(fold, train_idx, val_idx)
    fold_accs.append(acc)
    fold_f1s.append(f1)
    fold_cms.append(cm)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 9 — FINAL RESULTS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  FINAL RESULTS — 5-FOLD CROSS VALIDATION")
print("="*60)

for i, (acc, f1) in enumerate(zip(fold_accs, fold_f1s)):
    print(f"  Fold {i+1} : acc={acc*100:.2f}%  f1={f1:.4f}")

mean_acc = np.mean(fold_accs) * 100
std_acc  = np.std(fold_accs)  * 100
mean_f1  = np.mean(fold_f1s)

print(f"\n  Mean Accuracy : {mean_acc:.2f}% ± {std_acc:.2f}%")
print(f"  Mean F1-Score : {mean_f1:.4f}")
print(f"\n  Paper's best  : 52.50%")
delta = mean_acc - 52.50
sign  = '+' if delta >= 0 else ''
print(f"  Your result   : {mean_acc:.2f}%  ({sign}{delta:.2f}% vs paper)")
print("="*60)

# Per-class accuracy
mean_cm = np.mean(fold_cms, axis=0)
per_class_acc = mean_cm.diagonal() / mean_cm.sum(axis=1)
print("\n  Per-class accuracy (averaged over folds):")
for cls_idx, acc in enumerate(per_class_acc):
    print(f"    Class {cls_idx:2d} : {acc*100:.1f}%")