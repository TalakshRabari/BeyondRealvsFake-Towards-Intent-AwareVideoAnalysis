# ==========================================================
# INTENTHQ MULTIMODAL INTENT RECOGNITION 
# ==========================================================

import os, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

import json
from datetime import datetime

# Results storage
all_results = {}
RESULTS_PATH = "/kaggle/working/results.json"


# ==========================================================
# CONFIGURATION
# ==========================================================

PT_DIRS = [
    "/kaggle/input/datasets/your-username/embeddings-feature"
]

CSV_URL = "https://raw.githubusercontent.com/atrey-a/intent-hq/main/dataset.csv"

BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3
NUM_CLASSES = 23


# ==========================================================
# LOAD LABEL MAP
# ==========================================================

df = pd.read_csv(CSV_URL)

label_map = dict(
    zip(df["link_hash"].str.strip(), df["class_index"])
)

print("Total labeled videos:", len(label_map))


# ==========================================================
# LOAD CLIP TEXT ENCODER
# ==========================================================

clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(device)

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

clip_model.eval()


def encode_text(text):

    if not text or not str(text).strip():
        return torch.zeros(512)

    text = str(text)[:300]

    with torch.no_grad():

        inputs = clip_processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(device)

        outputs = clip_model.text_model(**inputs)

        text_features = clip_model.text_projection(
            outputs.pooler_output
        )

        text_features = text_features / (
            text_features.norm(dim=-1, keepdim=True) + 1e-8
        )

    return text_features.squeeze(0).cpu()


# ==========================================================
# LOAD DATASET
# ==========================================================

all_audio = []
all_video = []
all_text = []
all_labels = []

pt_files = []

for d in PT_DIRS:
    pt_files.extend(glob.glob(f"{d}/*.pt"))

print("Found:", len(pt_files), "files")


for path in tqdm(pt_files):

    data = torch.load(path, map_location="cpu")

    yt_id = data["yt_id"]

    if yt_id not in label_map:
        continue

    audio_emb = data["audio_emb"]
    video_emb = data["video_emb"]

    if video_emb is None:
        video_emb = torch.zeros(512)

    text_emb = encode_text(data["text"])

    audio_emb /= audio_emb.norm() + 1e-8
    video_emb /= video_emb.norm() + 1e-8

    all_audio.append(audio_emb)
    all_video.append(video_emb)
    all_text.append(text_emb)

    all_labels.append(label_map[yt_id])


A = torch.stack(all_audio)
V = torch.stack(all_video)
T = torch.stack(all_text)
y = torch.tensor(all_labels)

print("Dataset size:", len(y))


# ==========================================================
# REMOVE RARE CLASSES (<2 samples)
# ==========================================================

y_np = y.numpy()

unique, counts = np.unique(y_np, return_counts=True)

valid_classes = unique[counts >= 2]

mask = np.isin(y_np, valid_classes)

A = A[mask]
V = V[mask]
T = T[mask]
y = y[mask]

from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()

y = torch.tensor(
    label_encoder.fit_transform(y.cpu().numpy()),
    dtype=torch.long
)
# ==========================================================
# DATASET CLASS
# ==========================================================

class MultiModalDataset(Dataset):

    def __init__(self, A, V, T, y):

        self.A = A
        self.V = V
        self.T = T
        self.y = y

    def __len__(self):

        return len(self.y)

    def __getitem__(self, idx):

        return (
            self.A[idx],
            self.V[idx],
            self.T[idx],
            self.y[idx]
        )


# ==========================================================
# PROJECTION HEADS
# ==========================================================

class ProjectionHead(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 768)
        )

    def forward(self, x):

        return self.net(x)


audio_proj = ProjectionHead(A.shape[1]).to(device)
video_proj = ProjectionHead(V.shape[1]).to(device)
text_proj = ProjectionHead(T.shape[1]).to(device)


# ==========================================================
# CONTRASTIVE LOSS
# ==========================================================

def contrastive_loss(a, b, temp=0.07):

    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)

    logits = torch.matmul(a, b.T) / temp

    labels = torch.arange(a.size(0)).to(device)

    return F.cross_entropy(logits, labels)


def three_way_loss(v, a, t):

    return (
        contrastive_loss(t, v)
        + contrastive_loss(v, a)
        + contrastive_loss(a, t)
    )


# ==========================================================
# TRAIN PROJECTION HEADS
# ==========================================================

print("\nTraining projection heads...")

optimizer_proj = torch.optim.AdamW(
    list(audio_proj.parameters())
    + list(video_proj.parameters())
    + list(text_proj.parameters()),
    lr=2e-4
)

A = A.to(device)
V = V.to(device)
T = T.to(device)


for epoch in range(50):

    optimizer_proj.zero_grad()

    loss = three_way_loss(
        video_proj(V),
        audio_proj(A),
        text_proj(T)
    )

    loss.backward()
    optimizer_proj.step()

    if epoch % 5 == 0:

        print("Epoch:", epoch, "Loss:", loss.item())


# ==========================================================
# FREEZE PROJECTION HEADS
# ==========================================================

for p in audio_proj.parameters():
    p.requires_grad = False

for p in video_proj.parameters():
    p.requires_grad = False

for p in text_proj.parameters():
    p.requires_grad = False


# ==========================================================
# FOCAL LOSS
# ==========================================================

# class FocalLoss(nn.Module):

#     def __init__(self, gamma=2, alpha=None):

#         super().__init__()

#         self.gamma = gamma
#         self.alpha = alpha

#     def forward(self, inputs, targets):

#         ce_loss = F.cross_entropy(
#             inputs,
#             targets,
#             reduction="none"
#         )

#         pt = torch.exp(-ce_loss)

#         loss = (1 - pt) ** self.gamma * ce_loss

#         if self.alpha is not None:

#             alpha_t = self.alpha[targets]

#             loss = alpha_t * loss

#         return loss.mean()

class FocalLoss(nn.Module):

    def __init__(self, gamma=2, alpha=None):

        super().__init__()

        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):

        ce_loss = F.cross_entropy(
            inputs,
            targets,
            reduction="none"
        )

        pt = torch.exp(-ce_loss)

        loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:

            alpha_t = self.alpha.gather(0, targets)

            loss = alpha_t * loss

        return loss.mean()

# COMPUTE CLASS WEIGHTS

# class_weights = compute_class_weight(
#     class_weight="balanced",
#     classes=np.unique(y.cpu().numpy()),
#     y=y.cpu().numpy()
# )

# class_weights = torch.tensor(
#     class_weights,
#     dtype=torch.float32
# ).to(device)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y.numpy()),
    y=y.numpy()
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(device)

criterion = FocalLoss(
    gamma=2,
    alpha=class_weights
)






# ================================================ ALL Loss functions =====================================================



# ========== LABEL SMOOTHING CE ==========
class LabelSmoothingCE(nn.Module):
    def __init__(self, num_classes=23, smoothing=0.1, alpha=None):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.alpha = alpha

    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=-1)
        with torch.no_grad():
            smooth_targets = torch.full_like(
                log_probs,
                self.smoothing / (self.num_classes - 1)
            )
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        loss = -(smooth_targets * log_probs).sum(dim=-1)
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()


# ========== FOCAL + LABEL SMOOTHING ==========
class FocalLabelSmoothingLoss(nn.Module):
    def __init__(self, num_classes=23, gamma=2, smoothing=0.1,
                 alpha=None, combine_weight=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.smoothing = smoothing
        self.alpha = alpha
        self.combine_weight = combine_weight

    def focal_loss(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()

    def label_smoothing_ce(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=-1)
        with torch.no_grad():
            smooth_targets = torch.full_like(
                log_probs,
                self.smoothing / (self.num_classes - 1)
            )
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        loss = -(smooth_targets * log_probs).sum(dim=-1)
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()

    def forward(self, inputs, targets):
        fl = self.focal_loss(inputs, targets)
        ls = self.label_smoothing_ce(inputs, targets)
        return self.combine_weight * fl + (1 - self.combine_weight) * ls


# ========== ARCFACE ==========
class ArcFaceLoss(nn.Module):
    def __init__(self, in_features, num_classes, s=30.0, m=0.50):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = torch.cos(torch.tensor(m))
        self.sin_m = torch.sin(torch.tensor(m))
        self.th    = torch.cos(torch.tensor(torch.pi - m))
        self.mm    = torch.sin(torch.tensor(torch.pi - m)) * m

    def forward(self, features, labels):
        x = F.normalize(features, dim=1)
        W = F.normalize(self.weight, dim=1)
        cosine = F.linear(x, W)
        sine   = torch.sqrt(1.0 - cosine ** 2 + 1e-7)
        phi    = cosine * self.cos_m - sine * self.sin_m
        phi    = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        output = one_hot * phi + (1.0 - one_hot) * cosine
        return F.cross_entropy(output * self.s, labels)

    def get_logits(self, features):
        x = F.normalize(features, dim=1)
        W = F.normalize(self.weight, dim=1)
        return F.linear(x, W) * self.s


# ========== COSFACE ==========
class CosFaceLoss(nn.Module):
    def __init__(self, in_features, num_classes, s=30.0, m=0.35):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, labels):
        x = F.normalize(features, dim=1)
        W = F.normalize(self.weight, dim=1)
        cosine  = F.linear(x, W)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        output = (cosine - one_hot * self.m) * self.s
        return F.cross_entropy(output, labels)

    def get_logits(self, features):
        x = F.normalize(features, dim=1)
        W = F.normalize(self.weight, dim=1)
        return F.linear(x, W) * self.s


# ========== SPHEREFACE ==========
class SphereFaceLoss(nn.Module):
    def __init__(self, in_features, num_classes, s=30.0, m=1.35):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, labels):
        x = F.normalize(features, dim=1)
        W = F.normalize(self.weight, dim=1)
        cosine  = F.linear(x, W).clamp(-1 + 1e-7, 1 - 1e-7)
        theta   = torch.acos(cosine)
        cos_m_theta = torch.cos(self.m * theta)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        output  = (one_hot * cos_m_theta + (1.0 - one_hot) * cosine) * self.s
        return F.cross_entropy(output, labels)

    def get_logits(self, features):
        x = F.normalize(features, dim=1)
        W = F.normalize(self.weight, dim=1)
        return F.linear(x, W) * self.s

# ==========================================================
# CLASSIFIER
# ==========================================================

class IntentClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(768 * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, a, v, t):

        x = torch.cat([a, v, t], dim=1)

        return self.net(x)


# Used for ArcFace / CosFace / SphereFace
# Outputs embeddings instead of logits
class IntentClassifierEmbed(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768 * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, embed_dim)
        )

    def forward(self, a, v, t):
        x = torch.cat([a, v, t], dim=1)
        return self.net(x)              # returns embedding, not logits

# ============================================================
# CHOOSE LOSS — change only this line each run
# Options: "focal" | "label_smoothing" | "focal_ls"
#          "arcface" | "cosface" | "sphereface"
# ============================================================
LOSS_NAME  = "sphereface"       # <-- change this
EMBED_DIM  = 512           # used only for margin losses

USE_MARGIN_LOSS = LOSS_NAME in ("arcface", "cosface", "sphereface")

def build_criterion():
    if LOSS_NAME == "focal":
        return FocalLoss(gamma=2, alpha=class_weights), None

    elif LOSS_NAME == "label_smoothing":
        return LabelSmoothingCE(
            num_classes=NUM_CLASSES,
            smoothing=0.1,
            alpha=class_weights
        ), None

    elif LOSS_NAME == "focal_ls":
        return FocalLabelSmoothingLoss(
            num_classes=NUM_CLASSES,
            gamma=2,
            smoothing=0.1,
            alpha=class_weights,
            combine_weight=0.5
        ), None

    elif LOSS_NAME == "arcface":
        return ArcFaceLoss(EMBED_DIM, NUM_CLASSES, s=30.0, m=0.50).to(device), "arcface"

    elif LOSS_NAME == "cosface":
        return CosFaceLoss(EMBED_DIM, NUM_CLASSES, s=30.0, m=0.35).to(device), "cosface"

    elif LOSS_NAME == "sphereface":
        return SphereFaceLoss(EMBED_DIM, NUM_CLASSES, s=30.0, m=1.35).to(device), "sphereface"





# ==========================================================
# 5-FOLD CROSS VALIDATION
# ==========================================================

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_acc       = []
fold_precision = []
fold_recall    = []
fold_f1        = []

for fold, (train_idx, val_idx) in enumerate(kf.split(A.cpu(), y.cpu())):

    print(f"\n===== Fold {fold+1} | Loss: {LOSS_NAME} =====")

    criterion, loss_type = build_criterion()

    # Pick model based on loss type
    if USE_MARGIN_LOSS:
        model = IntentClassifierEmbed(embed_dim=EMBED_DIM).to(device)
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(criterion.parameters()),
            lr=LR
        )
    else:
        model = IntentClassifier().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    train_loader = DataLoader(
        MultiModalDataset(
            A[train_idx], V[train_idx], T[train_idx], y[train_idx]
        ),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        MultiModalDataset(
            A[val_idx], V[val_idx], T[val_idx], y[val_idx]
        ),
        batch_size=BATCH_SIZE
    )

    # ── TRAIN ──
    for epoch in range(EPOCHS):
        model.train()
        for xa, xv, xt, yb in train_loader:
            xa, xv, xt, yb = (
                xa.to(device), xv.to(device),
                xt.to(device), yb.to(device)
            )
            optimizer.zero_grad()

            out = model(audio_proj(xa), video_proj(xv), text_proj(xt))
            loss = criterion(out, yb)   # works for both logits & embeddings

            loss.backward()
            optimizer.step()

    # ── VALIDATE ──
    model.eval()
    criterion.eval() if USE_MARGIN_LOSS else None

    all_preds = []
    all_true  = []

    with torch.no_grad():
        for xa, xv, xt, yb in val_loader:
            xa, xv, xt = xa.to(device), xv.to(device), xt.to(device)

            out = model(audio_proj(xa), video_proj(xv), text_proj(xt))

            # Margin losses need get_logits() for inference
            if USE_MARGIN_LOSS:
                logits = criterion.get_logits(out)
            else:
                logits = out

            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(yb.numpy())

    acc       = accuracy_score(all_true, all_preds)
    precision = precision_score(all_true, all_preds, average="macro", zero_division=0)
    recall    = recall_score(all_true, all_preds, average="macro", zero_division=0)
    f1        = f1_score(all_true, all_preds, average="macro", zero_division=0)

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    fold_acc.append(acc)
    fold_precision.append(precision)
    fold_recall.append(recall)
    fold_f1.append(f1)



# ── FINAL RESULTS ──
mean_acc  = np.mean(fold_acc)
mean_prec = np.mean(fold_precision)
mean_rec  = np.mean(fold_recall)
mean_f1   = np.mean(fold_f1)

print(f"\n===== RESULTS | Loss: {LOSS_NAME} =====")
print(f"Accuracy : {mean_acc:.4f} ± {np.std(fold_acc):.4f}")
print(f"Precision: {mean_prec:.4f} ± {np.std(fold_precision):.4f}")
print(f"Recall   : {np.mean(fold_recall):.4f} ± {np.std(fold_recall):.4f}")
print(f"F1-score : {mean_f1:.4f} ± {np.std(fold_f1):.4f}")

# ── SAVE TO JSON ──
all_results[LOSS_NAME] = {
    "accuracy"  : round(mean_acc,  4),
    "precision" : round(mean_prec, 4),
    "recall"    : round(mean_rec,  4),
    "f1"        : round(mean_f1,   4),
    "fold_acc"  : [round(x, 4) for x in fold_acc],
    "fold_f1"   : [round(x, 4) for x in fold_f1],
}

with open(RESULTS_PATH, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"\nSaved results to {RESULTS_PATH}")

# ── SAVE COMPARISON PLOT ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

metrics     = ["accuracy", "precision", "recall", "f1"]
loss_names  = list(all_results.keys())
colors      = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]

# Bar chart — all metrics per loss
x     = np.arange(len(metrics))
width = 0.8 / max(len(loss_names), 1)

for i, name in enumerate(loss_names):
    vals = [all_results[name][m] for m in metrics]
    axes[0].bar(x + i * width, vals, width, label=name, color=colors[i % len(colors)])

axes[0].set_xticks(x + width * (len(loss_names) - 1) / 2)
axes[0].set_xticklabels(metrics)
axes[0].set_ylim(0, 1)
axes[0].set_title("Metrics Comparison Across Loss Functions")
axes[0].set_ylabel("Score")
axes[0].legend()

# Line chart — fold-wise accuracy per loss
for i, name in enumerate(loss_names):
    axes[1].plot(
        range(1, 6),
        all_results[name]["fold_acc"],
        marker="o",
        label=name,
        color=colors[i % len(colors)]
    )

axes[1].set_xticks(range(1, 6))
axes[1].set_xlabel("Fold")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Per-Fold Accuracy Across Loss Functions")
axes[1].legend()

plt.tight_layout()
plt.savefig("/kaggle/working/loss_comparison.png", dpi=150)
plt.show()
print("Plot saved to /kaggle/working/loss_comparison.png")

# ── SAVE SUMMARY CSV ──
summary_rows = []
for name, res in all_results.items():
    summary_rows.append({
        "loss_function" : name,
        "accuracy"      : res["accuracy"],
        "precision"     : res["precision"],
        "recall"        : res["recall"],
        "f1"            : res["f1"],
    })

pd.DataFrame(summary_rows).to_csv(
    "/kaggle/working/summary.csv", index=False
)
print("Summary saved to /kaggle/working/summary.csv")