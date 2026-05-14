"""
================================================================================
  IntentHQ — CLIP ViT-L/14 Embedding Extraction (Checkpoint-Resume)
  For Kaggle T4 GPU | No video download needed
================================================================================

WHAT THIS DOES:
  - Fetches YouTube thumbnails (4 per video) as video frames
  - Extracts transcripts via youtube-transcript-api
  - Encodes both with CLIP ViT-L/14 → 768-dim embeddings
  - Saves checkpoint every SAVE_EVERY videos → safe to resume across sessions

SETUP (run once in a Kaggle cell before this script):
  !pip install git+https://github.com/openai/CLIP.git -q
  !pip install youtube-transcript-api -q

KAGGLE SETTINGS:
  - Internet: ON  (Settings → Internet → On)
  - GPU: T4

OUTPUT FILES (saved to OUTPUT_DIR):
  - video_embs_vitl14.pt     → dict {video_id: tensor(768)}
  - text_embs_vitl14.pt      → dict {video_id: tensor(768)}
  - failed_ids.txt           → list of video_ids that failed
  - checkpoint.json          → progress tracker for resume

USAGE:
  # First run:
  python extract_embeddings_vitl14.py

  # Resume after session timeout (just re-run, it auto-detects checkpoint):
  python extract_embeddings_vitl14.py
================================================================================
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import os
import json
import time
import requests
import torch
import clip
import pandas as pd
from PIL import Image
from io import BytesIO
from tqdm import tqdm
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG — edit these paths to match your Kaggle setup
# ══════════════════════════════════════════════════════════════════════════════

CSV_PATH   = "https://raw.githubusercontent.com/atrey-a/intent-hq/main/dataset.csv"   # your CSV with video_ids
VIDEO_ID_COL  = "link_hash"                            # column name for video ID
TRANSCRIPT_COL = None                        # column name for transcript fallback (or None)

OUTPUT_DIR = "/kaggle/working/embeddings_vitl14"      # where to save outputs
SAVE_EVERY = 100                                      # checkpoint every N videos
BATCH_SIZE = 8                                        # images per CLIP forward pass
REQUEST_TIMEOUT = 6                                   # seconds per thumbnail request
SLEEP_BETWEEN = 0.1                                   # seconds between videos (be polite)

# ══════════════════════════════════════════════════════════════════════════════

os.makedirs(OUTPUT_DIR, exist_ok=True)

CKPT_PATH       = os.path.join(OUTPUT_DIR, "checkpoint.json")
VIDEO_EMBS_PATH = os.path.join(OUTPUT_DIR, "video_embs_vitl14.pt")
TEXT_EMBS_PATH  = os.path.join(OUTPUT_DIR, "text_embs_vitl14.pt")
FAILED_PATH     = os.path.join(OUTPUT_DIR, "failed_ids.txt")

# ── Thumbnail URL templates ───────────────────────────────────────────────────
# YouTube exposes these for every public video — no API key needed
THUMBNAIL_TEMPLATES = [
    "https://img.youtube.com/vi/{id}/maxresdefault.jpg",  # 1280×720 if available
    "https://img.youtube.com/vi/{id}/hqdefault.jpg",      # 480×360 always exists
    "https://img.youtube.com/vi/{id}/0.jpg",              # frame ~25%
    "https://img.youtube.com/vi/{id}/1.jpg",              # frame ~50%
    "https://img.youtube.com/vi/{id}/2.jpg",              # frame ~75%
    "https://img.youtube.com/vi/{id}/3.jpg",              # frame ~90%
]


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD MODEL
# ══════════════════════════════════════════════════════════════════════════════

print("Loading CLIP ViT-L/14 ...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Device: {device}")

model, preprocess = clip.load("ViT-L/14", device=device)
model.eval()
print("  Model loaded. Embedding dim: 768\n")


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def fetch_thumbnail(url: str) -> Image.Image | None:
    """Download a thumbnail image. Returns None on any failure."""
    try:
        r = requests.get(url, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200 and len(r.content) > 2000:  # skip tiny error images
            img = Image.open(BytesIO(r.content)).convert("RGB")
            # YouTube returns a grey 120×90 placeholder for missing thumbnails
            if img.size != (120, 90):
                return img
    except Exception:
        pass
    return None


def get_video_embedding(video_id: str) -> torch.Tensor | None:
    """
    Fetch thumbnails → preprocess → CLIP ViT-L/14 encode → mean pool.
    Returns tensor(768,) or None if no thumbnails available.
    """
    frames = []
    for tmpl in THUMBNAIL_TEMPLATES:
        url = tmpl.format(id=video_id)
        img = fetch_thumbnail(url)
        if img is not None:
            frames.append(preprocess(img))

    if not frames:
        return None

    # Batch encode
    batch = torch.stack(frames).to(device)            # (N, 3, 224, 224)
    with torch.no_grad():
        embs = model.encode_image(batch)               # (N, 768)
        embs = embs / embs.norm(dim=-1, keepdim=True)  # L2 norm each frame
        mean_emb = embs.mean(dim=0)                    # (768,)  mean pool
        mean_emb = mean_emb / mean_emb.norm()          # re-normalize
    return mean_emb.cpu()


def get_text_embedding(video_id: str, fallback: str = "") -> torch.Tensor:
    """
    Fetch transcript via youtube-transcript-api → CLIP text encode.
    Falls back to CSV transcript column or empty string.
    Returns tensor(768,).
    """
    text = fallback  # start with fallback

    # Try to get fresh transcript
    try:
        entries = YouTubeTranscriptApi.get_transcript(video_id)
        fetched = " ".join(e["text"] for e in entries)
        if fetched.strip():
            text = fetched
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable):
        pass  # use fallback
    except Exception:
        pass  # network error — use fallback

    # CLIP token limit is 77; truncate text to avoid silent truncation issues
    # clip.tokenize handles it with truncate=True but we also limit chars
    text = text[:1000] if text else "video"

    with torch.no_grad():
        tokens = clip.tokenize([text], truncate=True).to(device)
        emb = model.encode_text(tokens)                # (1, 768)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze(0).cpu()                        # (768,)


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD CSV
# ══════════════════════════════════════════════════════════════════════════════

print(f"Loading CSV: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"  Total videos: {len(df)}")

# Validate columns
assert VIDEO_ID_COL in df.columns, \
    f"Column '{VIDEO_ID_COL}' not found. Available: {list(df.columns)}"

all_video_ids = df[VIDEO_ID_COL].astype(str).tolist()

# Build fallback transcript map
fallback_map = {}
if TRANSCRIPT_COL and TRANSCRIPT_COL in df.columns:
    for _, row in df.iterrows():
        fallback_map[str(row[VIDEO_ID_COL])] = str(row[TRANSCRIPT_COL]) \
            if pd.notna(row[TRANSCRIPT_COL]) else ""
    print(f"  Fallback transcripts loaded from column '{TRANSCRIPT_COL}'")
else:
    print("  No fallback transcript column found — will use empty string on failure")


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD CHECKPOINT (resume support)
# ══════════════════════════════════════════════════════════════════════════════

if os.path.exists(CKPT_PATH):
    with open(CKPT_PATH) as f:
        ckpt = json.load(f)
    processed_ids = set(ckpt["processed"])
    print(f"\nResuming from checkpoint: {len(processed_ids)}/{len(all_video_ids)} already done")
else:
    processed_ids = set()
    print("\nNo checkpoint found — starting fresh")

# Load existing embeddings if present
if os.path.exists(VIDEO_EMBS_PATH):
    video_embs = torch.load(VIDEO_EMBS_PATH)
    print(f"  Loaded {len(video_embs)} existing video embeddings")
else:
    video_embs = {}

if os.path.exists(TEXT_EMBS_PATH):
    text_embs = torch.load(TEXT_EMBS_PATH)
    print(f"  Loaded {len(text_embs)} existing text embeddings")
else:
    text_embs = {}

# Load existing failed list
failed_ids = []
if os.path.exists(FAILED_PATH):
    with open(FAILED_PATH) as f:
        failed_ids = [l.strip() for l in f if l.strip()]
    print(f"  Loaded {len(failed_ids)} previously failed IDs")

# Filter to remaining
remaining = [vid for vid in all_video_ids if vid not in processed_ids]
print(f"\nRemaining to process: {len(remaining)}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN EXTRACTION LOOP
# ══════════════════════════════════════════════════════════════════════════════

def save_checkpoint():
    """Save embeddings + progress to disk."""
    torch.save(video_embs, VIDEO_EMBS_PATH)
    torch.save(text_embs,  TEXT_EMBS_PATH)

    with open(FAILED_PATH, "w") as f:
        f.write("\n".join(failed_ids))

    with open(CKPT_PATH, "w") as f:
        json.dump({"processed": list(processed_ids)}, f)

    print(f"\n  ✓ Checkpoint saved | done={len(processed_ids)} | "
          f"ok={len(video_embs)} | failed={len(failed_ids)}")


pbar = tqdm(remaining, desc="Extracting", unit="video")

for i, video_id in enumerate(pbar):
    pbar.set_postfix({
        "ok": len(video_embs),
        "fail": len(failed_ids),
        "vid": video_id[:11]
    })

    # ── Video embedding ───────────────────────────────────────────────────────
    v_emb = get_video_embedding(video_id)

    if v_emb is None:
        # No thumbnails available — video is private/deleted
        failed_ids.append(video_id)
        processed_ids.add(video_id)
        time.sleep(SLEEP_BETWEEN)
        continue

    # ── Text embedding ────────────────────────────────────────────────────────
    fallback = fallback_map.get(video_id, "")
    t_emb = get_text_embedding(video_id, fallback=fallback)

    # ── Store ─────────────────────────────────────────────────────────────────
    video_embs[video_id] = v_emb
    text_embs[video_id]  = t_emb
    processed_ids.add(video_id)

    time.sleep(SLEEP_BETWEEN)

    # ── Checkpoint ────────────────────────────────────────────────────────────
    if (i + 1) % SAVE_EVERY == 0:
        save_checkpoint()

# Final save
save_checkpoint()


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("EXTRACTION COMPLETE")
print("="*60)
print(f"  Total videos     : {len(all_video_ids)}")
print(f"  Successful       : {len(video_embs)}")
print(f"  Failed           : {len(failed_ids)}")
print(f"  Success rate     : {100*len(video_embs)/len(all_video_ids):.1f}%")
print()
print(f"  Video embs shape : {next(iter(video_embs.values())).shape}")
print(f"  Text embs shape  : {next(iter(text_embs.values())).shape}")
print()
print("Output files:")
print(f"  {VIDEO_EMBS_PATH}")
print(f"  {TEXT_EMBS_PATH}")
print(f"  {FAILED_PATH}")
print("="*60)

# Sanity check — verify a random embedding
sample_id = list(video_embs.keys())[0]
v = video_embs[sample_id]
t = text_embs[sample_id]
print(f"\nSanity check (video_id={sample_id}):")
print(f"  video emb: shape={v.shape}, norm={v.norm():.4f}")
print(f"  text  emb: shape={t.shape}, norm={t.norm():.4f}")
print(f"  video-text cosine sim: {torch.dot(v, t):.4f}")