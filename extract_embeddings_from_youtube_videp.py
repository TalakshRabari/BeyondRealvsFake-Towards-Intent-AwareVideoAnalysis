# ==========================================================
# YOUTUBE FEATURE EXTRACTOR  (with Kaggle Dataset auto-save)
# ==========================================================

# ==========================================================
# 1. INSTALL DEPENDENCIES
# ==========================================================
import os, sys, shutil, time, random, shlex, glob, zipfile

print("Step 1: Installing dependencies...")
os.system(f"{sys.executable} -m pip install -q --upgrade yt-dlp")
os.system(f"{sys.executable} -m pip install -q openai-whisper transformers torchaudio kaggle")

import yt_dlp
import whisper
import cv2
import torch
import numpy as np
import pandas as pd
import torchaudio
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, WavLMModel

print(f"  yt-dlp: {yt_dlp.version.__version__}")
print("  All packages ready.\n")

# ==========================================================
# 2. COOKIE SETUP
# ==========================================================
LOCAL_COOKIES = "/tmp/cookies.txt"
found_cookies = False

for root, dirs, files in os.walk('/kaggle/input'):
    for file in files:
        if 'cookies.txt' in file.lower():
            shutil.copy(os.path.join(root, file), LOCAL_COOKIES)
            print(f"✓ Cookies loaded from: {os.path.join(root, file)}")
            found_cookies = True
            break
    if found_cookies:
        break

if not found_cookies:
    print("⚠ No cookies.txt found.")

# ==========================================================
# 3. CONFIGURATION
# ==========================================================
OUTPUT_FOLDER = "/kaggle/working/features"
FAILED_LOG    = "/kaggle/working/failed_ids.txt"
CSV_URL       = "https://raw.githubusercontent.com/atrey-a/intent-hq/main/dataset.csv"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs("/tmp/yt-cache", exist_ok=True)

# Restore previous checkpoint if available
RESTORE_DIR = "/kaggle/input/datasets/your-username/intent-hq-embeddings"
if RESTORE_DIR and os.path.exists(RESTORE_DIR):
    print(f"♻ Restoring checkpoint from {RESTORE_DIR} ...")
    pt_files = glob.glob(f"{RESTORE_DIR}/*.pt")
    for f in pt_files:
        dst = os.path.join(OUTPUT_FOLDER, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst)
    restored = len(glob.glob(f"{OUTPUT_FOLDER}/*.pt"))
    print(f"  ✓ Restored {restored} feature files.\n")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Device: {device}\n")

# ==========================================================
# 4. LOAD MODELS
# ==========================================================
print(f"Step 2: Loading models on {device}...")
model_whisper  = whisper.load_model("base", device=device)
clip_model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
wavlm_model    = WavLMModel.from_pretrained("microsoft/wavlm-base").to(device)
wavlm_model.eval()
clip_model.eval()
print("  All models loaded.\n")

# ==========================================================
# 5. HELPERS
# ==========================================================
def extract_frames(video_path, num_frames=8):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    indices = set(torch.linspace(0, total - 1, steps=num_frames).long().tolist())
    frames  = []
    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        if i in indices:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames if frames else None


def get_clip_embedding(frames):
    inputs = clip_processor(images=frames, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        vision_outputs = clip_model.vision_model(pixel_values=inputs["pixel_values"])
        image_features = clip_model.visual_projection(vision_outputs.pooler_output)
    return image_features.mean(dim=0).cpu()


def get_wavlm_embedding(audio_file):
    wav, sr = torchaudio.load(audio_file)
    if sr != 16000:
        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)(wav)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    wav = wav.squeeze(0).unsqueeze(0)
    wav = wav[:, :16000 * 60]
    with torch.no_grad():
        outputs = wavlm_model(wav.to(device))
        a_emb = outputs.last_hidden_state.mean(dim=1).squeeze(0).cpu()
    return a_emb


def save_checkpoint():
    """Zip all .pt files and save to /kaggle/working/features.zip"""
    zip_path = "/kaggle/working/features.zip"
    pt_files = glob.glob(f"{OUTPUT_FOLDER}/*.pt")
    if not pt_files:
        return
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in pt_files:
            z.write(f, os.path.basename(f))
    size_mb = os.path.getsize(zip_path) / 1024 / 1024
    print(f"  💾 Checkpoint saved: {zip_path} ({len(pt_files)} files, {size_mb:.1f} MB)")

# ==========================================================
# 6. DOWNLOAD
# ==========================================================
PERMANENT_ERRORS = [
    'Video unavailable', 'Private video', 'has been removed',
    'This video is not available', 'account associated with this video has been terminated',
     'Only images are available', 'Requested format is not available',
]

def is_permanent(err_str):
    return any(x.lower() in err_str.lower() for x in PERMANENT_ERRORS)

def make_opts(output_base, fmt, client, use_cookies=False):
    opts = {
        'format':         fmt,
        'outtmpl':        f'{output_base}.%(ext)s',
        'quiet':          True,
        'no_warnings':    False,
        'cachedir':       '/tmp/yt-cache',
        'socket_timeout': 30,
        'extractor_args': {'youtube': {'player_client': [client]}},
    }
    if use_cookies and found_cookies:
        opts['cookiefile'] = LOCAL_COOKIES
    return opts

def download_with_fallback(yt_id, output_base):
    url = f'https://www.youtube.com/watch?v={yt_id}'
    strategies = [
        make_opts(output_base, 'best[height<=480]/best', 'android',    use_cookies=False),
        make_opts(output_base, 'best[height<=480]/best', 'android_vr', use_cookies=False),
        make_opts(output_base, 'best[height<=480]/best', 'ios',        use_cookies=False),
        make_opts(output_base, 'bestaudio/best',          'android',   use_cookies=False),
        make_opts(output_base, 'best[height<=480]/best', 'web',        use_cookies=True),
    ]
    for idx, opts in enumerate(strategies, 1):
        client = opts['extractor_args']['youtube']['player_client'][0]
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            downloaded = [f for f in glob.glob(f"{output_base}.*")
                          if not f.endswith('.part') and not f.endswith('.ytdl')]
            if downloaded:
                return downloaded[0]
        except yt_dlp.utils.DownloadError as e:
            err = str(e)
            if is_permanent(err):
                return None
            print(f"    Strategy {idx} ({client}) failed: {err[:100]}")
        except Exception as e:
            print(f"    Strategy {idx} ({client}) error: {str(e)[:100]}")
    return None

# ==========================================================
# 7. CORE PROCESSOR
# ==========================================================
def process_video(yt_id):
    feature_file = os.path.join(OUTPUT_FOLDER, f"{yt_id}.pt")
    if os.path.exists(feature_file):
        return "ALREADY_DONE"

    base_name  = f"/tmp/temp_{yt_id}"
    audio_file = f"{base_name}.wav"

    video_path = download_with_fallback(yt_id, base_name)
    if not video_path:
        return "DOWNLOAD_FAILED"

    try:
        ret = os.system(
            f"ffmpeg -y -i {shlex.quote(video_path)} "
            f"-ar 16000 -ac 1 -hide_banner -loglevel error "
            f"{shlex.quote(audio_file)}"
        )
        if ret != 0 or not os.path.exists(audio_file):
            return "AUDIO_EXTRACT_FAILED"

        text  = model_whisper.transcribe(audio_file)['text']
        a_emb = get_wavlm_embedding(audio_file)

        v_emb  = None
        frames = extract_frames(video_path)
        if frames:
            v_emb = get_clip_embedding(frames)

        torch.save(
            {'yt_id': yt_id, 'text': text, 'audio_emb': a_emb, 'video_emb': v_emb},
            feature_file
        )
        return "SUCCESS"

    except Exception as e:
        return f"ERROR: {str(e)}"

    finally:
        for f in glob.glob(f"{base_name}*"):
            try: os.remove(f)
            except: pass

# ==========================================================
# 8. SANITY TEST
# ==========================================================
print("Step 3: Sanity test...")
_base = "/tmp/_sanity_test"
_file = download_with_fallback("jNQXAC9IVRw", _base)
if _file:
    print(f"  ✓ Download OK: {_file}")
    for f in glob.glob(f"{_base}*"):
        try: os.remove(f)
        except: pass
else:
    print("  ⚠ Sanity test failed — continuing anyway...")

# ==========================================================
# 9. MAIN LOOP
# ==========================================================
print("\nStep 4: Processing videos...")
df     = pd.read_csv(CSV_URL)
yt_col = [c for c in df.columns
          if any(x in c.lower() for x in ['id', 'link', 'hash', 'url'])][0]
total  = len(df)
print(f"  Column: '{yt_col}' | Total: {total}\n")

already_done = len(glob.glob(f"{OUTPUT_FOLDER}/*.pt"))
print(f"  Already done (from checkpoint): {already_done}\n")

success_count = fail_count = skip_count = 0

for i, yt_id in enumerate(df[yt_col]):
    yt_id  = str(yt_id).strip()
    result = process_video(yt_id)

    if result == "SUCCESS":
        success_count += 1
        print(f"[{i+1}/{total}] ✓ {yt_id}")
        time.sleep(random.uniform(2, 5))
    elif result == "ALREADY_DONE":
        skip_count += 1
    else:
        fail_count += 1
        print(f"[{i+1}/{total}] ✗ {yt_id}: {result}")
        with open(FAILED_LOG, 'a') as flog:
            flog.write(f"{yt_id}\t{result}\n")
        time.sleep(random.uniform(1, 3))

    if success_count > 0 and success_count % 50 == 0:
        pct = round((i + 1) / total * 100, 1)
        print(f"\n--- {i+1}/{total} ({pct}%) | ✓{success_count} ✗{fail_count} ↷{skip_count} ---")
        save_checkpoint()
        print("  Cooling down 45s...\n")
        time.sleep(random.uniform(40, 60))

# Final checkpoint save
save_checkpoint()

# ==========================================================
# 10. SUMMARY
# ==========================================================
print("\n" + "=" * 50)
print("DONE")
print(f"  ✓ Success : {success_count}")
print(f"  ✗ Failed  : {fail_count}")
print(f"  ↷ Skipped : {skip_count}")
print(f"  Features  : {OUTPUT_FOLDER}")
print(f"  Checkpoint: /kaggle/working/features.zip")
if fail_count > 0:
    print(f"  Fail log  : {FAILED_LOG}")
print("=" * 50)