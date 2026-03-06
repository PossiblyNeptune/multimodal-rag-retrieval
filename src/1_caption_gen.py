"""
Modality-Specific Caption Generation 
======================================================
Models:
  qwen3-vl:235b-cloud      → video (multi-frame), image (keyframe)
  deepseek-v3.1:671b-cloud → text (caption synthesis)

Layout:
  videos/all/              → video0.mp4 ...
  extracted/keyframes/     → video0_frame.jpg ...
  annotation/MSR_VTT.json

3 modalities: video_caption, image_caption, text_caption
(audio dropped from pipeline)
"""

import os, json, base64, time
import numpy as np
import cv2
import requests
from tqdm import tqdm

# ─── Paths ────────────────────────────────────────────────────────────────────
VIDEO_DIR       = 'videos/all'
KEYFRAME_DIR    = 'extracted/keyframes'
ANNOTATION_PATH = 'annotation/MSR_VTT.json'
OUT_DIR         = 'captions'
os.makedirs(OUT_DIR, exist_ok=True)

# ─── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_URL  = 'http://localhost:11434/api/chat'
MODEL_VLM   = 'qwen3-vl:235b-cloud'
MODEL_TEXT  = 'deepseek-v3.1:671b-cloud'

# ─── MSR-VTT captions ─────────────────────────────────────────────────────────
def load_msr_captions():
    with open(ANNOTATION_PATH, 'r') as f:
        data = json.load(f)
    m = {}
    for a in data['annotations']:
        m.setdefault(a['image_id'], []).append(a['caption'])
    return m

MSR_CAPTIONS = load_msr_captions()

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def img_to_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def frames_to_b64(video_path, n=5):
    """Extract n evenly-spaced frames from video → list of base64 strings."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, n, dtype=int)
    out = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            ok, buf = cv2.imencode('.png', frame)
            if ok:
                out.append(base64.b64encode(buf.tobytes()).decode('utf-8'))
    cap.release()
    return out

# ──────────────────────────────────────────────────────────────────────────────
# OLLAMA CALLER
# ──────────────────────────────────────────────────────────────────────────────

MAX_RETRIES   = 5
BASE_BACKOFF  = 30          # seconds — doubles each retry

def ollama(model, text, images_b64=None, timeout=120):
    """
    Call Ollama /api/chat with automatic retry + exponential backoff
    for 429 (rate-limit) and connection errors.

    images_b64: list of base64 strings — goes into message["images"].

    num_predict set to 600 because qwen3-vl uses hidden 'thinking' tokens
    that eat into the budget before visible content is generated.
    """
    msg = {"role": "user", "content": text}
    if images_b64:
        msg["images"] = images_b64

    payload = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 600}
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)

            # ── Rate-limited → wait & retry ──────────────────────────
            if r.status_code == 429:
                wait = BASE_BACKOFF * (2 ** (attempt - 1))
                print(f"  ⏳ 429 rate-limited ({model}). Waiting {wait}s ... (attempt {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
                continue

            r.raise_for_status()
            data = r.json()
            content = data.get("message", {}).get("content", "").strip()

            # Fallback: if content is empty but thinking exists, something went wrong
            if not content:
                thinking = data.get("message", {}).get("thinking", "")
                if thinking:
                    print(f"  ⚠ Empty content but thinking present ({len(thinking)} chars). Retrying...")
                    payload["options"]["num_predict"] = 1000
                    r2 = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
                    r2.raise_for_status()
                    content = r2.json().get("message", {}).get("content", "").strip()

            return content if content else None

        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            wait = BASE_BACKOFF * (2 ** (attempt - 1))
            print(f"  ⏳ Connection error ({model}): {e}")
            print(f"     Waiting {wait}s before retry ... (attempt {attempt}/{MAX_RETRIES})")
            time.sleep(wait)
            continue

        except Exception as e:
            print(f"  ✗ Ollama ({model}): {e}")
            return None

    print(f"  ✗ Ollama ({model}): All {MAX_RETRIES} retries exhausted.")
    return None


# ──────────────────────────────────────────────────────────────────────────────
# PATH RESOLVERS  (handle naming conventions)
# ──────────────────────────────────────────────────────────────────────────────

def keyframe_path(video_id):
    """video0 → extracted/keyframes/video0_frame.jpg"""
    return os.path.join(KEYFRAME_DIR, f"{video_id}_frame.jpg")

def video_path(video_id):
    return os.path.join(VIDEO_DIR, f"{video_id}.mp4")


# ──────────────────────────────────────────────────────────────────────────────
# 3 CAPTION GENERATORS
# ──────────────────────────────────────────────────────────────────────────────

def gen_video_caption(video_id):
    """5 sequential frames → qwen3-vl. Motion/actions only."""
    vpath = video_path(video_id)
    if not os.path.exists(vpath):
        return None

    frames = frames_to_b64(vpath, n=12)
    if len(frames) < 2:
        return None

    prompt = (
        "12 frames in order from a video. Describe only the motion and actions. 3-4 sentences."
    )
    return ollama(MODEL_VLM, prompt, images_b64=frames)


def gen_image_caption(video_id):
    """Single keyframe → qwen3-vl. Static visual content only."""
    kpath = keyframe_path(video_id)
    if not os.path.exists(kpath):
        return None

    prompt = (
        "Describe the static objects, colors, and scene layout in this image. "
        "No actions or movement. 3-4 sentences."
    )
    return ollama(MODEL_VLM, prompt, images_b64=[img_to_b64(kpath)])


def gen_text_caption(video_id):
    """Synthesise 20 MSR-VTT captions → deepseek (text only, no images)."""
    captions = MSR_CAPTIONS.get(video_id, [])
    if not captions:
        return None

    numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(captions))
    prompt = (
        f"The following are {len(captions)} human-written captions for the same short video:\n\n"
        f"{numbered}\n\n"
        "Synthesise these into ONE concise caption that captures the shared meaning "
        "and key details. Do not add anything not in the captions above. "
        "Write exactly 3-4 sentences."
    )
    return ollama(MODEL_TEXT, prompt)


# ──────────────────────────────────────────────────────────────────────────────
# PROGRESS + MAIN LOOP
# ──────────────────────────────────────────────────────────────────────────────

PROGRESS_FILE = os.path.join(OUT_DIR, 'generated_captions.json')

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_entry(progress, video_id, entry):
    """Append a single entry and write to disk immediately."""
    progress[video_id] = entry
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)

def get_video_ids():
    """Get valid video IDs, skip macOS junk files like ._video3.mp4"""
    return sorted(
        f.replace('.mp4','') for f in os.listdir(VIDEO_DIR)
        if f.endswith('.mp4') and not f.startswith('._')
    )


def run_test(n=3):
    """
    Quick test on n videos.
    """
    ids = get_video_ids()
    test_ids = ids[:n]

    for vid in test_ids:
        print(f"\n{'='*50}\n  {vid}\n{'='*50}")
        print(f"  VIDEO : {gen_video_caption(vid)}")
        print(f"  IMAGE : {gen_image_caption(vid)}")
        print(f"  TEXT  : {gen_text_caption(vid)}")


def run_all(limit=500):
    """
    Generate captions for `limit` videos.
    Resumes from where it left off last time automatically.

    Change LIMIT below to control how many you want per run.
    Each run picks up exactly where the previous one stopped.
    """
    ids       = get_video_ids()
    done      = load_progress()
    remaining = [v for v in ids if v not in done]

    print(f"Total videos:      {len(ids)}")
    print(f"Already done:      {len(done)}")
    print(f"Remaining:         {len(remaining)}")
    print(f"Running this batch: {min(limit, len(remaining))}")
    print()

    # Slice to limit
    batch = remaining[:limit]

    stats = {"full": 0, "partial": 0, "failed": 0}

    for vid in tqdm(batch, desc="Captions"):
        entry = {"video_id": vid}
        try:
            entry["video_caption"] = gen_video_caption(vid)
        except Exception as e:
            print(f"\n  ✗ {vid} video_caption: {e}")
        try:
            entry["image_caption"] = gen_image_caption(vid)
        except Exception as e:
            print(f"\n  ✗ {vid} image_caption: {e}")
        try:
            entry["text_caption"]  = gen_text_caption(vid)
        except Exception as e:
            print(f"\n  ✗ {vid} text_caption: {e}")

        keys   = ["video_caption","image_caption","text_caption"]
        filled = sum(1 for k in keys if entry.get(k))

        if   filled == 3: stats["full"]    += 1
        elif filled > 0:  stats["partial"] += 1
        else:             stats["failed"]  += 1

        # Save immediately after each video
        save_entry(done, vid, entry)

    print("\n" + "=" * 50)
    print(f"BATCH DONE  ({len(done)}/{len(ids)} total complete)")
    print("=" * 50)
    for k, v in stats.items():
        print(f"  {k:>12}: {v}")
    if len(done) < len(ids):
        print(f"\n  Run again to continue from video #{len(done)+1}")


# ──────────────────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────────────
# ← CHANGE THIS to control how many videos per run
LIMIT = 1000
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "all":
        run_all(limit=LIMIT)
    else:
        run_test(n=3)