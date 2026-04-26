"""
Fix Captions — Re-generate only null caption fields in-place
=============================================================
Reads captions/generated_captions.json, finds entries where any of
video_caption / image_caption / text_caption is null, regenerates
ONLY the null field(s), and writes back to the same file after each fix.

Usage:
    python src/fix_captions.py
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
CAPTIONS_PATH   = 'captions/generated_captions.json'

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

# ─── Helpers ──────────────────────────────────────────────────────────────────

def img_to_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def frames_to_b64(video_path, n=5):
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

# ─── Ollama caller ────────────────────────────────────────────────────────────

MAX_RETRIES  = 5
BASE_BACKOFF = 30

def ollama(model, text, images_b64=None, timeout=120):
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

            if r.status_code == 429:
                wait = BASE_BACKOFF * (2 ** (attempt - 1))
                print(f"  ⏳ 429 rate-limited ({model}). Waiting {wait}s ... (attempt {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
                continue

            r.raise_for_status()
            data = r.json()
            content = data.get("message", {}).get("content", "").strip()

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

# ─── Caption generators ──────────────────────────────────────────────────────

def gen_video_caption(video_id):
    vpath = os.path.join(VIDEO_DIR, f"{video_id}.mp4")
    if not os.path.exists(vpath):
        return None
    frames = frames_to_b64(vpath, n=12)
    if len(frames) < 2:
        return None
    prompt = "12 frames in order from a video. Describe only the motion and actions. 3-4 sentences."
    return ollama(MODEL_VLM, prompt, images_b64=frames)

def gen_image_caption(video_id):
    kpath = os.path.join(KEYFRAME_DIR, f"{video_id}_frame.jpg")
    if not os.path.exists(kpath):
        return None
    prompt = (
        "Describe the static objects, colors, and scene layout in this image. "
        "No actions or movement. 3-4 sentences."
    )
    return ollama(MODEL_VLM, prompt, images_b64=[img_to_b64(kpath)])

def gen_text_caption(video_id):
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

GENERATORS = {
    'video_caption': gen_video_caption,
    'image_caption': gen_image_caption,
    'text_caption':  gen_text_caption,
}

# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    with open(CAPTIONS_PATH, 'r') as f:
        captions = json.load(f)

    # Find all videos with at least one null caption
    caption_keys = ['video_caption', 'image_caption', 'text_caption']
    to_fix = []
    for vid, entry in captions.items():
        nulls = [k for k in caption_keys if entry.get(k) is None]
        if nulls:
            to_fix.append((vid, nulls))

    print(f"Total videos: {len(captions)}")
    print(f"Videos needing fixes: {len(to_fix)}")
    null_counts = {k: sum(1 for _, nulls in to_fix if k in nulls) for k in caption_keys}
    for k, n in null_counts.items():
        print(f"  {k}: {n} null")
    print()

    if not to_fix:
        print("Nothing to fix!")
        exit(0)

    fixed = 0
    still_null = 0

    for vid, null_keys in tqdm(to_fix, desc="Fixing captions"):
        for key in null_keys:
            result = GENERATORS[key](vid)
            if result is not None:
                captions[vid][key] = result
                fixed += 1
                tqdm.write(f"  ✓ {vid}.{key} fixed")
            else:
                still_null += 1
                tqdm.write(f"  ✗ {vid}.{key} still null")

        # Save after each video so progress isn't lost
        with open(CAPTIONS_PATH, 'w') as f:
            json.dump(captions, f, indent=2)

    print(f"\n{'='*50}")
    print(f"DONE")
    print(f"  Fixed:      {fixed}")
    print(f"  Still null: {still_null}")

    remaining = sum(1 for v in captions.values()
                    if any(v.get(k) is None for k in caption_keys))
    print(f"  Videos still incomplete: {remaining}")
