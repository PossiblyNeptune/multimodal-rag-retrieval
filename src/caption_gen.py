"""
Modality-Specific Caption Generation 
======================================================
Models:
  qwen3-vl:235b-cloud      → video (multi-frame), image (keyframe), audio spectrogram
  deepseek-v3.1:671b-cloud → text (caption synthesis), audio merge

Layout:
  videos/all/              → video0.mp4 ...
  extracted/keyframes/     → video0_frame.jpg ...
  extracted/audio/         → video0.wav ...        (check actual names below)
  annotation/MSR_VTT.json
"""

import os, json, base64, time
import numpy as np
import cv2
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import requests
import whisper
from tqdm import tqdm

# ─── Paths ────────────────────────────────────────────────────────────────────
VIDEO_DIR       = 'videos/all'
KEYFRAME_DIR    = 'extracted/keyframes'
AUDIO_DIR       = 'extracted/audio'
ANNOTATION_PATH = 'annotation/MSR_VTT.json'
OUT_DIR         = 'captions'
os.makedirs(OUT_DIR, exist_ok=True)

# ─── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_URL  = 'http://localhost:11434/api/chat'
MODEL_VLM   = 'qwen3-vl:235b-cloud'
MODEL_TEXT  = 'deepseek-v3.1:671b-cloud'

# ─── Whisper ──────────────────────────────────────────────────────────────────
print("Loading Whisper...")
WHISPER_MODEL = whisper.load_model("base")   # "medium" or "large" for better quality
print("Whisper ready.")

# ─── MSR-VTT captions ─────────────────────────────────────────────────────────
def load_msr_captions():
    with open(ANNOTATION_PATH, 'r') as f:
        data = json.load(f)
    m = {}
    for a in data['annotations']:
        m.setdefault(a['image_id'], []).append(a['caption'])
    return m

MSR_CAPTIONS = load_msr_captions()

# ─── Discover actual file naming conventions ─────────────────────────────────
# Keyframes are named "video0_frame.jpg" based on the test.
# Audio files — let's detect the pattern automatically.
def detect_audio_pattern():
    """Check first few files in audio dir to figure out naming."""
    if not os.path.exists(AUDIO_DIR):
        return None, None
    files = sorted(os.listdir(AUDIO_DIR))[:5]
    if not files:
        return None, None
    print(f"  Audio dir sample: {files}")
    # Return suffix pattern (e.g. ".wav") and whether it has "_audio" or not
    return files[0], files  # just return raw so we can inspect

_audio_sample, _audio_samples = detect_audio_pattern()
print(f"  Audio naming example: {_audio_sample}")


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

def spectrogram_to_b64(wav_path):
    """Mel-spectrogram image → base64 PNG."""
    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    if len(y) < 512:
        return None
    S    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512)
    S_dB = librosa.power_to_db(S, ref=np.max)

    fig, ax = plt.subplots(figsize=(6, 3), dpi=80)
    librosa.display.specshow(S_dB, sr=sr, hop_length=512, ax=ax, x_axis='time', y_axis='mel')
    ax.set_title('Mel Spectrogram')
    fig.tight_layout()
    fig.canvas.draw()

    img  = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    ok, buf = cv2.imencode('.png', img_bgr)
    return base64.b64encode(buf.tobytes()).decode('utf-8') if ok else None


# ──────────────────────────────────────────────────────────────────────────────
# OLLAMA CALLER
# ──────────────────────────────────────────────────────────────────────────────

def ollama(model, text, images_b64=None, timeout=120):
    """
    Call Ollama /api/chat.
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
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        content = data.get("message", {}).get("content", "").strip()

        # Fallback: if content is empty but thinking exists, something went wrong
        if not content:
            thinking = data.get("message", {}).get("thinking", "")
            if thinking:
                print(f"  ⚠ Empty content but thinking present ({len(thinking)} chars). Retrying...")
                # Retry once with higher num_predict
                payload["options"]["num_predict"] = 1000
                r2 = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
                r2.raise_for_status()
                content = r2.json().get("message", {}).get("content", "").strip()

        return content if content else None
    except Exception as e:
        print(f"  ✗ Ollama ({model}): {e}")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# PATH RESOLVERS  (handle naming conventions)
# ──────────────────────────────────────────────────────────────────────────────

def keyframe_path(video_id):
    """video0 → extracted/keyframes/video0_frame.jpg"""
    return os.path.join(KEYFRAME_DIR, f"{video_id}_frame.jpg")

def audio_path(video_id):
    """
    Try common naming patterns for audio files.
    Returns first match or None.
    """
    candidates = [
        os.path.join(AUDIO_DIR, f"{video_id}.wav"),
        os.path.join(AUDIO_DIR, f"{video_id}_audio.wav"),
        os.path.join(AUDIO_DIR, f"{video_id}.mp3"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

def video_path(video_id):
    return os.path.join(VIDEO_DIR, f"{video_id}.mp4")


# ──────────────────────────────────────────────────────────────────────────────
# 4 CAPTION GENERATORS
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


def gen_audio_caption(video_id):
    """
    Two-pass:
      1. Whisper → speech transcription
      2. Spectrogram image → qwen3-vl → non-speech sound description
    If both exist, deepseek merges them.
    """
    apath = audio_path(video_id)
    if apath is None:
        return None

    # ── Pass 1: Whisper ─────────────────────────────────────────────────────
    transcript = ""
    try:
        result = WHISPER_MODEL.transcribe(apath, language="en")
        transcript = result.get("text", "").strip()
    except Exception as e:
        print(f"  Whisper err on {video_id}: {e}")

    # ── Pass 2: Spectrogram → VLM ───────────────────────────────────────────
    sound_desc = None
    try:
        spec_b64 = spectrogram_to_b64(apath)
        if spec_b64:
            prompt = (
                "Describe the non-speech sounds: "
                "music, noise, impacts, tones, silence. 1 sentence."
            )
            sound_desc = ollama(MODEL_VLM, prompt, images_b64=[spec_b64])
    except Exception as e:
        print(f"  Spectrogram err on {video_id}: {e}")

    # ── Merge ───────────────────────────────────────────────────────────────
    if transcript and not sound_desc:
        return f"The audio contains speech: \"{transcript}\""
    if sound_desc and not transcript:
        return sound_desc
    if not transcript and not sound_desc:
        return None

    # Both exist → deepseek merges
    merge_prompt = (
        f"Combine these two audio observations into one coherent 3-4 sentence description:\n\n"
        f"Speech transcription: \"{transcript}\"\n"
        f"Background sounds: \"{sound_desc}\"\n\n"
        "Write a single unified description that can slightly emphasise words being said (if available) of the audio content. You can include what kind of voice it is, like man/woman or deep or high pitched if applicable "
        "Don't include phrases like the spectogram shows or the audio shows, only describe the audio in a human like way and in simple language."
    )
    merged = ollama(MODEL_TEXT, merge_prompt)
    return merged if merged else f"{sound_desc}. Speech: \"{transcript}\""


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
    Quick test on n videos. Picks videos that HAVE audio
    so we can validate the full pipeline end to end.
    """
    ids = get_video_ids()
    audio_set = set(f.replace('.wav','') for f in os.listdir(AUDIO_DIR))

    # Pick n videos that have audio files
    with_audio    = [v for v in ids if v in audio_set][:n]
    without_audio = [v for v in ids if v not in audio_set][:1]  # 1 without, to confirm None is clean
    test_ids = with_audio + without_audio

    for vid in test_ids:
        has_audio = vid in audio_set
        print(f"\n{'='*50}\n  {vid}  (audio: {'yes' if has_audio else 'no'})\n{'='*50}")
        print(f"  VIDEO : {gen_video_caption(vid)}")
        print(f"  IMAGE : {gen_image_caption(vid)}")
        print(f"  TEXT  : {gen_text_caption(vid)}")
        print(f"  AUDIO : {gen_audio_caption(vid)}")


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

    stats = {"full": 0, "partial": 0, "failed": 0, "no_audio": 0}

    for vid in tqdm(batch, desc="Captions"):
        entry = {"video_id": vid}
        try:
            entry["video_caption"] = gen_video_caption(vid)
            entry["image_caption"] = gen_image_caption(vid)
            entry["text_caption"]  = gen_text_caption(vid)
            entry["audio_caption"] = gen_audio_caption(vid)
        except Exception as e:
            print(f"\n  ✗ {vid}: {e}")

        keys   = ["video_caption","image_caption","text_caption","audio_caption"]
        filled = sum(1 for k in keys if entry.get(k))

        if   filled == 4: stats["full"]    += 1
        elif filled > 0:  stats["partial"] += 1
        else:             stats["failed"]  += 1
        if not entry.get("audio_caption"):
            stats["no_audio"] += 1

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
LIMIT = 500
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "all":
        run_all(limit=LIMIT)
    else:
        run_test(n=3)