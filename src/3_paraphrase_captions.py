"""
Paraphrase Query Captions Using Ollama

Creates one paraphrase per caption using a local Ollama model.
Paraphrases keep the same meaning but use different wording/phrasing.
Used to make retrieval task harder (less exact matching).

Paraphrases ONLY test videos (from 2_train.py output).
Run this AFTER training so the test split is defined.
Skips audio captions (not used in pipeline).

Requires: Ollama running locally with a model
          queries/training_results.json (from 2_train.py)
Usage:    python src/3_paraphrase_captions.py
"""

import json
import os
import requests
import sys
from tqdm import tqdm
import time

# ==================== CONFIGURATION ====================

OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gpt-oss:20b-cloud"  # Available local model

# Only paraphrase these 3 modalities (audio dropped)
MODALITIES = ['video_caption', 'image_caption', 'text_caption']

# Prompt to paraphrase captions - keep meaning, change wording
PARAPHRASE_PROMPT = """Rephrase the following caption with different wording and phrasing, but keep the exact same meaning and length. 
Do not add new information or lose any details. Just use different words and sentence structure.
Return ONLY the rephrased caption, with no explanation or quotes. Keep the final returned caption strictly 2 or 3 sentences and 50 to 70 words long.

Caption: {caption}

Rephrased:"""

# Paths
CAPTIONS_PATH = 'captions/generated_captions.json'
OUTPUT_PATH = 'captions/paraphrased_captions.json'
TRAINING_RESULTS_PATH = 'queries/training_results.json'


def save_paraphrases(data, output_path):
    """Write JSON atomically so progress is always persisted on disk."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    temp_path = output_path + '.tmp'
    with open(temp_path, 'w') as f:
        json.dump(data, f, indent=2)
    os.replace(temp_path, output_path)

# ==================== HELPER FUNCTIONS ====================

def paraphrase_with_ollama(caption, max_retries=3):
    """
    Send caption to Ollama and get paraphrase back.
    Returns the paraphrased caption.
    """
    retries = 0
    while retries < max_retries:
        try:
            response = requests.post(
                OLLAMA_API_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": PARAPHRASE_PROMPT.format(caption=caption),
                    "stream": False,
                    "temperature": 0.3  # Lower = more deterministic/consistent
                },
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json()
                paraphrase = result.get("response", "").strip()
                return paraphrase
            else:
                print(f"  API error: {response.status_code}")
                retries += 1
                time.sleep(1)
        except requests.exceptions.ConnectionError:
            print(f"  Connection error. Is Ollama running? (ollama serve)")
            retries += 1
            time.sleep(2)
        except Exception as e:
            print(f"  Error: {e}")
            retries += 1
            time.sleep(1)
    
    return None  # Failed to paraphrase

# ==================== MAIN PIPELINE ====================

print("="*70)
print("PARAPHRASING TEST VIDEO CAPTIONS WITH OLLAMA")
print("="*70)
print(f"Working directory: {os.getcwd()}")
print(f"Output file: {os.path.abspath(OUTPUT_PATH)}")

# Load training results to get test video list
print("\nLoading test video list from training results...")
if not os.path.exists(TRAINING_RESULTS_PATH):
    print(f"✗ Training results not found: {TRAINING_RESULTS_PATH}")
    print(f"  Run training first: python src/2_train.py")
    sys.exit(1)

with open(TRAINING_RESULTS_PATH, 'r') as f:
    training_results = json.load(f)

test_video_ids = training_results.get('test_videos', [])
if not test_video_ids:
    print("✗ No test_videos found in training results. Re-run training.")
    sys.exit(1)
print(f"✓ Test set: {len(test_video_ids)} videos")

# Check if Ollama is available
print(f"\nChecking Ollama connection ({OLLAMA_MODEL})...")
try:
    test_response = requests.post(
        OLLAMA_API_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": "test",
            "stream": False
        },
        timeout=5
    )
    print(f"✓ Ollama is running with model: {OLLAMA_MODEL}")
except:
    print(f"✗ Cannot connect to Ollama at {OLLAMA_API_URL}")
    print(f"  Start Ollama with: ollama run {OLLAMA_MODEL}")
    sys.exit(1)

# Load original captions
print("\nLoading original captions...")
with open(CAPTIONS_PATH, 'r') as f:
    captions_data = json.load(f)

# Filter to test videos that have all 3 modality captions
test_videos = sorted([
    vid for vid in test_video_ids
    if vid in captions_data and all(captions_data[vid].get(m) for m in MODALITIES)
])
missing = len(test_video_ids) - len(test_videos)
if missing > 0:
    print(f"  ⚠ {missing} test videos missing captions (will be skipped)")
print(f"✓ Test videos with all 3 captions: {len(test_videos)}")

# Load existing paraphrases (resume support)
existing_paraphrases = {}
if os.path.exists(OUTPUT_PATH):
    with open(OUTPUT_PATH, 'r') as f:
        existing_paraphrases = json.load(f)
    print(f"✓ Loaded {len(existing_paraphrases)} existing paraphrased videos")

# Determine which test videos still need paraphrasing
def needs_paraphrase(vid):
    if vid not in existing_paraphrases:
        return True
    existing = existing_paraphrases[vid]
    for m in MODALITIES:
        if not existing.get(m, ''):
            return True
    return False

remaining_videos = [v for v in test_videos if needs_paraphrase(v)]
print(f"✓ Remaining to paraphrase: {len(remaining_videos)} videos ({len(remaining_videos) * len(MODALITIES)} captions)")

if len(remaining_videos) == 0:
    print("\nAll videos already paraphrased. Nothing to do.")
    print(f"Paraphrased captions stored at: {OUTPUT_PATH}")
    sys.exit(0)

total_captions = len(remaining_videos) * len(MODALITIES)

# Paraphrase all captions
print(f"\nParaphrasing with {OLLAMA_MODEL}...")
print("(This may take several minutes depending on model speed)")

paraphrased_captions = dict(existing_paraphrases)  # Start from existing data
failed_count = 0
success_count = 0
skipped_count = 0

with tqdm(total=total_captions, desc="Paraphrasing progress") as pbar:
    for vid in remaining_videos:
        if vid not in captions_data:
            pbar.update(len(MODALITIES))
            continue
        
        vid_data = captions_data[vid]
        
        # Keep any existing paraphrases for this video
        if vid not in paraphrased_captions:
            paraphrased_captions[vid] = {}
        
        for modality in MODALITIES:
            # Skip if already paraphrased
            if paraphrased_captions[vid].get(modality, ''):
                skipped_count += 1
                pbar.update(1)
                continue
            
            caption = vid_data.get(modality, "")
            
            if not caption:
                paraphrased_captions[vid][modality] = ""
                pbar.update(1)
                continue
            
            # Get paraphrase
            paraphrase = paraphrase_with_ollama(caption)
            
            if paraphrase:
                paraphrased_captions[vid][modality] = paraphrase
                success_count += 1
            else:
                # Do not fallback to original text; mark missing paraphrase explicitly
                paraphrased_captions[vid][modality] = "NA"
                failed_count += 1
                print(f"\n  ⚠ Failed to paraphrase {vid}/{modality}, set to NA")
            
            pbar.update(1)
            time.sleep(0.5)  # Spacing between requests
            
            # Progress indicator every 20 captions
            if (success_count + failed_count) % 20 == 0:
                pbar.set_description(f"Paraphrasing ({success_count} ok, {failed_count} fail, {skipped_count} skip)")
        
        # Save after every processed video so progress is visible immediately
        save_paraphrases(paraphrased_captions, OUTPUT_PATH)
        pbar.set_postfix_str(f"saved={len(paraphrased_captions)}")

# ==================== SAVE PARAPHRASED CAPTIONS ====================

print("\n" + "="*70)
print("SAVING PARAPHRASED CAPTIONS")
print("="*70)

save_paraphrases(paraphrased_captions, OUTPUT_PATH)

total_paraphrased = sum(1 for v in paraphrased_captions if all(paraphrased_captions[v].get(m) for m in MODALITIES))
test_paraphrased = sum(1 for v in test_videos if v in paraphrased_captions and all(paraphrased_captions[v].get(m) for m in MODALITIES))
print(f"\n✓ Paraphrased captions saved to: {OUTPUT_PATH}")
print(f"  Test videos paraphrased: {test_paraphrased}/{len(test_videos)}")
print(f"  Total paraphrased videos in file: {total_paraphrased}")
print(f"  New this run: {success_count} captions across {len(remaining_videos)} videos")
print(f"  Skipped (already done): {skipped_count}")
print(f"  Success: {success_count}")
print(f"  Failed: {failed_count} (saved as NA)")

# ==================== SAMPLE OUTPUT ====================

print("\n" + "="*70)
print("SAMPLE PARAPHRASES")
print("="*70)

sample_vids = remaining_videos[:3] if remaining_videos else list(paraphrased_captions.keys())[:3]
for vid in sample_vids:
    print(f"\nVideo: {vid}")
    for modality in MODALITIES:
        original = captions_data.get(vid, {}).get(modality, "")[:100]
        paraphrase = paraphrased_captions.get(vid, {}).get(modality, "")[:100]
        
        mod_name = modality.replace('_caption', '')
        print(f"\n  {mod_name}:")
        print(f"    Original:   {original}...")
        print(f"    Paraphrase: {paraphrase}...")

print("\n" + "="*70)
print("PARAPHRASING COMPLETE")
print("="*70)
print(f"""
Scalability notes:
  - Re-run after re-training (2_train.py) to paraphrase any new test videos
  - Already-paraphrased videos are automatically skipped (resume support)
  - Old paraphrases for videos no longer in test set are kept harmlessly
  
Next steps:
  python src/4_evaluate.py  (evaluate with paraphrased queries)
""")
