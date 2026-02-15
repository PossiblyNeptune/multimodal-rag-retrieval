"""
Paraphrase Query Captions Using Ollama

Creates one paraphrase per caption using a local Ollama model.
Paraphrases keep the same meaning but use different wording/phrasing.
Used to make retrieval task harder (less exact matching).

Requires: Ollama running locally with a model (e.g., ollama run llama2)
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

# Prompt to paraphrase captions - keep meaning, change wording
PARAPHRASE_PROMPT = """Rephrase the following caption with different wording and phrasing, but keep the exact same meaning and length. 
Do not add new information or lose any details. Just use different words and sentence structure.
Return ONLY the rephrased caption, with no explanation or quotes.

Caption: {caption}

Rephrased:"""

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
print("PARAPHRASING CAPTIONS WITH OLLAMA")
print("="*70)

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
with open('captions/generated_captions.json', 'r') as f:
    captions_data = json.load(f)

# Load test set video IDs from training results
print("Loading test set video IDs...")
with open('queries/meta_learning_evaluation_v2.json', 'r') as f:
    meta_results = json.load(f)

test_videos = list(set(meta_results['test_predictions']['videos']))  # Deduplicate (4 captions per video)
test_videos.sort()  # Deterministic order
print(f"✓ Test set: {len(test_videos)} unique videos")

# Load existing paraphrases (resume support)
output_file = 'captions/paraphrased_captions.json'
existing_paraphrases = {}
if os.path.exists(output_file):
    with open(output_file, 'r') as f:
        existing_paraphrases = json.load(f)
    print(f"✓ Loaded {len(existing_paraphrases)} existing paraphrased videos (will skip)")

# Filter to only videos not yet paraphrased
remaining_videos = [v for v in test_videos if v not in existing_paraphrases]
print(f"✓ Remaining to paraphrase: {len(remaining_videos)} videos ({len(remaining_videos) * 4} captions)")

if len(remaining_videos) == 0:
    print("\nAll test videos already paraphrased. Nothing to do.")
    print(f"Paraphrased captions stored at: {output_file}")
    sys.exit(0)

total_captions = len(remaining_videos) * 4

# Paraphrase only test set captions
print(f"\nParaphrasing test captions with {OLLAMA_MODEL}...")
print("(This may take several minutes depending on model speed)")

paraphrased_captions = dict(existing_paraphrases)  # Start from existing data
modalities = ['video_caption', 'image_caption', 'text_caption', 'audio_caption']
failed_count = 0
success_count = 0
vids_since_save = 0

with tqdm(total=total_captions, desc="Paraphrasing progress") as pbar:
    for vid in remaining_videos:
        if vid not in captions_data:
            pbar.update(4)
            continue
        
        vid_data = captions_data[vid]
        paraphrased_captions[vid] = {}
        
        for modality in modalities:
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
                # Fallback: use original if paraphrase fails
                paraphrased_captions[vid][modality] = caption
                failed_count += 1
                print(f"\n  ⚠ Failed to paraphrase {vid}/{modality}, using original")
            
            pbar.update(1)
            time.sleep(0.5)  # Spacing between requests
            
            # Progress indicator every 20 captions
            if (success_count + failed_count) % 20 == 0:
                pbar.set_description(f"Paraphrasing ({success_count} success, {failed_count} failed)")
        
        # Save incrementally every 10 videos
        vids_since_save += 1
        if vids_since_save >= 10:
            with open(output_file, 'w') as f:
                json.dump(paraphrased_captions, f, indent=2)
            vids_since_save = 0

# ==================== SAVE PARAPHRASED CAPTIONS ====================

print("\n" + "="*70)
print("SAVING PARAPHRASED CAPTIONS")
print("="*70)

with open(output_file, 'w') as f:
    json.dump(paraphrased_captions, f, indent=2)

print(f"\n✓ Paraphrased captions saved to: {output_file}")
print(f"  Total paraphrased videos: {len(paraphrased_captions)}/{len(test_videos)}")
print(f"  New this run: {len(remaining_videos)}")
print(f"  Success: {success_count}/{total_captions}")
print(f"  Failed: {failed_count}/{total_captions} (using originals as fallback)")

# ==================== SAMPLE OUTPUT ====================

print("\n" + "="*70)
print("SAMPLE PARAPHRASES")
print("="*70)

sample_vids = remaining_videos[:3] if remaining_videos else list(paraphrased_captions.keys())[:3]
for vid in sample_vids:
    print(f"\nVideo: {vid}")
    for modality in ['video_caption', 'audio_caption']:  # Show video and audio samples
        original = captions_data.get(vid, {}).get(modality, "")[:100]
        paraphrase = paraphrased_captions.get(vid, {}).get(modality, "")[:100]
        
        print(f"\n  {modality}:")
        print(f"    Original:   {original}...")
        print(f"    Paraphrase: {paraphrase}...")

print("\n" + "="*70)
print("PARAPHRASING COMPLETE")
print("="*70)
print(f"""
Next steps:
1. Update evaluation script to use paraphrased_captions.json
2. Run evaluation: python src/4_query_based_retrieval_evaluation_crossmodal.py

The evaluation will now use paraphrased test queries (harder task).
Compare results with original evaluation to see impact of query difficulty.
""")
