"""
Prepare Training Data for Meta-Learner (Updated with Oracle Weights)
=====================================================================
Loads oracle ground truth weights (computed empirically), creates queries
with 1-2 paraphrases, and splits into train/val/test.

Output:
  queries/train_queries.json
  queries/val_queries.json
  queries/test_queries.json
  queries/query_embeddings.npy
"""

import os
import json
import numpy as np
import torch
import clip
from tqdm import tqdm
import random

# ─── Paths ────────────────────────────────────────────────────────────────────
ORACLE_FILE = 'queries/oracle_ground_truth.json'
OUT_DIR = 'queries'
os.makedirs(OUT_DIR, exist_ok=True)

# ─── Query Type Classification ───────────────────────────────────────────────
def classify_query_type(text):
    """Classify query into action/object/scene/audio based on keywords."""
    text_lower = text.lower()
    
    action_words = ['moving', 'walks', 'runs', 'stirs', 'plays', 'jumps', 
                    'dancing', 'driving', 'talking', 'singing', 'doing']
    if any(w in text_lower for w in action_words):
        return 'action'
    
    audio_words = ['sound', 'music', 'speech', 'voice', 'audio', 'noise',
                   'singing', 'talking', 'says', 'hear']
    if any(w in text_lower for w in audio_words):
        return 'audio'
    
    object_words = ['car', 'person', 'dog', 'ball', 'chair', 'table',
                    'pot', 'food', 'object', 'item']
    if any(w in text_lower for w in object_words):
        return 'object'
    
    return 'scene'

# ─── Paraphrase Generation (Reduced to 1-2 per caption) ─────────────────────
def generate_paraphrases(caption, modality, num_paraphrases=1):
    """
    Generate 1 paraphrase per caption (+ original = 2 total).
    Reduced from 4 to avoid redundancy.
    """
    paraphrases = [caption]  # Original always included
    
    if num_paraphrases == 0:
        return paraphrases
    
    # Add 1 simple paraphrase based on modality
    if modality == 'video_caption':
        paraphrases.append(f"Show me videos where {caption.lower()}")
    elif modality == 'image_caption':
        paraphrases.append(f"Find videos with {caption.lower()}")
    elif modality == 'text_caption':
        paraphrases.append(f"Videos about {caption.lower()}")
    elif modality == 'audio_caption':
        paraphrases.append(f"Videos with audio: {caption.lower()}")
    
    return paraphrases

# ─── Load Oracle Weights ──────────────────────────────────────────────────────
def load_oracle_weights():
    """Load precomputed oracle weights."""
    with open(ORACLE_FILE, 'r') as f:
        oracle_data = json.load(f)
    
    print(f"Loaded oracle weights for {len(oracle_data)} videos")
    return oracle_data

# ─── Generate Query Dataset ──────────────────────────────────────────────────
def generate_queries(oracle_data, num_paraphrases=1):
    """
    Generate queries from oracle data.
    Each video contributes 4 modalities × 2 paraphrases = 8 queries.
    
    Args:
        num_paraphrases: 0 = original only, 1 = original + 1 paraphrase
    """
    queries = []
    
    for video_id, vid_data in tqdm(oracle_data.items(), desc="Generating queries"):
        for modality in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
            if modality not in vid_data:
                continue
            
            caption = vid_data[modality]['caption']
            oracle_weights = vid_data[modality]['oracle_weights']
            
            # Generate original + paraphrases
            paraphrases = generate_paraphrases(caption, modality, num_paraphrases)
            
            for i, query_text in enumerate(paraphrases):
                query = {
                    'query_id': f"{video_id}_{modality.split('_')[0]}_{i}",
                    'query_text': query_text,
                    'source_video': video_id,
                    'source_modality': modality,
                    'oracle_weights': oracle_weights,  # ← Empirical, not arbitrary!
                    'query_type': classify_query_type(query_text),
                    'is_original_caption': (i == 0),
                    'individual_ranks': vid_data[modality]['individual_ranks']
                }
                queries.append(query)
    
    print(f"Generated {len(queries)} total queries from {len(oracle_data)} videos")
    return queries

# ─── Split into Train/Val/Test ───────────────────────────────────────────────
def split_queries(queries, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Split by source video (not by query) to avoid leakage.
    All queries from a video go into the same split.
    """
    # Group by source video
    by_video = {}
    for q in queries:
        vid = q['source_video']
        by_video.setdefault(vid, []).append(q)
    
    video_ids = list(by_video.keys())
    random.shuffle(video_ids)
    
    n = len(video_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_vids = video_ids[:n_train]
    val_vids = video_ids[n_train:n_train + n_val]
    test_vids = video_ids[n_train + n_val:]
    
    train_queries = [q for vid in train_vids for q in by_video[vid]]
    val_queries = [q for vid in val_vids for q in by_video[vid]]
    test_queries = [q for vid in test_vids for q in by_video[vid]]
    
    print(f"\nSplit:")
    print(f"  Train: {len(train_vids)} videos → {len(train_queries)} queries")
    print(f"  Val:   {len(val_vids)} videos → {len(val_queries)} queries")
    print(f"  Test:  {len(test_vids)} videos → {len(test_queries)} queries")
    
    return train_queries, val_queries, test_queries

# ─── Encode Queries with CLIP ────────────────────────────────────────────────
def encode_queries(all_queries):
    """Encode all query texts using CLIP text encoder."""
    print("\nEncoding queries with CLIP...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _ = clip.load("ViT-B/32", device=device)
    
    query_texts = [q['query_text'] for q in all_queries]
    query_ids = [q['query_id'] for q in all_queries]
    
    # Encode in batches
    batch_size = 256
    embeddings = []
    
    for i in tqdm(range(0, len(query_texts), batch_size), desc="Encoding"):
        batch = query_texts[i:i + batch_size]
        tokens = clip.tokenize(batch, truncate=True).to(device)
        
        with torch.no_grad():
            emb = model.encode_text(tokens)
            emb = emb.cpu().numpy()
        
        embeddings.append(emb)
    
    embeddings = np.vstack(embeddings)
    
    # Create mapping from query_id to embedding index
    id_to_idx = {qid: idx for idx, qid in enumerate(query_ids)}
    
    return embeddings, id_to_idx

# ─── Save Everything ──────────────────────────────────────────────────────────
def save_splits(train_q, val_q, test_q, embeddings, id_to_idx):
    """Save query splits and embeddings."""
    
    with open(os.path.join(OUT_DIR, 'train_queries.json'), 'w') as f:
        json.dump(train_q, f, indent=2)
    
    with open(os.path.join(OUT_DIR, 'val_queries.json'), 'w') as f:
        json.dump(val_q, f, indent=2)
    
    with open(os.path.join(OUT_DIR, 'test_queries.json'), 'w') as f:
        json.dump(test_q, f, indent=2)
    
    np.save(os.path.join(OUT_DIR, 'query_embeddings.npy'), embeddings)
    
    with open(os.path.join(OUT_DIR, 'query_id_to_idx.json'), 'w') as f:
        json.dump(id_to_idx, f, indent=2)
    
    print(f"\nSaved to {OUT_DIR}/")
    print(f"  train_queries.json: {len(train_q)} queries")
    print(f"  val_queries.json: {len(val_q)} queries")
    print(f"  test_queries.json: {len(test_q)} queries")
    print(f"  query_embeddings.npy: {embeddings.shape}")

# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    
    # Load oracle weights
    oracle_data = load_oracle_weights()
    
    # Generate queries (original + 1 paraphrase = 2 per caption)
    queries = generate_queries(oracle_data, num_paraphrases=1)
    
    # Split
    train_q, val_q, test_q = split_queries(queries)
    
    # Encode all queries
    all_queries = train_q + val_q + test_q
    embeddings, id_to_idx = encode_queries(all_queries)
    
    # Save
    save_splits(train_q, val_q, test_q, embeddings, id_to_idx)
    
    # Print oracle weight statistics
    print("\n" + "=" * 70)
    print("ORACLE WEIGHT DISTRIBUTION")
    print("=" * 70)
    
    for mod in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
        mod_queries = [q for q in all_queries if q['source_modality'] == mod]
        if not mod_queries:
            continue
        
        weights = np.array([q['oracle_weights'] for q in mod_queries])
        print(f"\n{mod} ({len(mod_queries)} queries):")
        print(f"  Video: {weights[:, 0].mean():.3f} ± {weights[:, 0].std():.3f}")
        print(f"  Image: {weights[:, 1].mean():.3f} ± {weights[:, 1].std():.3f}")
        print(f"  Text:  {weights[:, 2].mean():.3f} ± {weights[:, 2].std():.3f}")
        print(f"  Audio: {weights[:, 3].mean():.3f} ± {weights[:, 3].std():.3f}")
    
    print("\n✓ Data preparation complete!")