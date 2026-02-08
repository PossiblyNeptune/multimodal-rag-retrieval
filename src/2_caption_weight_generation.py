"""
Intra-modality Caption Similarity Weights
==========================================
For each video with all 4 complete captions:
- Encode each caption (video_caption, image_caption, text_caption, audio_caption)
- Compare each caption to ALL captions of its type
- Average similarity = representativeness score for that modality
- Softmax to get final weights
- Save to JSON in real-time
"""

import os
import json
import numpy as np
import torch
import clip
from tqdm import tqdm
import sys
sys.path.append('.')

# Load captions
with open('captions/generated_captions.json', 'r') as f:
    captions_data = json.load(f)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# Load CLIP
print("Loading CLIP...")
clip_model, _ = clip.load("ViT-B/32", device=device)

def encode_text(text):
    """Encode text with CLIP (L2 normalized)."""
    tokens = clip.tokenize([text], truncate=True).to(device)
    with torch.no_grad():
        emb = clip_model.encode_text(tokens)
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        emb = emb.cpu().numpy()[0]
    return emb

def cosine_similarity(a, b):
    """Cosine similarity between normalized vectors."""
    a = a.flatten()
    b = b.flatten()
    if len(a) != len(b):
        min_len = min(len(a), len(b))
        a = a[:min_len]
        b = b[:min_len]
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return np.dot(a, b) / (norm_a * norm_b)

def softmax(x):
    """Softmax."""
    x = np.array(x)
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()

# Find videos with all 4 captions
print("\nFinding videos with all 4 complete captions...")
valid_videos = {}
for vid, caps in captions_data.items():
    if all(caps.get(k) for k in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']):
        valid_videos[vid] = caps

print(f"Found {len(valid_videos)} videos with all 4 captions")

# Pre-encode all captions by type
print("\nPre-encoding all captions by type...")
encoded_by_type = {}
caption_index = {}  # Maps (caption_type, text) -> index in encoded_by_type

for ctype in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
    print(f"  Encoding {ctype}...")
    embeddings = []
    cap_texts = []
    
    for vid in valid_videos:
        text = valid_videos[vid][ctype]
        embeddings.append(encode_text(text))
        cap_texts.append((vid, text))
    
    encoded_by_type[ctype] = np.array(embeddings)
    caption_index[ctype] = cap_texts
    print(f"    Encoded {len(embeddings)} {ctype}s")

# Compute intra-modal weights
print("\nComputing cross-modal similarity weights...")
output_file = 'queries/generated_weights_for_captions.json'
intra_data = {}

with tqdm(total=len(valid_videos), desc="Computing weights") as pbar:
    for idx, (vid, caps) in enumerate(valid_videos.items()):
        intra_data[vid] = {}
        all_caption_scores = [[], [], [], []]  # [video, image, text, audio] scores from all 4 captions
        
        # For each of the 4 captions in this video
        for caption_type_idx, caption_type in enumerate(['video_caption', 'image_caption', 'text_caption', 'audio_caption']):
            caption_text = caps[caption_type]
            this_emb = encode_text(caption_text)
            
            # Compare this caption to ALL caption types in the dataset
            caption_modality_scores = []
            for modality_idx, modality_type in enumerate(['video_caption', 'image_caption', 'text_caption', 'audio_caption']):
                all_embs = encoded_by_type[modality_type]
                similarities = []
                for i in range(len(all_embs)):
                    if i != idx:  # Skip self
                        sim = cosine_similarity(this_emb, all_embs[i])
                        similarities.append(sim)
                
                # Average similarity to this modality type
                avg_sim = np.mean(similarities) if similarities else 0.0
                caption_modality_scores.append(avg_sim)
                all_caption_scores[modality_idx].append(avg_sim)
            
            # Store per-caption scores
            weights = softmax(caption_modality_scores).tolist()
            modality_names = ['video', 'image', 'text', 'audio']
            best_modality = modality_names[np.argmax(caption_modality_scores)]
            worst_modality = modality_names[np.argmin(caption_modality_scores)]
            
            intra_data[vid][caption_type] = {
                'caption': caption_text,
                'query_modality': caption_type,
                'modality_scores': [float(s) for s in caption_modality_scores],
                'intra_modal_weights': weights,
                'best_modality': best_modality,
                'worst_modality': worst_modality
            }
        
        # Compute average weights across all 4 captions for this video
        avg_modality_scores = [np.mean(scores) for scores in all_caption_scores]
        avg_weights = softmax(avg_modality_scores).tolist()
        avg_best = modality_names[np.argmax(avg_modality_scores)]
        avg_worst = modality_names[np.argmin(avg_modality_scores)]
        
        intra_data[vid]['averaged'] = {
            'modality_scores': [float(s) for s in avg_modality_scores],
            'intra_modal_weights': avg_weights,
            'best_modality': avg_best,
            'worst_modality': avg_worst
        }
        
        # Save in real-time
        with open(output_file, 'w') as f:
            json.dump(intra_data, f, indent=2)
        
        pbar.update(1)

# Print statistics
print("\n" + "="*70)
print("CROSS-MODAL WEIGHT STATISTICS")
print("="*70)

# Group weights by query modality
stats_by_query = {
    'video_caption': {'video': [], 'image': [], 'text': [], 'audio': []},
    'image_caption': {'video': [], 'image': [], 'text': [], 'audio': []},
    'text_caption': {'video': [], 'image': [], 'text': [], 'audio': []},
    'audio_caption': {'video': [], 'image': [], 'text': [], 'audio': []}
}

avg_stats = {'video': [], 'image': [], 'text': [], 'audio': []}

for vid_data in intra_data.values():
    for caption_type, info in vid_data.items():
        w = info['intra_modal_weights']
        if caption_type == 'averaged':
            avg_stats['video'].append(w[0])
            avg_stats['image'].append(w[1])
            avg_stats['text'].append(w[2])
            avg_stats['audio'].append(w[3])
        else:
            stats_by_query[caption_type]['video'].append(w[0])
            stats_by_query[caption_type]['image'].append(w[1])
            stats_by_query[caption_type]['text'].append(w[2])
            stats_by_query[caption_type]['audio'].append(w[3])

print("\nAVERAGED across all 4 captions per video:")
for modality in ['video', 'image', 'text', 'audio']:
    weights = avg_stats[modality]
    print(f"  {modality.upper():8s}: {np.mean(weights):.3f} ± {np.std(weights):.3f}")

print("\nBy query modality:")
for query_mod in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
    print(f"\n{query_mod}:")
    for mod in ['video', 'image', 'text', 'audio']:
        weights = stats_by_query[query_mod][mod]
        if weights:
            print(f"  {mod:8s}: {np.mean(weights):.3f} ± {np.std(weights):.3f}")

print("\n" + "="*70)
print(f"Saved {len(intra_data)} videos to {output_file}")

for query_type in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
    print(f"\n{query_type}:")
    for modality in ['video', 'image', 'text', 'audio']:
        weights_list = stats_by_query[query_type][modality]
        print(f"  {modality:6s} weight: {np.mean(weights_list):.3f} ± {np.std(weights_list):.3f}")

print("\n" + "="*70)
print(f"Saved {len(intra_data)} videos to {output_file}")

# Generate detailed statistics report
print("\nGenerating detailed statistics report...")
stats_report = {
    'summary': {
        'total_videos': len(valid_videos),
        'method': 'cross-modal caption similarity'
    },
    'averaged_across_captions': {
        'video': {
            'mean': float(np.mean(avg_stats['video'])),
            'std': float(np.std(avg_stats['video'])),
            'min': float(np.min(avg_stats['video'])),
            'max': float(np.max(avg_stats['video'])),
            'median': float(np.median(avg_stats['video']))
        },
        'image': {
            'mean': float(np.mean(avg_stats['image'])),
            'std': float(np.std(avg_stats['image'])),
            'min': float(np.min(avg_stats['image'])),
            'max': float(np.max(avg_stats['image'])),
            'median': float(np.median(avg_stats['image']))
        },
        'text': {
            'mean': float(np.mean(avg_stats['text'])),
            'std': float(np.std(avg_stats['text'])),
            'min': float(np.min(avg_stats['text'])),
            'max': float(np.max(avg_stats['text'])),
            'median': float(np.median(avg_stats['text']))
        },
        'audio': {
            'mean': float(np.mean(avg_stats['audio'])),
            'std': float(np.std(avg_stats['audio'])),
            'min': float(np.min(avg_stats['audio'])),
            'max': float(np.max(avg_stats['audio'])),
            'median': float(np.median(avg_stats['audio']))
        }
    },
    'by_query_type': {}
}

for query_mod in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
    query_stats = {
        'video': {
            'mean': float(np.mean(stats_by_query[query_mod]['video'])),
            'std': float(np.std(stats_by_query[query_mod]['video'])),
            'min': float(np.min(stats_by_query[query_mod]['video'])),
            'max': float(np.max(stats_by_query[query_mod]['video'])),
            'median': float(np.median(stats_by_query[query_mod]['video']))
        },
        'image': {
            'mean': float(np.mean(stats_by_query[query_mod]['image'])),
            'std': float(np.std(stats_by_query[query_mod]['image'])),
            'min': float(np.min(stats_by_query[query_mod]['image'])),
            'max': float(np.max(stats_by_query[query_mod]['image'])),
            'median': float(np.median(stats_by_query[query_mod]['image']))
        },
        'text': {
            'mean': float(np.mean(stats_by_query[query_mod]['text'])),
            'std': float(np.std(stats_by_query[query_mod]['text'])),
            'min': float(np.min(stats_by_query[query_mod]['text'])),
            'max': float(np.max(stats_by_query[query_mod]['text'])),
            'median': float(np.median(stats_by_query[query_mod]['text']))
        },
        'audio': {
            'mean': float(np.mean(stats_by_query[query_mod]['audio'])),
            'std': float(np.std(stats_by_query[query_mod]['audio'])),
            'min': float(np.min(stats_by_query[query_mod]['audio'])),
            'max': float(np.max(stats_by_query[query_mod]['audio'])),
            'median': float(np.median(stats_by_query[query_mod]['audio']))
        }
    }
    stats_report['by_query_type'][query_mod] = query_stats

# Save stats report as JSON
stats_file = 'queries/generated_weights_for_captions_report.json'
with open(stats_file, 'w') as f:
    json.dump(stats_report, f, indent=2)

print(f"Saved JSON statistics report to {stats_file}")

# Also save human-readable version
txt_file = 'queries/generated_weights_for_captions_report.txt'
with open(txt_file, 'w') as f:
    f.write("INTRA-MODAL (CROSS-MODAL CAPTION) WEIGHTS DETAILED STATISTICS\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Total Videos: {stats_report['summary']['total_videos']}\n")
    f.write(f"Method: {stats_report['summary']['method']}\n\n")
    
    f.write("AVERAGED ACROSS ALL 4 CAPTIONS PER VIDEO\n")
    f.write("-" * 70 + "\n")
    for modality in ['video', 'image', 'text', 'audio']:
        stats = stats_report['averaged_across_captions'][modality]
        f.write(f"\n  {modality.upper()} Modality Weight:\n")
        f.write(f"    Mean:   {stats['mean']:.4f}\n")
        f.write(f"    Std:    {stats['std']:.4f}\n")
        f.write(f"    Min:    {stats['min']:.4f}\n")
        f.write(f"    Max:    {stats['max']:.4f}\n")
        f.write(f"    Median: {stats['median']:.4f}\n")
    
    for query_mod in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
        f.write(f"\n\n{query_mod.upper()}\n")
        f.write("-" * 70 + "\n")
        for modality in ['video', 'image', 'text', 'audio']:
            stats = stats_report['by_query_type'][query_mod][modality]
            f.write(f"\n  {modality.upper()} Modality Weight:\n")
            f.write(f"    Mean:   {stats['mean']:.4f}\n")
            f.write(f"    Std:    {stats['std']:.4f}\n")
            f.write(f"    Min:    {stats['min']:.4f}\n")
            f.write(f"    Max:    {stats['max']:.4f}\n")
            f.write(f"    Median: {stats['median']:.4f}\n")

print(f"Saved TXT statistics report to {txt_file}\n")
