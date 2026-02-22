"""
V2 Evaluation: Full Retrieval Evaluation with Mixed Multi-Video Queries
========================================================================
Evaluates the V2 trained weight predictor on:
  A) Single-query retrieval (comparable to old pipeline)
  B) Mixed multi-video queries (harder benchmark)

Uses paraphrased captions for test queries, original captions for database.
3 modalities only: video, image, text.

Usage:
    python src/v2_evaluate.py
"""

import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
from tqdm import tqdm
import sys
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from collections import defaultdict

# ==================== CONFIGURATION ====================

MODALITIES = ['video_caption', 'image_caption', 'text_caption']
MODALITY_NAMES = ['video', 'image', 'text']
NUM_MODALITIES = 3
K_VALUES = [5, 10, 20]
MIN_WEIGHT_FLOOR = 0.05           # Must match training config

# Mixed query settings
NUM_MIXED_TRIPLETS = 1000          # Number of random triplets to evaluate
MIXED_QUERY_COUNT = 3             # Videos per mixed query
MIXED_RANDOM_SEED = 123           # Reproducible triplet sampling

# Paths
CAPTIONS_PATH = 'captions/generated_captions.json'
PARAPHRASED_PATH = 'captions/paraphrased_captions.json'
TRAINING_RESULTS_PATH = 'queries/training_results.json'
MODEL_PATH = 'src/trained_model.pt'
OUTPUT_PATH = 'queries/evaluation_results.json'

# ==================== SETUP ====================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# ==================== MODEL ====================

class ModalWeightPredictorV2(nn.Module):
    def __init__(self, embedding_dim=512, num_modalities=NUM_MODALITIES):
        super().__init__()
        input_dim = embedding_dim + num_modalities
        
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, num_modalities)
        
        self.dropout = nn.Dropout(0.3)
        self.log_temperature = nn.Parameter(torch.tensor(np.log(0.1)))
    
    def forward(self, query_embedding, modality_onehot):
        x = torch.cat([query_embedding, modality_onehot], dim=1)
        
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        logits = self.fc3(x)
        temperature = torch.exp(self.log_temperature).clamp(min=0.01, max=2.0)
        raw_weights = F.softmax(logits / temperature, dim=1)
        
        # Mix with uniform to enforce minimum weight floor (must match training)
        epsilon = NUM_MODALITIES * MIN_WEIGHT_FLOOR  # 3 * 0.05 = 0.15
        uniform = torch.ones_like(raw_weights) / NUM_MODALITIES
        weights = (1 - epsilon) * raw_weights + epsilon * uniform
        
        return weights
    
    @property
    def temperature(self):
        return torch.exp(self.log_temperature).item()

# ==================== LOAD DATA ====================

print("\nLoading data...")

with open(CAPTIONS_PATH, 'r') as f:
    captions_data = json.load(f)

paraphrased_captions = None
try:
    with open(PARAPHRASED_PATH, 'r') as f:
        paraphrased_captions = json.load(f)
    print(f"  ✓ Paraphrased captions: {len(paraphrased_captions)} videos")
except FileNotFoundError:
    print(f"  ⚠ No paraphrased captions found, using originals for test queries")

with open(TRAINING_RESULTS_PATH, 'r') as f:
    training_results = json.load(f)

test_video_ids = training_results['test_videos']
print(f"  ✓ Test videos: {len(test_video_ids)}")

# Filter to videos with all 3 captions
valid_videos = {}
for vid, caps in captions_data.items():
    if all(caps.get(k) for k in MODALITIES):
        valid_videos[vid] = caps

sorted_video_ids = sorted(valid_videos.keys())
num_videos = len(sorted_video_ids)
vid_to_idx = {vid: idx for idx, vid in enumerate(sorted_video_ids)}
idx_to_vid = {idx: vid for vid, idx in vid_to_idx.items()}

test_indices = [vid_to_idx[v] for v in test_video_ids if v in vid_to_idx]
print(f"  ✓ Total database videos: {num_videos}")
print(f"  ✓ Test indices resolved: {len(test_indices)}")

# ==================== LOAD MODEL ====================

print("\nLoading model...")
model = ModalWeightPredictorV2().to(device)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"  ✓ Model loaded from {MODEL_PATH}")
    print(f"  ✓ Temperature: {model.temperature:.4f}")
else:
    print(f"  ✗ Model not found at {MODEL_PATH}. Run 2_train.py first!")
    sys.exit(1)

# ==================== ENCODE CAPTIONS ====================

print("\nLoading CLIP...")
clip_model, _ = clip.load("ViT-B/32", device=device)

def encode_texts(texts, batch_size=64):
    """Encode a list of texts with CLIP."""
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        tokens = clip.tokenize(batch, truncate=True).to(device)
        with torch.no_grad():
            embs = clip_model.encode_text(tokens)
            embs = F.normalize(embs, p=2, dim=-1)
            all_embs.append(embs)
    return torch.cat(all_embs, dim=0).float()

# Encode database captions (originals)
print("\nEncoding database captions (originals)...")
db_embeddings = {}
for mod in MODALITIES:
    mod_name = mod.replace('_caption', '')
    print(f"  {mod_name}...")
    texts = [valid_videos[vid][mod] for vid in sorted_video_ids]
    db_embeddings[mod] = encode_texts(texts).to(device)
    print(f"    Shape: {db_embeddings[mod].shape}")

print("✓ Database encoded!")

# ==================== HELPER FUNCTIONS ====================

@torch.no_grad()
def predict_weights(query_emb, mod_idx):
    """Predict weights for a single query."""
    if query_emb.dim() == 1:
        query_emb = query_emb.unsqueeze(0)
    mod_onehot = torch.zeros(1, NUM_MODALITIES, device=device)
    mod_onehot[0, mod_idx] = 1.0
    return model(query_emb, mod_onehot).squeeze(0)


def compute_weighted_scores(query_emb, weights):
    """Compute weighted retrieval scores for one query against all db videos."""
    if query_emb.dim() == 1:
        query_emb = query_emb.unsqueeze(0)
    
    scores = torch.zeros(num_videos, device=device)
    for m_idx, mod in enumerate(MODALITIES):
        sim = torch.mm(query_emb, db_embeddings[mod].t()).squeeze(0)  # (N,)
        scores += weights[m_idx] * sim
    return scores


def rank_from_scores(scores, target_idx):
    """Get the rank of a target video given scores."""
    ranked = torch.argsort(scores, descending=True)
    rank = (ranked == target_idx).nonzero(as_tuple=True)[0].item() + 1
    return rank, ranked


def compute_metrics_from_ranks(all_ranks, ks=K_VALUES):
    """Compute MRR, Recall, NDCG, Mean/Median Rank from a list of ranks."""
    all_ranks = np.array(all_ranks)
    metrics = {}
    for k in ks:
        metrics[f'mrr@{k}'] = float(np.mean([1.0/r if r <= k else 0.0 for r in all_ranks]))
        metrics[f'recall@{k}'] = float(np.mean(all_ranks <= k))
        ndcg = [1.0/np.log2(r+1) if r <= k else 0.0 for r in all_ranks]
        metrics[f'ndcg@{k}'] = float(np.mean(ndcg))
    metrics['mean_rank'] = float(all_ranks.mean())
    metrics['median_rank'] = float(np.median(all_ranks))
    return metrics


# ==================== EVALUATION A: SINGLE-QUERY RETRIEVAL ====================

print("\n" + "="*70)
print("EVALUATION A: SINGLE-QUERY RETRIEVAL")
print("="*70)
print("Each test video × 3 modalities = one query each")
print("Queries use paraphrased captions; database uses originals")

baseline_weight = 1.0 / NUM_MODALITIES

# Per-modality tracking
single_results_model = {m: [] for m in MODALITY_NAMES}
single_results_baseline = {m: [] for m in MODALITY_NAMES}
single_all_model = []
single_all_baseline = []
single_per_query = []

for vid_idx in tqdm(test_indices, desc="Single-query eval"):
    vid = idx_to_vid[vid_idx]
    
    for mod_idx, mod in enumerate(MODALITIES):
        mod_name = MODALITY_NAMES[mod_idx]
        
        # Get query text: paraphrased if available, else original
        if paraphrased_captions and vid in paraphrased_captions:
            query_text = paraphrased_captions[vid].get(mod, "")
        else:
            query_text = ""
        if not query_text:
            query_text = valid_videos[vid].get(mod, "")
        if not query_text:
            continue
        
        # Encode query
        tokens = clip.tokenize([query_text], truncate=True).to(device)
        with torch.no_grad():
            query_emb = clip_model.encode_text(tokens)
            query_emb = F.normalize(query_emb, p=2, dim=-1).float().squeeze(0)
        
        # Model prediction
        weights = predict_weights(query_emb, mod_idx)
        scores_model = compute_weighted_scores(query_emb, weights)
        rank_model, ranked_model = rank_from_scores(scores_model, vid_idx)
        
        # Baseline (uniform)
        uniform_w = torch.full((NUM_MODALITIES,), baseline_weight, device=device)
        scores_baseline = compute_weighted_scores(query_emb, uniform_w)
        rank_baseline, ranked_baseline = rank_from_scores(scores_baseline, vid_idx)
        
        single_results_model[mod_name].append(rank_model)
        single_results_baseline[mod_name].append(rank_baseline)
        single_all_model.append(rank_model)
        single_all_baseline.append(rank_baseline)
        
        # Top-5 for model
        top5 = [idx_to_vid[int(ranked_model[i])] for i in range(min(5, len(ranked_model)))]
        
        single_per_query.append({
            'video_id': vid,
            'query_modality': mod_name,
            'model_rank': rank_model,
            'baseline_rank': rank_baseline,
            'predicted_weights': weights.cpu().tolist(),
            'top_5_videos': top5,
            'query_text': query_text
        })

# Aggregate metrics
print("\n--- Single-Query Aggregate Results ---")
single_metrics_model = compute_metrics_from_ranks(single_all_model)
single_metrics_baseline = compute_metrics_from_ranks(single_all_baseline)

print(f"\n  {'Metric':<12s}  {'Baseline':>10s}  {'Model':>10s}  {'Change':>10s}")
print(f"  {'-'*48}")
for k in K_VALUES:
    for metric_name in [f'mrr@{k}', f'recall@{k}', f'ndcg@{k}']:
        b = single_metrics_baseline[metric_name]
        m = single_metrics_model[metric_name]
        pct = ((m - b) / b * 100) if b > 0 else 0
        print(f"  {metric_name:<12s}  {b:>10.4f}  {m:>10.4f}  {pct:>+9.1f}%")

b = single_metrics_baseline['mean_rank']
m = single_metrics_model['mean_rank']
pct = ((b - m) / b * 100) if b > 0 else 0
print(f"  {'mean_rank':<12s}  {b:>10.1f}  {m:>10.1f}  {pct:>+9.1f}%")

# Per-modality breakdown
print("\n--- Single-Query Per-Modality ---")
single_per_mod_metrics = {}

for mod_name in MODALITY_NAMES:
    m_metrics = compute_metrics_from_ranks(single_results_model[mod_name])
    b_metrics = compute_metrics_from_ranks(single_results_baseline[mod_name])
    single_per_mod_metrics[mod_name] = {'model': m_metrics, 'baseline': b_metrics}
    
    imp_mrr = ((m_metrics['mrr@10'] - b_metrics['mrr@10']) / b_metrics['mrr@10'] * 100) if b_metrics['mrr@10'] > 0 else 0
    imp_r20 = ((m_metrics['recall@20'] - b_metrics['recall@20']) / b_metrics['recall@20'] * 100) if b_metrics['recall@20'] > 0 else 0
    
    print(f"\n  {mod_name.upper()} queries ({len(single_results_model[mod_name])}):")
    print(f"    MRR@10:    {b_metrics['mrr@10']:.4f} → {m_metrics['mrr@10']:.4f}  ({imp_mrr:+.1f}%)")
    print(f"    Recall@20: {b_metrics['recall@20']:.4f} → {m_metrics['recall@20']:.4f}  ({imp_r20:+.1f}%)")
    print(f"    Mean Rank: {b_metrics['mean_rank']:.1f} → {m_metrics['mean_rank']:.1f}")


# ==================== EVALUATION B: MIXED MULTI-VIDEO QUERIES ====================

print("\n" + "="*70)
print("EVALUATION B: MIXED MULTI-VIDEO QUERIES")
print("="*70)
print(f"Sampling {NUM_MIXED_TRIPLETS} random triplets of {MIXED_QUERY_COUNT} test videos each")
print("Query = average embedding of 3 paraphrased captions")
print("Success = all 3 target videos found in top-K")

np.random.seed(MIXED_RANDOM_SEED)

# Sample triplets
test_vids_for_mixing = [idx_to_vid[i] for i in test_indices]
triplets = []
for _ in range(NUM_MIXED_TRIPLETS):
    chosen = np.random.choice(len(test_vids_for_mixing), size=MIXED_QUERY_COUNT, replace=False)
    triplets.append([test_vids_for_mixing[i] for i in chosen])

print(f"  ✓ Generated {len(triplets)} triplets")

# Evaluate mixed queries
mixed_results_model = {m: {'all_target_ranks': [], 'all_set_found': {k: [] for k in K_VALUES}} for m in MODALITY_NAMES}
mixed_results_baseline = {m: {'all_target_ranks': [], 'all_set_found': {k: [] for k in K_VALUES}} for m in MODALITY_NAMES}
mixed_per_query = []

for triplet_idx, triplet_vids in enumerate(tqdm(triplets, desc="Mixed-query eval")):
    triplet_indices = [vid_to_idx[v] for v in triplet_vids]
    
    for mod_idx, mod in enumerate(MODALITIES):
        mod_name = MODALITY_NAMES[mod_idx]
        
        # Build mixed query: encode each video's caption separately, then average
        query_embs = []
        for vid in triplet_vids:
            if paraphrased_captions and vid in paraphrased_captions:
                query_text = paraphrased_captions[vid].get(mod, "")
            else:
                query_text = ""
            if not query_text:
                query_text = valid_videos[vid].get(mod, "")
            if not query_text:
                continue
            
            tokens = clip.tokenize([query_text], truncate=True).to(device)
            with torch.no_grad():
                emb = clip_model.encode_text(tokens)
                emb = F.normalize(emb, p=2, dim=-1).float()
                query_embs.append(emb.squeeze(0))
        
        if len(query_embs) < MIXED_QUERY_COUNT:
            continue
        
        # Average embeddings
        mixed_emb = torch.stack(query_embs).mean(dim=0)
        mixed_emb = F.normalize(mixed_emb.unsqueeze(0), p=2, dim=-1).squeeze(0)
        
        # Model prediction
        weights = predict_weights(mixed_emb, mod_idx)
        scores_model = compute_weighted_scores(mixed_emb, weights)
        
        # Baseline
        uniform_w = torch.full((NUM_MODALITIES,), baseline_weight, device=device)
        scores_baseline = compute_weighted_scores(mixed_emb, uniform_w)
        
        # Rank each target video
        ranked_model = torch.argsort(scores_model, descending=True)
        ranked_baseline = torch.argsort(scores_baseline, descending=True)
        
        target_ranks_model = []
        target_ranks_baseline = []
        
        for t_idx in triplet_indices:
            r_m = (ranked_model == t_idx).nonzero(as_tuple=True)[0].item() + 1
            r_b = (ranked_baseline == t_idx).nonzero(as_tuple=True)[0].item() + 1
            target_ranks_model.append(r_m)
            target_ranks_baseline.append(r_b)
        
        mixed_results_model[mod_name]['all_target_ranks'].extend(target_ranks_model)
        mixed_results_baseline[mod_name]['all_target_ranks'].extend(target_ranks_baseline)
        
        # Full-set recall: ALL targets in top-K?
        for k in K_VALUES:
            all_found_m = all(r <= k for r in target_ranks_model)
            all_found_b = all(r <= k for r in target_ranks_baseline)
            mixed_results_model[mod_name]['all_set_found'][k].append(1.0 if all_found_m else 0.0)
            mixed_results_baseline[mod_name]['all_set_found'][k].append(1.0 if all_found_b else 0.0)
        
        mixed_per_query.append({
            'triplet_idx': triplet_idx,
            'triplet_videos': triplet_vids,
            'query_modality': mod_name,
            'model_target_ranks': target_ranks_model,
            'baseline_target_ranks': target_ranks_baseline,
            'predicted_weights': weights.cpu().tolist(),
            'model_mean_target_rank': float(np.mean(target_ranks_model)),
            'baseline_mean_target_rank': float(np.mean(target_ranks_baseline))
        })

# Aggregate mixed-query results
print("\n--- Mixed-Query Aggregate Results ---")

mixed_aggregate = {'model': {}, 'baseline': {}}

# Pool all target ranks across all modalities
all_mixed_ranks_model = []
all_mixed_ranks_baseline = []
all_set_found_model = {k: [] for k in K_VALUES}
all_set_found_baseline = {k: [] for k in K_VALUES}

for mod_name in MODALITY_NAMES:
    all_mixed_ranks_model.extend(mixed_results_model[mod_name]['all_target_ranks'])
    all_mixed_ranks_baseline.extend(mixed_results_baseline[mod_name]['all_target_ranks'])
    for k in K_VALUES:
        all_set_found_model[k].extend(mixed_results_model[mod_name]['all_set_found'][k])
        all_set_found_baseline[k].extend(mixed_results_baseline[mod_name]['all_set_found'][k])

mixed_metrics_model = compute_metrics_from_ranks(all_mixed_ranks_model)
mixed_metrics_baseline = compute_metrics_from_ranks(all_mixed_ranks_baseline)

# Add full-set recall
for k in K_VALUES:
    mixed_metrics_model[f'full_set_recall@{k}'] = float(np.mean(all_set_found_model[k]))
    mixed_metrics_baseline[f'full_set_recall@{k}'] = float(np.mean(all_set_found_baseline[k]))

print(f"\n  {'Metric':<20s}  {'Baseline':>10s}  {'Model':>10s}  {'Change':>10s}")
print(f"  {'-'*56}")

for k in K_VALUES:
    for metric_name in [f'mrr@{k}', f'recall@{k}', f'ndcg@{k}', f'full_set_recall@{k}']:
        b = mixed_metrics_baseline[metric_name]
        m = mixed_metrics_model[metric_name]
        pct = ((m - b) / b * 100) if b > 0 else float('inf')
        pct_str = f"{pct:+.1f}%" if abs(pct) < 10000 else "N/A"
        print(f"  {metric_name:<20s}  {b:>10.4f}  {m:>10.4f}  {pct_str:>10s}")

b = mixed_metrics_baseline['mean_rank']
m = mixed_metrics_model['mean_rank']
pct = ((b - m) / b * 100) if b > 0 else 0
print(f"  {'mean_rank':<20s}  {b:>10.1f}  {m:>10.1f}  {pct:>+9.1f}%")

# Per-modality mixed results
print("\n--- Mixed-Query Per-Modality ---")
mixed_per_mod_metrics = {}

for mod_name in MODALITY_NAMES:
    m_ranks = mixed_results_model[mod_name]['all_target_ranks']
    b_ranks = mixed_results_baseline[mod_name]['all_target_ranks']
    
    if not m_ranks:
        continue
    
    m_metrics = compute_metrics_from_ranks(m_ranks)
    b_metrics = compute_metrics_from_ranks(b_ranks)
    
    # Add full-set recall
    for k in K_VALUES:
        m_metrics[f'full_set_recall@{k}'] = float(np.mean(mixed_results_model[mod_name]['all_set_found'][k]))
        b_metrics[f'full_set_recall@{k}'] = float(np.mean(mixed_results_baseline[mod_name]['all_set_found'][k]))
    
    mixed_per_mod_metrics[mod_name] = {'model': m_metrics, 'baseline': b_metrics}
    
    imp_mrr = ((m_metrics['mrr@10'] - b_metrics['mrr@10']) / b_metrics['mrr@10'] * 100) if b_metrics['mrr@10'] > 0 else 0
    imp_fsr = ((m_metrics['full_set_recall@20'] - b_metrics['full_set_recall@20']) / b_metrics['full_set_recall@20'] * 100) if b_metrics['full_set_recall@20'] > 0 else float('inf')
    imp_fsr_str = f"{imp_fsr:+.1f}%" if abs(imp_fsr) < 10000 else "N/A"
    
    print(f"\n  {mod_name.upper()} mixed queries:")
    print(f"    MRR@10:           {b_metrics['mrr@10']:.4f} → {m_metrics['mrr@10']:.4f}  ({imp_mrr:+.1f}%)")
    print(f"    Full-set R@20:    {b_metrics['full_set_recall@20']:.4f} → {m_metrics['full_set_recall@20']:.4f}  ({imp_fsr_str})")
    print(f"    Mean Target Rank: {b_metrics['mean_rank']:.1f} → {m_metrics['mean_rank']:.1f}")


# ==================== OVERALL SUMMARY ====================

print("\n" + "="*70)
print("OVERALL SUMMARY")
print("="*70)

print("\n  SINGLE-QUERY:")
for metric in ['mrr@10', 'recall@20', 'mean_rank']:
    b = single_metrics_baseline[metric]
    m = single_metrics_model[metric]
    if metric == 'mean_rank':
        pct = ((b - m) / b * 100) if b > 0 else 0
    else:
        pct = ((m - b) / b * 100) if b > 0 else 0
    print(f"    {metric:<12s}: {b:.4f} → {m:.4f}  ({pct:+.1f}%)")

print("\n  MIXED-QUERY (3-video):")
for metric in ['mrr@10', 'recall@20', 'full_set_recall@20', 'mean_rank']:
    b = mixed_metrics_baseline[metric]
    m = mixed_metrics_model[metric]
    if metric == 'mean_rank':
        pct = ((b - m) / b * 100) if b > 0 else 0
    else:
        pct = ((m - b) / b * 100) if b > 0 else 0
    pct_str = f"{pct:+.1f}%" if abs(pct) < 10000 else "N/A"
    print(f"    {metric:<20s}: {b:.4f} → {m:.4f}  ({pct_str})")


# ==================== SAVE RESULTS ====================

print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

results = {
    'metadata': {
        'evaluation_date': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'modalities': MODALITY_NAMES,
        'num_test_videos': len(test_indices),
        'num_db_videos': num_videos,
        'query_source': 'paraphrased' if paraphrased_captions else 'original',
        'mixed_triplets': NUM_MIXED_TRIPLETS,
        'mixed_query_size': MIXED_QUERY_COUNT,
        'k_values': K_VALUES,
        'model_temperature': model.temperature
    },
    'single_query': {
        'aggregate': {
            'model': single_metrics_model,
            'baseline': single_metrics_baseline,
            'improvements': {
                metric: {
                    'baseline': single_metrics_baseline[metric],
                    'model': single_metrics_model[metric],
                    'pct_change': float(
                        ((single_metrics_baseline[metric] - single_metrics_model[metric]) / single_metrics_baseline[metric] * 100)
                        if metric == 'mean_rank' else
                        ((single_metrics_model[metric] - single_metrics_baseline[metric]) / single_metrics_baseline[metric] * 100)
                    ) if single_metrics_baseline[metric] > 0 else 0
                }
                for metric in list(single_metrics_baseline.keys())
            }
        },
        'per_modality': single_per_mod_metrics,
        'per_query_details': single_per_query
    },
    'mixed_query': {
        'aggregate': {
            'model': mixed_metrics_model,
            'baseline': mixed_metrics_baseline,
            'improvements': {
                metric: {
                    'baseline': mixed_metrics_baseline.get(metric, 0),
                    'model': mixed_metrics_model.get(metric, 0),
                    'pct_change': float(
                        ((mixed_metrics_baseline[metric] - mixed_metrics_model[metric]) / mixed_metrics_baseline[metric] * 100)
                        if metric == 'mean_rank' else
                        ((mixed_metrics_model[metric] - mixed_metrics_baseline[metric]) / mixed_metrics_baseline[metric] * 100)
                    ) if mixed_metrics_baseline.get(metric, 0) > 0 else 0
                }
                for metric in list(mixed_metrics_baseline.keys())
            }
        },
        'per_modality': mixed_per_mod_metrics,
        'per_query_details': mixed_per_query
    }
}

with open(OUTPUT_PATH, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Results saved to {OUTPUT_PATH}")


# ==================== GENERATE VISUALIZATIONS ====================

print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

PLOT_DIR = 'queries/plots'
os.makedirs(PLOT_DIR, exist_ok=True)

# Color palette
C_MODEL = '#2196F3'       # blue
C_BASELINE = '#9E9E9E'    # grey
C_VIDEO = '#FF5722'       # deep orange
C_IMAGE = '#4CAF50'       # green
C_TEXT = '#9C27B0'         # purple
C_IMPROVE = '#43A047'     # improvement green
C_BG = '#FAFAFA'
MOD_COLORS = {'video': C_VIDEO, 'image': C_IMAGE, 'text': C_TEXT}

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.facecolor': 'white',
    'axes.facecolor': C_BG,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})


def annotate_bar(ax, bar, value, fmt='.3f', offset=3):
    """Put a value label on top of a bar."""
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset * 0.002,
            f'{value:{fmt}}', ha='center', va='bottom', fontsize=8, fontweight='bold')


def add_pct_badge(ax, x, y, pct, fontsize=8):
    """Add a percentage improvement badge."""
    color = C_IMPROVE if pct > 0 else '#E53935'
    sign = '+' if pct > 0 else ''
    ax.annotate(f'{sign}{pct:.1f}%', xy=(x, y), fontsize=fontsize,
                fontweight='bold', color='white', ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=color, edgecolor='none', alpha=0.9))


# ---------------------------------------------------------------
#  PLOT 1: Single-Query – All Metrics Comparison
# ---------------------------------------------------------------
print("  📊 Plot 1: Single-query metrics comparison...")

metrics_to_plot = []
for k in K_VALUES:
    for mn in ['mrr', 'recall', 'ndcg']:
        metrics_to_plot.append(f'{mn}@{k}')

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(metrics_to_plot))
w = 0.35

vals_b = [single_metrics_baseline[m] for m in metrics_to_plot]
vals_m = [single_metrics_model[m] for m in metrics_to_plot]

bars_b = ax.bar(x - w/2, vals_b, w, label='Baseline (uniform)', color=C_BASELINE, edgecolor='white', linewidth=0.5)
bars_m = ax.bar(x + w/2, vals_m, w, label='Model (learned)', color=C_MODEL, edgecolor='white', linewidth=0.5)

for i, (bb, bm) in enumerate(zip(bars_b, bars_m)):
    annotate_bar(ax, bm, vals_m[i])
    pct = ((vals_m[i] - vals_b[i]) / vals_b[i] * 100) if vals_b[i] > 0 else 0
    add_pct_badge(ax, x[i] + w/2, vals_m[i] + 0.04, pct)

ax.set_xticks(x)
ax.set_xticklabels([m.upper() for m in metrics_to_plot], rotation=30, ha='right')
ax.set_ylabel('Score')
ax.set_title('📈 Single-Query Retrieval: Baseline vs Model', fontsize=16, fontweight='bold')
ax.legend(loc='lower right', framealpha=0.9)
ax.set_ylim(0, 1.15)
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, '1_single_query_metrics.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------
#  PLOT 2: Mixed-Query – All Metrics Comparison
# ---------------------------------------------------------------
print("  📊 Plot 2: Mixed-query metrics comparison...")

mixed_metrics_to_plot = []
for k in K_VALUES:
    for mn in ['mrr', 'recall', 'ndcg', 'full_set_recall']:
        mixed_metrics_to_plot.append(f'{mn}@{k}')

fig, ax = plt.subplots(figsize=(16, 6))
x = np.arange(len(mixed_metrics_to_plot))
w = 0.35

vals_b = [mixed_metrics_baseline.get(m, 0) for m in mixed_metrics_to_plot]
vals_m = [mixed_metrics_model.get(m, 0) for m in mixed_metrics_to_plot]

bars_b = ax.bar(x - w/2, vals_b, w, label='Baseline (uniform)', color=C_BASELINE, edgecolor='white', linewidth=0.5)
bars_m = ax.bar(x + w/2, vals_m, w, label='Model (learned)', color=C_MODEL, edgecolor='white', linewidth=0.5)

for i, (bb, bm) in enumerate(zip(bars_b, bars_m)):
    annotate_bar(ax, bm, vals_m[i])
    pct = ((vals_m[i] - vals_b[i]) / vals_b[i] * 100) if vals_b[i] > 0 else 0
    add_pct_badge(ax, x[i] + w/2, max(vals_m[i], vals_b[i]) + 0.04, pct)

ax.set_xticks(x)
ax.set_xticklabels([m.upper().replace('FULL_SET_', 'FULL-SET\n') for m in mixed_metrics_to_plot], rotation=30, ha='right')
ax.set_ylabel('Score')
ax.set_title('📈 Mixed Multi-Video Query Retrieval: Baseline vs Model', fontsize=16, fontweight='bold')
ax.legend(loc='upper left', framealpha=0.9)
ax.set_ylim(0, max(max(vals_m), max(vals_b)) * 1.25 + 0.05)
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, '2_mixed_query_metrics.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------
#  PLOT 3: Per-Modality Breakdown – Single Query
# ---------------------------------------------------------------
print("  📊 Plot 3: Per-modality single-query breakdown...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
key_metrics = ['mrr@10', 'recall@10', 'recall@20', 'ndcg@10']

for ax_idx, mod_name in enumerate(MODALITY_NAMES):
    ax = axes[ax_idx]
    if mod_name not in single_per_mod_metrics:
        continue
    
    m_data = single_per_mod_metrics[mod_name]['model']
    b_data = single_per_mod_metrics[mod_name]['baseline']
    
    x = np.arange(len(key_metrics))
    w = 0.35
    
    vals_b = [b_data[m] for m in key_metrics]
    vals_m = [m_data[m] for m in key_metrics]
    
    ax.bar(x - w/2, vals_b, w, label='Baseline', color=C_BASELINE, edgecolor='white')
    bars = ax.bar(x + w/2, vals_m, w, label='Model', color=MOD_COLORS[mod_name], edgecolor='white')
    
    for i, bar in enumerate(bars):
        pct = ((vals_m[i] - vals_b[i]) / vals_b[i] * 100) if vals_b[i] > 0 else 0
        add_pct_badge(ax, x[i] + w/2, vals_m[i] + 0.03, pct, fontsize=7)
    
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in key_metrics], rotation=20, ha='right')
    emoji = {'video': '🎬', 'image': '🖼️', 'text': '📝'}[mod_name]
    ax.set_title(f'{emoji} {mod_name.upper()} Queries', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.15)
    if ax_idx == 0:
        ax.set_ylabel('Score')
        ax.legend(fontsize=9)

fig.suptitle('Per-Modality Single-Query Performance', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, '3_per_modality_single.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------
#  PLOT 4: Per-Modality Breakdown – Mixed Query
# ---------------------------------------------------------------
print("  📊 Plot 4: Per-modality mixed-query breakdown...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
mixed_key_metrics = ['mrr@10', 'recall@20', 'full_set_recall@20', 'ndcg@10']

for ax_idx, mod_name in enumerate(MODALITY_NAMES):
    ax = axes[ax_idx]
    if mod_name not in mixed_per_mod_metrics:
        continue
    
    m_data = mixed_per_mod_metrics[mod_name]['model']
    b_data = mixed_per_mod_metrics[mod_name]['baseline']
    
    x = np.arange(len(mixed_key_metrics))
    w = 0.35
    
    vals_b = [b_data.get(m, 0) for m in mixed_key_metrics]
    vals_m = [m_data.get(m, 0) for m in mixed_key_metrics]
    
    ax.bar(x - w/2, vals_b, w, label='Baseline', color=C_BASELINE, edgecolor='white')
    bars = ax.bar(x + w/2, vals_m, w, label='Model', color=MOD_COLORS[mod_name], edgecolor='white')
    
    for i, bar in enumerate(bars):
        pct = ((vals_m[i] - vals_b[i]) / vals_b[i] * 100) if vals_b[i] > 0 else 0
        add_pct_badge(ax, x[i] + w/2, max(vals_m[i], vals_b[i]) + 0.03, pct, fontsize=7)
    
    ax.set_xticks(x)
    labels = [m.upper().replace('FULL_SET_', 'FS-') for m in mixed_key_metrics]
    ax.set_xticklabels(labels, rotation=20, ha='right')
    emoji = {'video': '🎬', 'image': '🖼️', 'text': '📝'}[mod_name]
    ax.set_title(f'{emoji} {mod_name.upper()} Queries', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(max(vals_m + vals_b), 0.5) * 1.3 + 0.05)
    if ax_idx == 0:
        ax.set_ylabel('Score')
        ax.legend(fontsize=9)

fig.suptitle('Per-Modality Mixed Multi-Video Query Performance', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, '4_per_modality_mixed.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------
#  PLOT 5: Predicted Weight Distribution Heatmap
# ---------------------------------------------------------------
print("  📊 Plot 5: Predicted weight distribution...")

# Collect predicted weights per query modality
weight_by_mod = defaultdict(list)
for entry in single_per_query:
    weight_by_mod[entry['query_modality']].append(entry['predicted_weights'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={'width_ratios': [2, 1.2]})

# Left: Heatmap of mean weights
ax = axes[0]
weight_matrix = np.zeros((3, 3))
for i, mod_name in enumerate(MODALITY_NAMES):
    if mod_name in weight_by_mod:
        mean_w = np.mean(weight_by_mod[mod_name], axis=0)
        weight_matrix[i] = mean_w

im = ax.imshow(weight_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(3))
ax.set_xticklabels([f'{m.upper()}\nweight' for m in MODALITY_NAMES])
ax.set_yticks(range(3))
emojis = {'video': '🎬', 'image': '🖼️', 'text': '📝'}
ax.set_yticklabels([f'{emojis[m]} {m.upper()} query' for m in MODALITY_NAMES])
ax.set_title('Mean Predicted Modality Weights', fontsize=14, fontweight='bold')

for i in range(3):
    for j in range(3):
        val = weight_matrix[i, j]
        color = 'white' if val > 0.5 else 'black'
        ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=14, fontweight='bold', color=color)

plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Weight')

# Right: Stacked bar showing weight proportions
ax2 = axes[1]
bottom = np.zeros(3)
for j, target_mod in enumerate(MODALITY_NAMES):
    vals = weight_matrix[:, j]
    ax2.barh(range(3), vals, left=bottom, color=MOD_COLORS[target_mod], 
             edgecolor='white', linewidth=0.5, label=f'{target_mod} wt')
    for i in range(3):
        if vals[i] > 0.05:
            ax2.text(bottom[i] + vals[i]/2, i, f'{vals[i]:.2f}', 
                     ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    bottom += vals

ax2.set_yticks(range(3))
ax2.set_yticklabels([f'{m.upper()} query' for m in MODALITY_NAMES])
ax2.set_xlabel('Weight Proportion')
ax2.set_title('Weight Composition', fontsize=14, fontweight='bold')
ax2.legend(loc='lower right', fontsize=8)
ax2.set_xlim(0, 1.0)

fig.suptitle('🧠 What the Model Learned: Modality Weight Allocation', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, '5_weight_distribution.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------
#  PLOT 6: Rank Distribution Histograms
# ---------------------------------------------------------------
print("  📊 Plot 6: Rank distributions...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Single-query ranks
ax = axes[0, 0]
max_rank_plot = 50
model_ranks_clipped = [min(r, max_rank_plot) for r in single_all_model]
baseline_ranks_clipped = [min(r, max_rank_plot) for r in single_all_baseline]
bins = np.arange(0.5, max_rank_plot + 1.5, 1)
ax.hist(baseline_ranks_clipped, bins=bins, alpha=0.5, color=C_BASELINE, label='Baseline', edgecolor='white')
ax.hist(model_ranks_clipped, bins=bins, alpha=0.7, color=C_MODEL, label='Model', edgecolor='white')
ax.set_xlabel('Rank (capped at 50)')
ax.set_ylabel('Count')
ax.set_title('📊 Single-Query Rank Distribution', fontweight='bold')
ax.legend()
ax.axvline(x=np.mean(single_all_model), color=C_MODEL, linestyle='--', linewidth=2, label=f'Model mean={np.mean(single_all_model):.1f}')
ax.axvline(x=np.mean(single_all_baseline), color=C_BASELINE, linestyle='--', linewidth=2, label=f'Baseline mean={np.mean(single_all_baseline):.1f}')
ax.legend()

# Single-query CDF
ax = axes[0, 1]
sorted_model = np.sort(single_all_model)
sorted_baseline = np.sort(single_all_baseline)
cdf_y = np.arange(1, len(sorted_model) + 1) / len(sorted_model)
ax.plot(sorted_model, cdf_y, color=C_MODEL, linewidth=2, label='Model')
cdf_y_b = np.arange(1, len(sorted_baseline) + 1) / len(sorted_baseline)
ax.plot(sorted_baseline, cdf_y_b, color=C_BASELINE, linewidth=2, label='Baseline')
ax.set_xlabel('Rank')
ax.set_ylabel('Cumulative Proportion')
ax.set_title('📈 Single-Query Rank CDF', fontweight='bold')
ax.set_xlim(0, 50)
ax.legend()
for k in K_VALUES:
    ax.axvline(x=k, color='#EF9A9A', linestyle=':', alpha=0.5)
    ax.text(k+0.5, 0.02, f'K={k}', fontsize=8, color='#E53935')

# Mixed-query ranks
all_mixed_model_flat = []
all_mixed_baseline_flat = []
for mod_name in MODALITY_NAMES:
    all_mixed_model_flat.extend(mixed_results_model[mod_name]['all_target_ranks'])
    all_mixed_baseline_flat.extend(mixed_results_baseline[mod_name]['all_target_ranks'])

ax = axes[1, 0]
max_rank_mixed = 100
model_mixed_clipped = [min(r, max_rank_mixed) for r in all_mixed_model_flat]
baseline_mixed_clipped = [min(r, max_rank_mixed) for r in all_mixed_baseline_flat]
bins = np.arange(0.5, max_rank_mixed + 1.5, 2)
ax.hist(baseline_mixed_clipped, bins=bins, alpha=0.5, color=C_BASELINE, label='Baseline', edgecolor='white')
ax.hist(model_mixed_clipped, bins=bins, alpha=0.7, color=C_MODEL, label='Model', edgecolor='white')
ax.set_xlabel('Target Rank (capped at 100)')
ax.set_ylabel('Count')
ax.set_title('📊 Mixed-Query Target Rank Distribution', fontweight='bold')
ax.legend()

# Mixed-query CDF
ax = axes[1, 1]
sorted_mm = np.sort(all_mixed_model_flat)
sorted_mb = np.sort(all_mixed_baseline_flat)
cdf_y_mm = np.arange(1, len(sorted_mm) + 1) / len(sorted_mm)
cdf_y_mb = np.arange(1, len(sorted_mb) + 1) / len(sorted_mb)
ax.plot(sorted_mm, cdf_y_mm, color=C_MODEL, linewidth=2, label='Model')
ax.plot(sorted_mb, cdf_y_mb, color=C_BASELINE, linewidth=2, label='Baseline')
ax.set_xlabel('Target Rank')
ax.set_ylabel('Cumulative Proportion')
ax.set_title('📈 Mixed-Query Rank CDF', fontweight='bold')
ax.set_xlim(0, 200)
ax.legend()
for k in K_VALUES:
    ax.axvline(x=k, color='#EF9A9A', linestyle=':', alpha=0.5)
    ax.text(k+1, 0.02, f'K={k}', fontsize=8, color='#E53935')

fig.suptitle('Rank Distributions: Model vs Baseline', fontsize=16, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, '6_rank_distributions.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------
#  PLOT 7: Mean Rank Comparison (bar chart)
# ---------------------------------------------------------------
print("  📊 Plot 7: Mean rank comparison...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Single-query mean rank per modality
ax = axes[0]
mods = MODALITY_NAMES
x = np.arange(len(mods))
w = 0.35
mr_b = [single_per_mod_metrics[m]['baseline']['mean_rank'] for m in mods]
mr_m = [single_per_mod_metrics[m]['model']['mean_rank'] for m in mods]

bars_b = ax.bar(x - w/2, mr_b, w, color=C_BASELINE, label='Baseline', edgecolor='white')
bars_m = ax.bar(x + w/2, mr_m, w, color=[MOD_COLORS[m] for m in mods], label='Model', edgecolor='white')

for i in range(len(mods)):
    ax.text(x[i] - w/2, mr_b[i] + 0.3, f'{mr_b[i]:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.text(x[i] + w/2, mr_m[i] + 0.3, f'{mr_m[i]:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color=MOD_COLORS[mods[i]])
    pct = ((mr_b[i] - mr_m[i]) / mr_b[i] * 100) if mr_b[i] > 0 else 0
    add_pct_badge(ax, x[i], max(mr_b[i], mr_m[i]) * 1.15, pct, fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels([m.upper() for m in mods])
ax.set_ylabel('Mean Rank (lower is better)')
ax.set_title('🎯 Single-Query Mean Rank', fontweight='bold')
ax.legend()

# Mixed-query mean rank per modality
ax = axes[1]
mr_b = [mixed_per_mod_metrics[m]['baseline']['mean_rank'] if m in mixed_per_mod_metrics else 0 for m in mods]
mr_m = [mixed_per_mod_metrics[m]['model']['mean_rank'] if m in mixed_per_mod_metrics else 0 for m in mods]

bars_b = ax.bar(x - w/2, mr_b, w, color=C_BASELINE, label='Baseline', edgecolor='white')
bars_m = ax.bar(x + w/2, mr_m, w, color=[MOD_COLORS[m] for m in mods], label='Model', edgecolor='white')

for i in range(len(mods)):
    ax.text(x[i] - w/2, mr_b[i] + 1, f'{mr_b[i]:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.text(x[i] + w/2, mr_m[i] + 1, f'{mr_m[i]:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color=MOD_COLORS[mods[i]])
    pct = ((mr_b[i] - mr_m[i]) / mr_b[i] * 100) if mr_b[i] > 0 else 0
    add_pct_badge(ax, x[i], max(mr_b[i], mr_m[i]) * 1.12, pct, fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels([m.upper() for m in mods])
ax.set_ylabel('Mean Target Rank (lower is better)')
ax.set_title('🎯 Mixed-Query Mean Target Rank', fontweight='bold')
ax.legend()

fig.suptitle('Mean Rank: Lower = Better Retrieval', fontsize=16, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, '7_mean_rank_comparison.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------
#  PLOT 8: Training Curves (from training results)
# ---------------------------------------------------------------
print("  📊 Plot 8: Training curves...")

try:
    train_hist = training_results.get('training_history', [])
    if train_hist:
        epochs = [e['epoch'] for e in train_hist]
        train_loss = [e['train_loss'] for e in train_hist]
        val_mrr = [e['val_mrr@10'] for e in train_hist]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        ax = axes[0]
        ax.plot(epochs, train_loss, color='#E53935', linewidth=2, marker='o', markersize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Training Loss (InfoNCE)')
        ax.set_title('📉 Training Loss Curve', fontweight='bold')
        ax.fill_between(epochs, train_loss, alpha=0.1, color='#E53935')
        
        ax = axes[1]
        ax.plot(epochs, val_mrr, color=C_MODEL, linewidth=2, marker='o', markersize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation MRR@10')
        ax.set_title('📈 Validation MRR@10 Curve', fontweight='bold')
        ax.fill_between(epochs, val_mrr, alpha=0.1, color=C_MODEL)
        
        best_epoch = training_results.get('best_epoch', 0)
        if best_epoch > 0 and best_epoch <= len(val_mrr):
            ax.axvline(x=best_epoch, color=C_IMPROVE, linestyle='--', linewidth=2)
            ax.annotate(f'Best: epoch {best_epoch}', xy=(best_epoch, val_mrr[best_epoch-1]),
                        xytext=(best_epoch + 3, val_mrr[best_epoch-1] - 0.05),
                        arrowprops=dict(arrowstyle='->', color=C_IMPROVE),
                        fontsize=10, fontweight='bold', color=C_IMPROVE)
        
        fig.suptitle('Training Progress', fontsize=16, fontweight='bold')
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, '8_training_curves.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        print("    ⚠ No training history found, skipping")
except Exception as e:
    print(f"    ⚠ Could not plot training curves: {e}")

# ---------------------------------------------------------------
#  PLOT 9: Summary Dashboard
# ---------------------------------------------------------------
print("  📊 Plot 9: Summary dashboard...")

fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(3, 4, hspace=0.4, wspace=0.35)

# Top row: Big number cards
card_data = [
    ('Single MRR@10', single_metrics_baseline['mrr@10'], single_metrics_model['mrr@10'], '🎯'),
    ('Single R@20', single_metrics_baseline['recall@20'], single_metrics_model['recall@20'], '🔍'),
    ('Mixed MRR@10', mixed_metrics_baseline['mrr@10'], mixed_metrics_model['mrr@10'], '🔀'),
    ('Mixed FS-R@20', mixed_metrics_baseline.get('full_set_recall@20', 0), mixed_metrics_model.get('full_set_recall@20', 0), '🏆'),
]

for i, (label, bval, mval, emoji) in enumerate(card_data):
    ax = fig.add_subplot(gs[0, i])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    pct = ((mval - bval) / bval * 100) if bval > 0 else 0
    
    # Background card
    rect = FancyBboxPatch((0.05, 0.05), 0.9, 0.9, boxstyle="round,pad=0.05",
                           facecolor='white', edgecolor=C_MODEL, linewidth=2)
    ax.add_patch(rect)
    
    ax.text(0.5, 0.85, f'{emoji} {label}', ha='center', va='center', fontsize=11, fontweight='bold', color='#333')
    ax.text(0.5, 0.55, f'{mval:.4f}', ha='center', va='center', fontsize=24, fontweight='bold', color=C_MODEL)
    ax.text(0.5, 0.35, f'was {bval:.4f}', ha='center', va='center', fontsize=10, color='#999')
    
    pct_color = C_IMPROVE if pct > 0 else '#E53935'
    sign = '+' if pct > 0 else ''
    ax.text(0.5, 0.15, f'{sign}{pct:.1f}%', ha='center', va='center', fontsize=14, fontweight='bold', color=pct_color,
            bbox=dict(boxstyle='round,pad=0.3', facecolor=pct_color, edgecolor='none', alpha=0.15))

# Middle row: Weight heatmap + mean rank bars
ax = fig.add_subplot(gs[1, 0:2])
im = ax.imshow(weight_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(3))
ax.set_xticklabels([f'{m.upper()} wt' for m in MODALITY_NAMES])
ax.set_yticks(range(3))
ax.set_yticklabels([f'{emojis[m]} {m.upper()} query' for m in MODALITY_NAMES])
ax.set_title('🧠 Learned Weight Matrix', fontweight='bold')
for i in range(3):
    for j in range(3):
        val = weight_matrix[i, j]
        color = 'white' if val > 0.5 else 'black'
        ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=12, fontweight='bold', color=color)

ax = fig.add_subplot(gs[1, 2:4])
categories = ['Single\nOverall', 'Mixed\nOverall']
for i, mod_name in enumerate(MODALITY_NAMES):
    categories.append(f'Single\n{mod_name.upper()}')
for i, mod_name in enumerate(MODALITY_NAMES):
    categories.append(f'Mixed\n{mod_name.upper()}')

mean_ranks_b = [single_metrics_baseline['mean_rank'], mixed_metrics_baseline['mean_rank']]
mean_ranks_m = [single_metrics_model['mean_rank'], mixed_metrics_model['mean_rank']]
for mod_name in MODALITY_NAMES:
    mean_ranks_b.append(single_per_mod_metrics[mod_name]['baseline']['mean_rank'])
    mean_ranks_m.append(single_per_mod_metrics[mod_name]['model']['mean_rank'])
for mod_name in MODALITY_NAMES:
    if mod_name in mixed_per_mod_metrics:
        mean_ranks_b.append(mixed_per_mod_metrics[mod_name]['baseline']['mean_rank'])
        mean_ranks_m.append(mixed_per_mod_metrics[mod_name]['model']['mean_rank'])

x = np.arange(len(mean_ranks_b))
w = 0.35
ax.bar(x - w/2, mean_ranks_b, w, color=C_BASELINE, label='Baseline', edgecolor='white')
ax.bar(x + w/2, mean_ranks_m, w, color=C_MODEL, label='Model', edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=8)
ax.set_ylabel('Mean Rank ↓')
ax.set_title('🎯 Mean Rank Comparison (lower = better)', fontweight='bold')
ax.legend(fontsize=8)

# Bottom row: Top improvements table
ax = fig.add_subplot(gs[2, :])
ax.axis('off')

# Compute improvement table
table_rows = []
for label, b_metrics, m_metrics in [
    ('Single-Query', single_metrics_baseline, single_metrics_model),
    ('Mixed-Query', mixed_metrics_baseline, mixed_metrics_model)
]:
    for metric in ['mrr@5', 'mrr@10', 'mrr@20', 'recall@5', 'recall@10', 'recall@20', 'ndcg@10', 'mean_rank']:
        bv = b_metrics.get(metric, 0)
        mv = m_metrics.get(metric, 0)
        if metric == 'mean_rank':
            pct = ((bv - mv) / bv * 100) if bv > 0 else 0
        else:
            pct = ((mv - bv) / bv * 100) if bv > 0 else 0
        table_rows.append([label, metric.upper(), f'{bv:.4f}', f'{mv:.4f}', f'{pct:+.1f}%'])

# Also add full-set recall for mixed
for metric in ['full_set_recall@5', 'full_set_recall@10', 'full_set_recall@20']:
    bv = mixed_metrics_baseline.get(metric, 0)
    mv = mixed_metrics_model.get(metric, 0)
    pct = ((mv - bv) / bv * 100) if bv > 0 else 0
    table_rows.append(['Mixed-Query', metric.upper().replace('FULL_SET_', 'FS-'), f'{bv:.4f}', f'{mv:.4f}', f'{pct:+.1f}%'])

table = ax.table(cellText=table_rows,
                 colLabels=['Evaluation', 'Metric', 'Baseline', 'Model', 'Improvement'],
                 loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.2)

# Color the improvement column
for row_idx in range(1, len(table_rows) + 1):
    cell = table[row_idx, 4]
    val = table_rows[row_idx - 1][4]
    if val.startswith('+'):
        cell.set_facecolor('#E8F5E9')
    elif val.startswith('-'):
        cell.set_facecolor('#FFEBEE')

# Header styling
for col_idx in range(5):
    table[0, col_idx].set_facecolor(C_MODEL)
    table[0, col_idx].set_text_props(color='white', fontweight='bold')

ax.set_title('📋 Complete Metrics Table', fontweight='bold', fontsize=14, pad=20)

fig.suptitle('🏆 V2 Evaluation Dashboard — Multimodal Graph-RAG', fontsize=18, fontweight='bold', y=0.98)
fig.savefig(os.path.join(PLOT_DIR, '9_summary_dashboard.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------
#  PLOT 10: Weight Violin / Box Plot
# ---------------------------------------------------------------
print("  📊 Plot 10: Weight box plots per modality...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

for ax_idx, mod_name in enumerate(MODALITY_NAMES):
    ax = axes[ax_idx]
    if mod_name not in weight_by_mod:
        continue
    
    weights_arr = np.array(weight_by_mod[mod_name])  # (N, 3)
    
    bp = ax.boxplot([weights_arr[:, j] for j in range(3)],
                    labels=[m.upper() for m in MODALITY_NAMES],
                    patch_artist=True, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=6))
    
    for j, patch in enumerate(bp['boxes']):
        patch.set_facecolor(MOD_COLORS[MODALITY_NAMES[j]])
        patch.set_alpha(0.7)
    
    emoji = emojis[mod_name]
    ax.set_title(f'{emoji} {mod_name.upper()} Query\nWeight Distribution', fontweight='bold')
    ax.set_ylabel('Weight Value' if ax_idx == 0 else '')

fig.suptitle('📦 Weight Distributions by Query Modality', fontsize=16, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, '10_weight_boxplots.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

print(f"\n  ✅ All plots saved to {PLOT_DIR}/")
plot_files = sorted(os.listdir(PLOT_DIR))
for pf in plot_files:
    size_kb = os.path.getsize(os.path.join(PLOT_DIR, pf)) / 1024
    print(f"    📄 {pf} ({size_kb:.0f} KB)")


# ==================== ENHANCED CONSOLE SUMMARY ====================

print("\n" + "="*70)
print("📊 DETAILED RESULTS REPORT")
print("="*70)

print("\n🔹 MODEL CONFIGURATION:")
print(f"   Temperature (τ): {model.temperature:.4f}")
print(f"   Modalities: {', '.join(MODALITY_NAMES)}")
print(f"   Database size: {num_videos} videos")
print(f"   Test set: {len(test_indices)} videos")

print("\n🔹 WEIGHT ALLOCATION (mean predicted weights):")
for mod_name in MODALITY_NAMES:
    if mod_name in weight_by_mod:
        mean_w = np.mean(weight_by_mod[mod_name], axis=0)
        bar = ''.join(['█' * int(w * 30) for w in mean_w])
        parts = []
        for j, m in enumerate(MODALITY_NAMES):
            parts.append(f'{m}={mean_w[j]:.3f}')
        print(f"   {emojis[mod_name]} {mod_name.upper():>5s} query → {' | '.join(parts)}")

print("\n🔹 SINGLE-QUERY PERFORMANCE:")
print(f"   {'':>10s}  {'Baseline':>10s}  {'Model':>10s}  {'Δ':>10s}  {'Visual'}")
print(f"   {'─'*65}")
for metric in ['mrr@5', 'mrr@10', 'mrr@20', 'recall@5', 'recall@10', 'recall@20', 'ndcg@10', 'ndcg@20']:
    b = single_metrics_baseline[metric]
    m = single_metrics_model[metric]
    pct = ((m - b) / b * 100) if b > 0 else 0
    bar_len = int(m * 30)
    bar = '▓' * bar_len + '░' * (30 - bar_len)
    icon = '✅' if pct > 0 else '⚠️'
    print(f"   {icon} {metric:>8s}  {b:>10.4f}  {m:>10.4f}  {pct:>+9.1f}%  {bar}")

b = single_metrics_baseline['mean_rank']
m = single_metrics_model['mean_rank']
pct = ((b - m) / b * 100) if b > 0 else 0
bar_len = max(0, 30 - int(m))
bar = '▓' * bar_len + '░' * (30 - bar_len)
print(f"   {'✅' if pct > 0 else '⚠️'} {'mean_rank':>8s}  {b:>10.1f}  {m:>10.1f}  {pct:>+9.1f}%  {bar}")

print(f"\n🔹 MIXED MULTI-VIDEO QUERY PERFORMANCE:")
print(f"   {'':>18s}  {'Baseline':>10s}  {'Model':>10s}  {'Δ':>10s}  {'Visual'}")
print(f"   {'─'*75}")
for metric in ['mrr@5', 'mrr@10', 'mrr@20', 'recall@5', 'recall@10', 'recall@20', 'ndcg@10', 'ndcg@20',
               'full_set_recall@5', 'full_set_recall@10', 'full_set_recall@20']:
    b = mixed_metrics_baseline.get(metric, 0)
    m = mixed_metrics_model.get(metric, 0)
    pct = ((m - b) / b * 100) if b > 0 else 0
    bar_len = int(m * 30)
    bar = '▓' * bar_len + '░' * (30 - bar_len)
    icon = '✅' if pct > 0 else '⚠️'
    display_name = metric.replace('full_set_recall', 'fs_recall')
    print(f"   {icon} {display_name:>16s}  {b:>10.4f}  {m:>10.4f}  {pct:>+9.1f}%  {bar}")

b = mixed_metrics_baseline['mean_rank']
m = mixed_metrics_model['mean_rank']
pct = ((b - m) / b * 100) if b > 0 else 0
bar_len = max(0, int(30 * (1 - m / max(b, 1))))
bar = '▓' * bar_len + '░' * (30 - bar_len)
print(f"   {'✅' if pct > 0 else '⚠️'} {'mean_rank':>16s}  {b:>10.1f}  {m:>10.1f}  {pct:>+9.1f}%  {bar}")

print(f"\n🔹 PER-MODALITY HIGHLIGHTS:")
for mod_name in MODALITY_NAMES:
    emoji = emojis[mod_name]
    print(f"\n   {emoji} {mod_name.upper()}:")
    
    s_m = single_per_mod_metrics[mod_name]['model']
    s_b = single_per_mod_metrics[mod_name]['baseline']
    m_m = mixed_per_mod_metrics.get(mod_name, {}).get('model', {})
    m_b = mixed_per_mod_metrics.get(mod_name, {}).get('baseline', {})
    
    s_pct = ((s_m['mrr@10'] - s_b['mrr@10']) / s_b['mrr@10'] * 100) if s_b['mrr@10'] > 0 else 0
    print(f"      Single MRR@10: {s_b['mrr@10']:.4f} → {s_m['mrr@10']:.4f}  ({s_pct:+.1f}%)")
    print(f"      Single MeanRank: {s_b['mean_rank']:.1f} → {s_m['mean_rank']:.1f}")
    
    if m_m:
        m_pct = ((m_m['mrr@10'] - m_b['mrr@10']) / m_b['mrr@10'] * 100) if m_b['mrr@10'] > 0 else 0
        fsr = m_m.get('full_set_recall@20', 0)
        fsr_b = m_b.get('full_set_recall@20', 0)
        fsr_pct = ((fsr - fsr_b) / fsr_b * 100) if fsr_b > 0 else 0
        print(f"      Mixed MRR@10:  {m_b['mrr@10']:.4f} → {m_m['mrr@10']:.4f}  ({m_pct:+.1f}%)")
        print(f"      Mixed FS-R@20: {fsr_b:.4f} → {fsr:.4f}  ({fsr_pct:+.1f}%)")
        print(f"      Mixed MeanRank: {m_b['mean_rank']:.1f} → {m_m['mean_rank']:.1f}")
    
    if mod_name in weight_by_mod:
        mean_w = np.mean(weight_by_mod[mod_name], axis=0)
        dominant = MODALITY_NAMES[np.argmax(mean_w)]
        print(f"      Dominant weight: {dominant} ({mean_w[np.argmax(mean_w)]:.3f})")

print(f"\n{'='*70}")
print(f"📁 Plots saved to: {PLOT_DIR}/")
print(f"📁 Results saved to: {OUTPUT_PATH}")
