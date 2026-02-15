"""
Phase 4: Cross-Modal Query-Based Retrieval Evaluation
=====================================================
Evaluates modal weights using cross-modal queries.

Process:
1. For each video, use each caption (modality) as a separate query
2. For each query, compute similarity to ALL 4 caption types (cross-modal)
3. Measure: MRR@K, Recall@K, NDCG@K, Mean Rank
4. Compare: Baseline [0.25,0.25,0.25,0.25] vs Predicted vs Ground-truth

Key insight: Cross-modal queries force weights to specialize.
Example: Audio query should weight audio captions high, image captions low
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import clip
import sys
sys.path.append('.')

# ==================== CONFIGURATION ====================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

K_VALUES = [5, 10, 20]
USE_PARAPHRASED_QUERIES = True  # Set to False to use original captions

# ==================== LOAD DATA ====================

print("\nLoading data...")

# Load test set information from meta-learning script
with open('queries/meta_learning_evaluation_v2.json', 'r') as f:
    meta_results = json.load(f)

# Load ground-truth weights
with open('queries/generated_weights_for_captions.json', 'r') as f:
    weights_data = json.load(f)

# Load captions (original for database, paraphrased for test queries)
try:
    with open('captions/generated_captions.json', 'r') as f:
        captions_data = json.load(f)
    print(f"  ✓ Original captions loaded: {len(captions_data)} videos")
except FileNotFoundError:
    print("❌ Error: Generated captions not found. Run 2_caption_gen.py first!")
    sys.exit(1)

# Try to load paraphrased captions for test queries
paraphrased_captions = None
if USE_PARAPHRASED_QUERIES:
    try:
        with open('captions/paraphrased_captions.json', 'r') as f:
            paraphrased_captions = json.load(f)
        print(f"  ✓ Paraphrased captions loaded: {len(paraphrased_captions)} videos")
        print(f"  ℹ Test queries will use PARAPHRASED captions (harder task)")
    except FileNotFoundError:
        print(f"  ⚠ Paraphrased captions not found. Using ORIGINAL captions for test queries.")
        print(f"    Run: python src/1_5_paraphrase_captions.py")
        paraphrased_captions = None
else:
    print(f"  ℹ Test queries will use ORIGINAL captions")

# Load CLIP early
print("\nLoading CLIP model...")
clip_model, _ = clip.load("ViT-B/32", device=device)
print("✓ CLIP model loaded!")

# ==================== PRE-ENCODE ALL CAPTIONS ====================

print("\nPre-encoding all ORIGINAL captions by modality (database)...")

sorted_videos = sorted(captions_data.keys())
num_total_videos = len(sorted_videos)
print(f"  Total videos: {num_total_videos}")

modalities = ['video_caption', 'image_caption', 'text_caption', 'audio_caption']
caption_embeddings = {}

for modality in modalities:
    print(f"  Encoding {modality}...")
    captions_list = []
    
    for vid in sorted_videos:
        caption = captions_data[vid].get(modality, "")
        if not caption:
            caption = ""
        captions_list.append(caption)
    
    # Encode in batch
    embeddings_list = []
    batch_size = 64
    for i in tqdm(range(0, len(captions_list), batch_size), desc=f"    Batch {modality}", leave=False):
        batch_captions = captions_list[i:i+batch_size]
        tokens = clip.tokenize(batch_captions, truncate=True).to(device)
        with torch.no_grad():
            batch_embs = clip_model.encode_text(tokens)
            batch_embs = F.normalize(batch_embs, p=2, dim=-1)
            embeddings_list.append(batch_embs)
    
    embeddings = torch.cat(embeddings_list, dim=0)
    caption_embeddings[modality] = embeddings.float().to(device)
    print(f"    ✓ Shape: {embeddings.shape}")

print("✓ All database captions pre-encoded!")

# ==================== LOAD MODEL ====================

print("\nLoading trained modal weight predictor...")

class ModalWeightPredictor(torch.nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.fc1 = torch.nn.Linear(embedding_dim, 256)
        self.relu1 = torch.nn.ReLU()
        self.dropout1 = torch.nn.Dropout(0.3)
        
        self.fc2 = torch.nn.Linear(256, 128)
        self.relu2 = torch.nn.ReLU()
        self.dropout2 = torch.nn.Dropout(0.3)
        
        self.fc3 = torch.nn.Linear(128, 4)
        self.softmax = torch.nn.Softmax(dim=1)
    
    def forward(self, query_embedding):
        x = self.fc1(query_embedding)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        weights = self.softmax(x)
        return weights

model = ModalWeightPredictor().to(device)
if os.path.exists('src/trained_modal_weight_predictor_v2.pt'):
    model.load_state_dict(torch.load('src/trained_modal_weight_predictor_v2.pt'))
    model.eval()
    print("✓ NEW Modal weight predictor (v2) loaded!")
    print("  (trained on 4 captions per video with ground truth weights)")
elif os.path.exists('src/trained_modal_weight_predictor.pt'):
    model.load_state_dict(torch.load('src/trained_modal_weight_predictor.pt'))
    model.eval()
    print("⚠ Using OLD model (v1). Run training first to get v2!")
else:
    print("⚠ Warning: Model weights not found. Using random initialization.")

# ==================== BUILD VIDEO INDEX ====================

print("\nBuilding video index...")
idx_to_video = {idx: vid for idx, vid in enumerate(sorted_videos)}
video_to_idx = {vid: idx for idx, vid in idx_to_video.items()}
print(f"  Total videos in database: {num_total_videos}")

# ==================== METRICS ====================

def compute_metrics(rankings, k_values=[5, 10, 20]):
    """Compute retrieval metrics"""
    all_ranks = []
    metrics = {}
    
    for k in k_values:
        mrr_scores = []
        recall_scores = []
        ndcg_scores = []
        
        for target_idx, ranked_indices in rankings:
            if target_idx in ranked_indices[:k]:
                rank = list(ranked_indices[:k]).index(target_idx) + 1
                mrr_scores.append(1.0 / rank)
                recall_scores.append(1.0)
                
                dcg = 1.0 / np.log2(rank + 1)
                idcg = 1.0
                ndcg = dcg / idcg
                ndcg_scores.append(ndcg)
                
                all_ranks.append(rank)
            else:
                mrr_scores.append(0.0)
                recall_scores.append(0.0)
                ndcg_scores.append(0.0)
                if target_idx in ranked_indices:
                    rank = list(ranked_indices).index(target_idx) + 1
                    all_ranks.append(rank)
        
        metrics[f'mrr@{k}'] = float(np.mean(mrr_scores))
        metrics[f'recall@{k}'] = float(np.mean(recall_scores))
        metrics[f'ndcg@{k}'] = float(np.mean(ndcg_scores))
    
    if all_ranks:
        metrics['mean_rank'] = float(np.mean(all_ranks))
        metrics['median_rank'] = float(np.median(all_ranks))
    
    return metrics

# ==================== CROSS-MODAL RETRIEVAL EVALUATION ====================

def evaluate_weights_crossmodal(weight_source, config_name, use_model_prediction=False):
    """
    Evaluate retrieval using cross-modal queries.
    
    For each test video:
      - Use each of the 4 captions as a separate query
      - Compute similarity to all 4 caption types (cross-modal)
      - Apply weights and rank videos
      - Measure retrieval performance
    """
    print(f"\n{'='*70}")
    print(f"EVALUATING: {config_name}")
    print(f"{'='*70}")
    
    test_videos = sorted(set(meta_results['test_predictions']['videos']))  # Deduplicate
    
    rankings = []
    per_query_results = []
    query_count = 0
    
    # Prepare queries: use each caption as a separate query
    print("Preparing cross-modal queries...")
    video_queries = {}
    
    for video_id in tqdm(test_videos, desc="Processing videos", leave=True):
        vid_idx = video_to_idx.get(video_id)
        if vid_idx is None:
            continue
        
        if video_id not in captions_data:
            continue
        
        vid_captions = captions_data[video_id]
        
        # Use paraphrased captions for test queries if available
        if paraphrased_captions and video_id in paraphrased_captions:
            query_captions = paraphrased_captions[video_id]
        else:
            query_captions = vid_captions
        
        # Create 4 separate queries (one per modality)
        queries = {}
        for i, modality in enumerate(modalities):
            caption = query_captions.get(modality, "")
            if not caption:
                caption = vid_captions.get(modality, "")  # fallback to original
            if caption:
                queries[modality] = {
                    'text': caption,
                    'modality_idx': i,
                    'modality_name': modality.replace('_caption', '')
                }
        
        if queries:
            video_queries[video_id] = {
                'queries': queries,
                'vid_idx': vid_idx
            }
    
    print(f"\n✓ Prepared {len(video_queries)} videos with queries")
    
    # Encode all queries
    print("Encoding queries...")
    all_query_embeddings = []
    query_metadata = []
    
    for video_id, data in video_queries.items():
        for modality, query_info in data['queries'].items():
            query_text = query_info['text']
            tokens = clip.tokenize([query_text], truncate=True).to(device)
            with torch.no_grad():
                query_emb = clip_model.encode_text(tokens)
                query_emb = F.normalize(query_emb, p=2, dim=-1)
                all_query_embeddings.append(query_emb.cpu().numpy()[0])
            
            query_metadata.append({
                'video_id': video_id,
                'modality': modality,
                'modality_name': query_info['modality_name'],
                'query_text': query_text,
                'vid_idx': data['vid_idx']
            })
    
    query_embeddings_tensor = torch.FloatTensor(np.array(all_query_embeddings)).to(device)
    print(f"  Total queries: {len(all_query_embeddings)}")
    
    # Compute all cross-modal similarities
    print("Computing cross-modal similarities...")
    cross_modal_sims = {}
    
    with torch.no_grad():
        for modality in modalities:
            sims = torch.mm(query_embeddings_tensor, caption_embeddings[modality].t()).cpu().numpy()
            cross_modal_sims[modality] = sims
    
    print("  ✓ All similarities computed")
    
    # Evaluate each query
    print(f"Evaluating {len(query_metadata)} queries...")
    for q_idx, metadata in enumerate(tqdm(query_metadata, desc=f"Evaluating {config_name}", leave=False)):
        video_id = metadata['video_id']
        vid_idx = metadata['vid_idx']
        modality_name = metadata['modality_name']
        
        # Get weights
        if use_model_prediction:
            with torch.no_grad():
                query_emb_input = torch.FloatTensor(all_query_embeddings[q_idx]).unsqueeze(0).to(device)
                pred_weights = model(query_emb_input).cpu().numpy()[0]
            weights = pred_weights
        else:
            if video_id not in weight_source:
                continue
            weights = np.array(weight_source[video_id])
        
        # Weighted combination across all modalities
        weighted_sim = np.zeros(num_total_videos)
        for mod_idx, modality in enumerate(modalities):
            weighted_sim += weights[mod_idx] * cross_modal_sims[modality][q_idx]
        
        # Rank videos
        ranked_indices = np.argsort(-weighted_sim)
        ranked_scores = -np.sort(-weighted_sim)
        
        rank = np.where(ranked_indices == vid_idx)[0][0] + 1
        correct_score = weighted_sim[vid_idx]
        
        # Top-5 results
        top_5_videos = []
        top_5_scores = []
        for i in range(min(5, len(ranked_indices))):
            idx = ranked_indices[i]
            if idx in idx_to_video:
                top_5_videos.append(idx_to_video[idx])
                top_5_scores.append(float(ranked_scores[i]))
        
        rankings.append((vid_idx, ranked_indices))
        
        per_query_results.append({
            'video_id': video_id,
            'query_modality': modality_name,
            'query_text': metadata['query_text'],
            'original_video_rank': int(rank),
            'original_video_score': float(correct_score),
            'predicted_weights': [float(w) for w in weights],
            'top_5_videos': top_5_videos,
            'top_5_scores': top_5_scores,
            'in_top_5': int(rank <= 5),
            'in_top_10': int(rank <= 10),
            'in_top_20': int(rank <= 20),
            'reciprocal_rank': float(1.0 / rank) if rank <= 20 else 0.0
        })
        
        query_count += 1
    
    if not rankings:
        print("  ERROR: No valid rankings computed!")
        return {'summary': {}, 'per_query_results': []}
    
    metrics = compute_metrics(rankings, K_VALUES)
    
    print(f"\nResults ({query_count} cross-modal queries from {len(video_queries)} videos):")
    print(f"  MRR@5:    {metrics.get('mrr@5', 0):.4f}")
    print(f"  MRR@10:   {metrics.get('mrr@10', 0):.4f}")
    print(f"  MRR@20:   {metrics.get('mrr@20', 0):.4f}")
    print(f"  Recall@5: {metrics.get('recall@5', 0):.4f}")
    print(f"  Recall@10:{metrics.get('recall@10', 0):.4f}")
    print(f"  Recall@20:{metrics.get('recall@20', 0):.4f}")
    print(f"  Mean Rank:{metrics.get('mean_rank', 0):.1f}")
    
    return {
        'summary': metrics,
        'per_query_results': per_query_results
    }

# ==================== PREPARE WEIGHT CONFIGURATIONS ====================

print("\nPreparing weight configurations...")

# Configuration 1: Predicted weights
print("  Building predicted weights config...")
predicted_weights = {}
for test_idx, video_id in enumerate(meta_results['test_predictions']['videos']):
    pred = meta_results['test_predictions']['predicted'][test_idx]
    predicted_weights[video_id] = pred

# Configuration 2: Ground-truth weights
print("  Building ground-truth weights config...")
groundtruth_weights = {}
for video_id, vid_data in weights_data.items():
    if 'averaged' in vid_data:
        gt = vid_data['averaged']['intra_modal_weights']
        groundtruth_weights[video_id] = gt

# Configuration 3: Baseline weights
print("  Building baseline weights config...")
baseline_weights = {}
for video_id in captions_data.keys():
    baseline_weights[video_id] = [0.25, 0.25, 0.25, 0.25]

# ==================== RUN EVALUATIONS ====================

print("\n" + "="*70)
print("RUNNING CROSS-MODAL RETRIEVAL EVALUATIONS")
print("="*70)

results = {}

results['baseline'] = evaluate_weights_crossmodal(baseline_weights, "BASELINE [0.25, 0.25, 0.25, 0.25]", use_model_prediction=False)
results['predicted'] = evaluate_weights_crossmodal(predicted_weights, "PREDICTED WEIGHTS (Learned)", use_model_prediction=False)
results['predicted_dynamic'] = evaluate_weights_crossmodal(None, "DYNAMIC PREDICTION (Model-based from queries)", use_model_prediction=True)
results['groundtruth'] = evaluate_weights_crossmodal(groundtruth_weights, "GROUND-TRUTH WEIGHTS", use_model_prediction=False)

# ==================== COMPARISON ====================

print("\n" + "="*70)
print("PERFORMANCE COMPARISON")
print("="*70)

comparison_by_metric = {}

print("\nImprovement of Predicted over Baseline (%):")
for metric in ['mrr@5', 'mrr@10', 'mrr@20', 'recall@5', 'recall@10', 'recall@20', 'ndcg@5', 'ndcg@10', 'ndcg@20']:
    if metric in results['predicted']['summary'] and metric in results['baseline']['summary']:
        baseline_val = results['baseline']['summary'][metric]
        pred_val = results['predicted']['summary'][metric]
        if baseline_val > 0:
            improvement = ((pred_val - baseline_val) / baseline_val) * 100
            sign = "+" if improvement >= 0 else ""
            print(f"  {metric:12s}: {sign}{improvement:.2f}%")
            comparison_by_metric[metric] = {
                'baseline': baseline_val,
                'predicted': pred_val,
                'improvement_percent': improvement
            }

print("\nImprovement of Ground-Truth over Baseline (%):")
for metric in ['mrr@5', 'mrr@10', 'mrr@20', 'recall@5', 'recall@10', 'recall@20', 'ndcg@5', 'ndcg@10', 'ndcg@20']:
    if metric in results['groundtruth']['summary'] and metric in results['baseline']['summary']:
        baseline_val = results['baseline']['summary'][metric]
        gt_val = results['groundtruth']['summary'][metric]
        if baseline_val > 0:
            improvement = ((gt_val - baseline_val) / baseline_val) * 100
            sign = "+" if improvement >= 0 else ""
            print(f"  {metric:12s}: {sign}{improvement:.2f}%")

print("\nImprovement of Dynamic Prediction over Baseline (%):")
for metric in ['mrr@5', 'mrr@10', 'mrr@20', 'recall@5', 'recall@10', 'recall@20', 'ndcg@5', 'ndcg@10', 'ndcg@20']:
    if metric in results['predicted_dynamic']['summary'] and metric in results['baseline']['summary']:
        baseline_val = results['baseline']['summary'][metric]
        dyn_val = results['predicted_dynamic']['summary'][metric]
        if baseline_val > 0:
            improvement = ((dyn_val - baseline_val) / baseline_val) * 100
            sign = "+" if improvement >= 0 else ""
            print(f"  {metric:12s}: {sign}{improvement:.2f}%")

# ==================== SAVE RESULTS ====================

output_file = 'queries/query_based_retrieval_evaluation_crossmodal.json'

# Compute improvements for readable summary
improvements = {
    'predicted_vs_baseline': {},
    'groundtruth_vs_baseline': {},
    'predicted_vs_groundtruth': {}
}

metrics_to_compare = ['mrr@5', 'mrr@10', 'mrr@20', 'recall@5', 'recall@10', 'recall@20', 'ndcg@5', 'ndcg@10', 'ndcg@20', 'mean_rank']

for metric in metrics_to_compare:
    baseline = results['baseline']['summary'].get(metric, 0)
    predicted = results['predicted']['summary'].get(metric, 0)
    groundtruth = results['groundtruth']['summary'].get(metric, 0)
    
    # Predicted vs Baseline (want positive for MRR/Recall/NDCG, negative for mean_rank)
    if baseline > 0 and metric != 'mean_rank':
        improvements['predicted_vs_baseline'][metric] = {
            'baseline_value': float(baseline),
            'predicted_value': float(predicted),
            'absolute_change': float(predicted - baseline),
            'percent_change': float(((predicted - baseline) / baseline) * 100)
        }
    elif baseline > 0 and metric == 'mean_rank':
        improvements['predicted_vs_baseline'][metric] = {
            'baseline_value': float(baseline),
            'predicted_value': float(predicted),
            'absolute_change': float(baseline - predicted),  # Lower is better
            'percent_change': float(((baseline - predicted) / baseline) * 100)
        }
    
    # Groundtruth vs Baseline
    if baseline > 0 and metric != 'mean_rank':
        improvements['groundtruth_vs_baseline'][metric] = {
            'baseline_value': float(baseline),
            'groundtruth_value': float(groundtruth),
            'absolute_change': float(groundtruth - baseline),
            'percent_change': float(((groundtruth - baseline) / baseline) * 100)
        }
    elif baseline > 0 and metric == 'mean_rank':
        improvements['groundtruth_vs_baseline'][metric] = {
            'baseline_value': float(baseline),
            'groundtruth_value': float(groundtruth),
            'absolute_change': float(baseline - groundtruth),
            'percent_change': float(((baseline - groundtruth) / baseline) * 100)
        }
    
    # Predicted vs Groundtruth
    if groundtruth > 0 and metric != 'mean_rank':
        improvements['predicted_vs_groundtruth'][metric] = {
            'groundtruth_value': float(groundtruth),
            'predicted_value': float(predicted),
            'absolute_change': float(predicted - groundtruth),
            'percent_change': float(((predicted - groundtruth) / groundtruth) * 100)
        }
    elif groundtruth > 0 and metric == 'mean_rank':
        improvements['predicted_vs_groundtruth'][metric] = {
            'groundtruth_value': float(groundtruth),
            'predicted_value': float(predicted),
            'absolute_change': float(groundtruth - predicted),
            'percent_change': float(((groundtruth - predicted) / groundtruth) * 100)
        }

final_results = {
    'metadata': {
        'evaluation_type': 'cross-modal',
        'total_test_videos': len(set(meta_results['test_predictions']['videos'])),
        'total_queries_generated': sum(len(r['per_query_results']) for r in results.values()),
        'queries_per_video': 4,
        'query_strategy': 'cross-modal (one query per modality)',
        'query_source': 'paraphrased' if (paraphrased_captions is not None) else 'original',
        'query_generation_method': 'Each caption type used as separate query' + (' (paraphrased with Ollama)' if paraphrased_captions else ' (original captions)'),
        'database_captions': 'original (not paraphrased)',
        'k_values': K_VALUES,
        'evaluation_method': 'cross-modal cosine similarity',
        'models_evaluated': ['baseline', 'predicted', 'groundtruth'],
        'training_info': 'predicted trained on 4 captions per video with ground truth weights'
    },
    'aggregate_metrics': {
        'baseline': results['baseline']['summary'],
        'predicted_v1': results['predicted']['summary'],
        'predicted_dynamic': results['predicted_dynamic']['summary'],
        'groundtruth': results['groundtruth']['summary']
    },
    'comparative_analysis': {
        'description': 'Human-readable comparison of all metrics across weight configurations',
        'predictions_vs_baseline': improvements['predicted_vs_baseline'],
        'groundtruth_vs_baseline': improvements['groundtruth_vs_baseline'],
        'predictions_vs_groundtruth': improvements['predicted_vs_groundtruth']
    },
    'key_findings': {
        'best_overall_model': max(
            [('baseline', results['baseline']['summary']['mrr@20']),
             ('predicted_v1', results['predicted']['summary']['mrr@20']),
             ('predicted_dynamic', results['predicted_dynamic']['summary']['mrr@20']),
             ('groundtruth', results['groundtruth']['summary']['mrr@20'])],
            key=lambda x: x[1]
        )[0],
        'mrr_rankings': sorted(
            [('baseline', results['baseline']['summary']['mrr@20']),
             ('predicted_v1', results['predicted']['summary']['mrr@20']),
             ('predicted_dynamic', results['predicted_dynamic']['summary']['mrr@20']),
             ('groundtruth', results['groundtruth']['summary']['mrr@20'])],
            key=lambda x: x[1],
            reverse=True
        ),
        'summary_sentence': f"Model trained on 4 captions per video - MRR@20: {float(results['predicted']['summary']['mrr@20']):.4f} vs Baseline: {float(results['baseline']['summary']['mrr@20']):.4f}"
    },
    'per_query_results': {
        'baseline': results['baseline']['per_query_results'],
        'predicted_v1': results['predicted']['per_query_results'],
        'predicted_dynamic': results['predicted_dynamic']['per_query_results'],
        'groundtruth': results['groundtruth']['per_query_results']
    }
}

with open(output_file, 'w') as f:
    json.dump(final_results, f, indent=2)

print(f"\n✓ Results saved to {output_file}")

print("\n" + "="*70)
print("KEY FINDINGS - HUMAN READABLE")
print("="*70)
print(f"\nBest overall model (MRR@20): {final_results['key_findings']['best_overall_model']}")
print("\nMRR@20 Rankings:")
for rank, (model, mrr) in enumerate(final_results['key_findings']['mrr_rankings'], 1):
    print(f"  {rank}. {model:20s}: {mrr:.4f}")

print("\nPredicted (v2) vs Baseline Improvements:")
for metric in ['mrr@20', 'recall@20', 'mean_rank']:
    if metric in improvements['predicted_vs_baseline']:
        imp = improvements['predicted_vs_baseline'][metric]
        sign = "+" if imp['percent_change'] >= 0 else ""
        print(f"  {metric:12s}: {imp['baseline_value']:.4f} → {imp['predicted_value']:.4f} ({sign}{imp['percent_change']:+.2f}%)")

print(f"\n{final_results['key_findings']['summary_sentence']}")
print("\n" + "="*70)
print("Cross-modal retrieval evaluation complete!")
print("="*70)
