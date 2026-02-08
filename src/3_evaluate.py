"""
Evaluation Script
=================
Compares baseline (uniform weights) vs adaptive (predicted weights).
Generates comprehensive logs with per-modality breakdowns.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import sys
sys.path.append('.')

from models.meta_learner import ConfidencePredictor, query_type_to_onehot
from train import QueryDataset
from retrieval_engine import FeatureDatabase, retrieve, compute_rank, recall_at_k, reciprocal_rank

# ─── Paths ────────────────────────────────────────────────────────────────────
QUERIES_DIR = 'queries'
CHECKPOINTS_DIR = 'checkpoints'
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ─── Load Model ───────────────────────────────────────────────────────────────
def load_trained_model():
    """Load the best trained model."""
    model = ConfidencePredictor().to(DEVICE)
    checkpoint = torch.load(
        os.path.join(CHECKPOINTS_DIR, 'best_model.pth'),
        map_location=DEVICE
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

# ─── Evaluation Function ──────────────────────────────────────────────────────
def evaluate_on_queries(queries, db, model, embeddings, id_to_idx):
    """
    Evaluate both baseline and adaptive on a set of queries.
    Returns detailed results for each query.
    """
    results = []
    
    uniform_weights = [0.25, 0.25, 0.25, 0.25]
    
    for query in tqdm(queries, desc="Evaluating"):
        query_id = query['query_id']
        query_text = query['query_text']
        source_video = query['source_video']
        source_modality = query['source_modality']
        query_type = query['query_type']
        
        # Get query embedding
        emb_idx = id_to_idx[query_id]
        query_emb_np = embeddings[emb_idx]
        query_emb_torch = torch.FloatTensor(query_emb_np).unsqueeze(0).to(DEVICE)
        
        # Predict adaptive weights
        query_type_onehot = query_type_to_onehot(query_type, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            predicted_weights = model(query_emb_torch, query_type_onehot)
            predicted_weights = predicted_weights.cpu().numpy()[0].tolist()
        
        # Retrieve with baseline (uniform)
        baseline_results = retrieve(query_emb_np, uniform_weights, db, top_k=10)
        baseline_rank = compute_rank(baseline_results, source_video)
        baseline_score = next((s['final_score'] for v, s in baseline_results if v == source_video), 0.0)
        
        # Retrieve with adaptive (predicted)
        adaptive_results = retrieve(query_emb_np, predicted_weights, db, top_k=10)
        adaptive_rank = compute_rank(adaptive_results, source_video)
        adaptive_score = next((s['final_score'] for v, s in adaptive_results if v == source_video), 0.0)
        
        # Store result
        result = {
            'query_id': query_id,
            'query_text': query_text,
            'source_video': source_video,
            'source_modality': source_modality,
            'query_type': query_type,
            'oracle_weights': query['oracle_weights'],  # Empirical ground truth
            
            'baseline_uniform': {
                'weights': uniform_weights,
                'top_10_videos': [v for v, _ in baseline_results],
                'source_video_rank': baseline_rank,
                'source_video_score': baseline_score,
                'recall@1': recall_at_k(baseline_results, source_video, 1),
                'recall@5': recall_at_k(baseline_results, source_video, 5),
                'recall@10': recall_at_k(baseline_results, source_video, 10)
            },
            
            'adaptive_weighted': {
                'predicted_weights': predicted_weights,
                'top_10_videos': [v for v, _ in adaptive_results],
                'source_video_rank': adaptive_rank,
                'source_video_score': adaptive_score,
                'recall@1': recall_at_k(adaptive_results, source_video, 1),
                'recall@5': recall_at_k(adaptive_results, source_video, 5),
                'recall@10': recall_at_k(adaptive_results, source_video, 10)
            },
            
            'improvement': {
                'rank_delta': adaptive_rank - baseline_rank,  # negative is better
                'score_delta': adaptive_score - baseline_score
            }
        }
        
        results.append(result)
    
    return results

# ─── Aggregate Metrics ────────────────────────────────────────────────────────
def compute_aggregate_metrics(results):
    """Compute overall and per-modality metrics."""
    
    # Overall metrics
    baseline_r1 = [r['baseline_uniform']['recall@1'] for r in results]
    baseline_r5 = [r['baseline_uniform']['recall@5'] for r in results]
    baseline_r10 = [r['baseline_uniform']['recall@10'] for r in results]
    baseline_rr = [1.0/r['baseline_uniform']['source_video_rank'] for r in results]
    
    adaptive_r1 = [r['adaptive_weighted']['recall@1'] for r in results]
    adaptive_r5 = [r['adaptive_weighted']['recall@5'] for r in results]
    adaptive_r10 = [r['adaptive_weighted']['recall@10'] for r in results]
    adaptive_rr = [1.0/r['adaptive_weighted']['source_video_rank'] for r in results]
    
    overall = {
        'num_queries': len(results),
        'baseline_uniform': {
            'recall@1': np.mean(baseline_r1),
            'recall@5': np.mean(baseline_r5),
            'recall@10': np.mean(baseline_r10),
            'mean_reciprocal_rank': np.mean(baseline_rr)
        },
        'adaptive_weighted': {
            'recall@1': np.mean(adaptive_r1),
            'recall@5': np.mean(adaptive_r5),
            'recall@10': np.mean(adaptive_r10),
            'mean_reciprocal_rank': np.mean(adaptive_rr)
        },
        'improvement': {
            'recall@1': f"{(np.mean(adaptive_r1) - np.mean(baseline_r1)) / np.mean(baseline_r1) * 100:.1f}%",
            'recall@5': f"{(np.mean(adaptive_r5) - np.mean(baseline_r5)) / np.mean(baseline_r5) * 100:.1f}%",
            'recall@10': f"{(np.mean(adaptive_r10) - np.mean(baseline_r10)) / np.mean(baseline_r10) * 100:.1f}%",
            'mrr': f"{(np.mean(adaptive_rr) - np.mean(baseline_rr)) / np.mean(baseline_rr) * 100:.1f}%"
        }
    }
    
    # Per-modality breakdown
    modalities = ['video_caption', 'image_caption', 'text_caption', 'audio_caption']
    per_modality = {}
    
    for mod in modalities:
        mod_results = [r for r in results if r['source_modality'] == mod]
        
        if not mod_results:
            continue
        
        mod_baseline_r1 = [r['baseline_uniform']['recall@1'] for r in mod_results]
        mod_baseline_r5 = [r['baseline_uniform']['recall@5'] for r in mod_results]
        mod_baseline_r10 = [r['baseline_uniform']['recall@10'] for r in mod_results]
        mod_baseline_rr = [1.0/r['baseline_uniform']['source_video_rank'] for r in mod_results]
        
        mod_adaptive_r1 = [r['adaptive_weighted']['recall@1'] for r in mod_results]
        mod_adaptive_r5 = [r['adaptive_weighted']['recall@5'] for r in mod_results]
        mod_adaptive_r10 = [r['adaptive_weighted']['recall@10'] for r in mod_results]
        mod_adaptive_rr = [1.0/r['adaptive_weighted']['source_video_rank'] for r in mod_results]
        
        per_modality[mod] = {
            'num_queries': len(mod_results),
            'baseline_uniform': {
                'recall@1': np.mean(mod_baseline_r1),
                'recall@5': np.mean(mod_baseline_r5),
                'recall@10': np.mean(mod_baseline_r10),
                'mean_reciprocal_rank': np.mean(mod_baseline_rr)
            },
            'adaptive_weighted': {
                'recall@1': np.mean(mod_adaptive_r1),
                'recall@5': np.mean(mod_adaptive_r5),
                'recall@10': np.mean(mod_adaptive_r10),
                'mean_reciprocal_rank': np.mean(mod_adaptive_rr)
            },
            'improvement': {
                'recall@1': f"{(np.mean(mod_adaptive_r1) - np.mean(mod_baseline_r1)) / (np.mean(mod_baseline_r1) + 1e-8) * 100:.1f}%",
                'recall@5': f"{(np.mean(mod_adaptive_r5) - np.mean(mod_baseline_r5)) / (np.mean(mod_baseline_r5) + 1e-8) * 100:.1f}%",
                'recall@10': f"{(np.mean(mod_adaptive_r10) - np.mean(mod_baseline_r10)) / (np.mean(mod_baseline_r10) + 1e-8) * 100:.1f}%",
                'mrr': f"{(np.mean(mod_adaptive_rr) - np.mean(mod_baseline_rr)) / (np.mean(mod_baseline_rr) + 1e-8) * 100:.1f}%"
            }
        }
    
    return {
        'overall': overall,
        'per_modality': per_modality
    }

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("Loading feature database...")
    db = FeatureDatabase()
    
    print("\nLoading trained model...")
    model = load_trained_model()
    
    print("\nLoading test queries...")
    with open(os.path.join(QUERIES_DIR, 'test_queries.json'), 'r') as f:
        test_queries = json.load(f)
    
    embeddings = np.load(os.path.join(QUERIES_DIR, 'query_embeddings.npy'))
    with open(os.path.join(QUERIES_DIR, 'query_id_to_idx.json'), 'r') as f:
        id_to_idx = json.load(f)
    
    print(f"Test set: {len(test_queries)} queries")
    
    # Evaluate
    print("\nRunning evaluation...")
    results = evaluate_on_queries(test_queries, db, model, embeddings, id_to_idx)
    
    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_aggregate_metrics(results)
    
    # Save results
    print("\nSaving results...")
    
    # Detailed per-query results
    with open(os.path.join(RESULTS_DIR, 'retrieval_log.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Summary metrics
    with open(os.path.join(RESULTS_DIR, 'evaluation_summary.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    
    print(f"\nTest Queries: {metrics['overall']['num_queries']}")
    
    print("\n─── OVERALL PERFORMANCE ───")
    print(f"{'Metric':<20} {'Baseline':>12} {'Adaptive':>12} {'Improvement':>12}")
    print("-" * 60)
    
    for metric in ['recall@1', 'recall@5', 'recall@10', 'mean_reciprocal_rank']:
        baseline_val = metrics['overall']['baseline_uniform'][metric]
        adaptive_val = metrics['overall']['adaptive_weighted'][metric]
        improve = metrics['overall']['improvement'].get(metric.replace('mean_reciprocal_rank', 'mrr'), 'N/A')
        print(f"{metric:<20} {baseline_val:>12.4f} {adaptive_val:>12.4f} {improve:>12}")
    
    print("\n─── PER-MODALITY BREAKDOWN ───")
    for mod in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
        if mod not in metrics['per_modality']:
            continue
        
        mod_data = metrics['per_modality'][mod]
        print(f"\n{mod} ({mod_data['num_queries']} queries):")
        print(f"  Recall@1:  Baseline {mod_data['baseline_uniform']['recall@1']:.4f} → Adaptive {mod_data['adaptive_weighted']['recall@1']:.4f} ({mod_data['improvement']['recall@1']})")
        print(f"  Recall@5:  Baseline {mod_data['baseline_uniform']['recall@5']:.4f} → Adaptive {mod_data['adaptive_weighted']['recall@5']:.4f} ({mod_data['improvement']['recall@5']})")
        print(f"  Recall@10: Baseline {mod_data['baseline_uniform']['recall@10']:.4f} → Adaptive {mod_data['adaptive_weighted']['recall@10']:.4f} ({mod_data['improvement']['recall@10']})")
    
    print("\n" + "=" * 70)
    print(f"\n✓ Results saved to {RESULTS_DIR}/")

if __name__ == "__main__":
    main()