"""
Analysis of Cross-Modal Retrieval Results
==========================================
Analyzes how modal weights differ across query modalities.
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def load_results():
    """Load cross-modal evaluation results"""
    path = 'queries/query_based_retrieval_evaluation_crossmodal.json'
    if not Path(path).exists():
        print(f"❌ Results file not found: {path}")
        print("Run 4_query_based_retrieval_evaluation_crossmodal.py first")
        return None
    
    with open(path, 'r') as f:
        return json.load(f)

def print_aggregate_metrics(results):
    """Print aggregate metrics for all models"""
    print("\n" + "="*70)
    print("CROSS-MODAL RETRIEVAL METRICS")
    print("="*70)
    
    if 'metadata' in results:
        meta = results['metadata']
        print(f"\nConfiguration:")
        print(f"  Strategy: {meta.get('query_strategy', 'N/A')}")
        print(f"  Total Videos: {meta.get('total_test_videos', 'N/A')}")
        print(f"  Queries per Video: {meta.get('queries_per_video', 'N/A')}")
        print(f"  Total Queries: {meta.get('total_queries_generated', 'N/A')}")
    
    metrics = results['aggregate_metrics']
    models = ['baseline', 'predicted', 'predicted_dynamic', 'groundtruth']
    
    print("\n" + "MRR (Mean Reciprocal Rank):")
    print(f"{'Model':<20} {'@5':<10} {'@10':<10} {'@20':<10}")
    print("-" * 50)
    for model in models:
        if model in metrics:
            m = metrics[model]
            print(f"{model:<20} {m.get('mrr@5', 0):<10.4f} {m.get('mrr@10', 0):<10.4f} {m.get('mrr@20', 0):<10.4f}")
    
    print("\nRecall@K:")
    print(f"{'Model':<20} {'@5':<10} {'@10':<10} {'@20':<10}")
    print("-" * 50)
    for model in models:
        if model in metrics:
            m = metrics[model]
            print(f"{model:<20} {m.get('recall@5', 0):<10.4f} {m.get('recall@10', 0):<10.4f} {m.get('recall@20', 0):<10.4f}")
    
    print("\nMean Rank (lower is better):")
    print(f"{'Model':<20} {'Mean':<10} {'Median':<10}")
    print("-" * 40)
    for model in models:
        if model in metrics:
            m = metrics[model]
            print(f"{model:<20} {m.get('mean_rank', 0):<10.1f} {m.get('median_rank', 0):<10.1f}")

def analyze_by_query_modality(results):
    """Analyze how performance varies by query modality"""
    print("\n" + "="*70)
    print("PERFORMANCE BY QUERY MODALITY")
    print("="*70)
    
    per_queries = results['per_query_results']
    models = ['baseline', 'predicted', 'predicted_dynamic', 'groundtruth']
    modalities = ['video', 'image', 'text', 'audio']
    
    for model in models:
        if model not in per_queries:
            continue
        
        print(f"\n{model.upper()}:")
        print(f"{'Query Modality':<15} {'Avg Rank':<12} {'Recall@20':<12} {'MRR@20':<12}")
        print("-" * 52)
        
        by_modality = {}
        for q in per_queries[model]:
            mod = q.get('query_modality', 'unknown')
            if mod not in by_modality:
                by_modality[mod] = []
            by_modality[mod].append(q)
        
        for modality in modalities:
            if modality in by_modality:
                queries = by_modality[modality]
                ranks = [q['original_video_rank'] for q in queries]
                in_top_20 = sum(1 for q in queries if q['in_top_20']) / len(queries)
                mrr_20 = np.mean([q['reciprocal_rank'] for q in queries])
                
                avg_rank = np.mean(ranks)
                print(f"{modality:<15} {avg_rank:<12.1f} {in_top_20*100:<12.1f}% {mrr_20:<12.4f}")

def analyze_weight_specialization(results):
    """Analyze how weights specialize for each query modality"""
    print("\n" + "="*70)
    print("WEIGHT SPECIALIZATION BY QUERY MODALITY")
    print("="*70)
    
    per_queries = results['per_query_results']
    modalities = ['video', 'image', 'text', 'audio']
    
    if 'predicted' not in per_queries:
        print("  (Predicted weights not available)")
        return {}
    
    # Group by query modality
    by_modality = {}
    for q in per_queries['predicted']:
        mod = q.get('query_modality', 'unknown')
        if mod not in by_modality:
            by_modality[mod] = []
        by_modality[mod].append(q)
    
    print("\nPredicted weight distributions for each query modality:\n")
    
    weight_stats = {}
    for query_mod in modalities:
        if query_mod not in by_modality:
            continue
        
        queries = by_modality[query_mod]
        
        # Collect weights by caption modality
        weights_by_caption = {cap_mod: [] for cap_mod in modalities}
        for q in queries:
            for i, cap_mod in enumerate(modalities):
                weights_by_caption[cap_mod].append(q['predicted_weights'][i])
        
        print(f"Query modality: {query_mod.upper()}")
        print(f"  {'Caption':<10} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
        print(f"  {'-'*50}")
        
        for cap_mod in modalities:
            weights = weights_by_caption[cap_mod]
            mean_w = np.mean(weights)
            std_w = np.std(weights)
            min_w = np.min(weights)
            max_w = np.max(weights)
            
            print(f"  {cap_mod:<10} {mean_w:<10.4f} {std_w:<10.4f} {min_w:<10.4f} {max_w:<10.4f}")
        
        weight_stats[query_mod] = {
            cap_mod: {
                'mean': float(np.mean(weights_by_caption[cap_mod])),
                'std': float(np.std(weights_by_caption[cap_mod])),
                'min': float(np.min(weights_by_caption[cap_mod])),
                'max': float(np.max(weights_by_caption[cap_mod]))
            }
            for cap_mod in modalities
        }
        print()
    
    return weight_stats

def analyze_modality_performance(results):
    """Analyze performance for each query modality"""
    per_queries = results['per_query_results']
    models = ['baseline', 'predicted', 'predicted_dynamic', 'groundtruth']
    modalities = ['video', 'image', 'text', 'audio']
    
    modality_performance = {}
    
    for model in models:
        if model not in per_queries:
            continue
        
        modality_performance[model] = {}
        by_modality = {}
        
        for q in per_queries[model]:
            mod = q.get('query_modality', 'unknown')
            if mod not in by_modality:
                by_modality[mod] = []
            by_modality[mod].append(q)
        
        for modality in modalities:
            if modality in by_modality:
                queries = by_modality[modality]
                ranks = [q['original_video_rank'] for q in queries]
                in_top_5 = sum(1 for q in queries if q['in_top_5']) / len(queries)
                in_top_10 = sum(1 for q in queries if q['in_top_10']) / len(queries)
                in_top_20 = sum(1 for q in queries if q['in_top_20']) / len(queries)
                mrr_20 = np.mean([q['reciprocal_rank'] for q in queries])
                
                modality_performance[model][modality] = {
                    'mean_rank': float(np.mean(ranks)),
                    'median_rank': float(np.median(ranks)),
                    'recall@5': float(in_top_5),
                    'recall@10': float(in_top_10),
                    'recall@20': float(in_top_20),
                    'mrr@20': float(mrr_20),
                    'num_queries': int(len(queries))
                }
    
    return modality_performance

def main():
    results = load_results()
    if results is None:
        return
    
    print("\n" + "="*70)
    print("CROSS-MODAL RETRIEVAL ANALYSIS")
    print("="*70)
    
    print_aggregate_metrics(results)
    analyze_by_query_modality(results)
    weight_stats = analyze_weight_specialization(results)
    modality_perf = analyze_modality_performance(results)
    
    # Compile comprehensive readable analysis
    analysis_output = {
        'metadata': {
            'analysis_type': 'cross-modal',
            'description': 'Evaluation of modal weights across different query modalities',
            'total_queries': results['metadata'].get('total_queries_generated', 0),
            'total_videos': results['metadata'].get('total_test_videos', 0),
            'queries_per_video': 4,
            'analysis_timestamp': datetime.now().isoformat()
        },
        
        'executive_summary': {
            'evaluation_method': 'Cross-modal: each caption type used as separate query',
            'total_comparison_models': 4,
            'models': ['baseline [0.25,0.25,0.25,0.25]', 'predicted (learned)', 'predicted_dynamic (per-query)', 'groundtruth'],
            'key_insight': 'Measures if weights can specialize based on query modality type'
        },
        
        'aggregate_metrics': results['aggregate_metrics'],
        
        'comparison': results.get('comparison', {}),
        
        'performance_by_query_modality': {
            'description': 'How each weight configuration performs when querying with different modalities',
            'data': modality_perf
        },
        
        'weight_specialization': {
            'description': 'How predicted weights distribute across caption types for each query modality type',
            'interpretation': {
                'high_variance': 'If std > 3%, good specialization. If std < 1%, model learned little.',
                'min_max_spread': 'Larger spread = more adaptation to query type',
                'key_insight': 'Compare video_query vs audio_query - should see different distributions'
            },
            'by_query_modality': weight_stats
        },
        
        'modality_performance_summary': {
            'description': 'Ranked performance of each weight config on each query modality',
            'analysis': {}
        }
    }
    
    # Add performance rankings by query modality
    modalities = ['video', 'image', 'text', 'audio']
    for modality in modalities:
        rankings = []
        for model in ['baseline', 'predicted', 'predicted_dynamic', 'groundtruth']:
            if model in modality_perf and modality in modality_perf[model]:
                perf = modality_perf[model][modality]
                rankings.append({
                    'model': model,
                    'mean_rank': perf['mean_rank'],
                    'recall@20': perf['recall@20'],
                    'mrr@20': perf['mrr@20']
                })
        
        # Sort by MRR@20 (descending)
        rankings.sort(key=lambda x: x['mrr@20'], reverse=True)
        analysis_output['modality_performance_summary']['analysis'][modality] = rankings
    
    # Add improvement analysis per modality
    analysis_output['improvement_per_modality'] = {}
    if 'predicted' in modality_perf and 'baseline' in modality_perf:
        for modality in modalities:
            if modality in modality_perf['predicted'] and modality in modality_perf['baseline']:
                pred_mrr = modality_perf['predicted'][modality]['mrr@20']
                base_mrr = modality_perf['baseline'][modality]['mrr@20']
                
                if base_mrr > 0:
                    improvement = ((pred_mrr - base_mrr) / base_mrr) * 100
                else:
                    improvement = 0
                
                analysis_output['improvement_per_modality'][modality] = {
                    'baseline_mrr@20': float(base_mrr),
                    'predicted_mrr@20': float(pred_mrr),
                    'improvement_percent': float(improvement),
                    'verdict': 'Predicted better' if improvement > 1 else 'Similar' if improvement > -1 else 'Baseline better'
                }
    
    # Add key findings
    analysis_output['key_findings'] = {
        'weight_variance_analysis': {
            'description': 'Measures how much weights change across query modalities',
            'calculation': 'std of mean weights across all 4 query modalities',
            'baseline_variance': 'Always 0 (uniform [0.25,0.25,0.25,0.25])',
            'predicted_variance': {}
        }
    }
    
    if weight_stats:
        for modality in modalities:
            if modality in weight_stats:
                mean_weights = [weight_stats[modality][cap_mod]['mean'] for cap_mod in modalities]
                variance = float(np.std(mean_weights))
                analysis_output['key_findings']['weight_variance_analysis']['predicted_variance'][modality] = {
                    'std_across_captions': variance,
                    'mean_weight_per_caption': {cap_mod: weight_stats[modality][cap_mod]['mean'] for cap_mod in modalities}
                }
    
    output_file = 'queries/crossmodal_analysis_results.json'
    with open(output_file, 'w') as f:
        json.dump(analysis_output, f, indent=2, cls=NumpyEncoder)
    
    print("\n" + "="*70)
    print("Analysis complete!")
    print(f"✓ Readable results saved to {output_file}")
    print("="*70)
    
    # Print summary table
    print("\n" + "="*70)
    print("QUICK SUMMARY: Improvement of Predicted over Baseline by Query Modality")
    print("="*70)
    if analysis_output['improvement_per_modality']:
        print(f"\n{'Modality':<12} {'Baseline':<12} {'Predicted':<12} {'Improvement':<15} {'Verdict':<20}")
        print("-" * 70)
        for modality in ['video', 'image', 'text', 'audio']:
            if modality in analysis_output['improvement_per_modality']:
                data = analysis_output['improvement_per_modality'][modality]
                base = data['baseline_mrr@20']
                pred = data['predicted_mrr@20']
                imp = data['improvement_percent']
                verdict = data['verdict']
                print(f"{modality:<12} {base:<12.4f} {pred:<12.4f} {imp:>+6.2f}%        {verdict:<20}")

if __name__ == '__main__':
    main()
