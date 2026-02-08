"""
Retrieval Engine (Updated for .h5 HDF5 files)
==============================================
Loads all video features from .h5 files, implements weighted multimodal retrieval.
Supports both uniform and adaptive weighting.
"""

import os
import numpy as np
import h5py
from tqdm import tqdm
import json

# ─── Paths ────────────────────────────────────────────────────────────────────
FEATURES_DIR = 'features'
VIDEO_FEATURES_FILE = os.path.join(FEATURES_DIR, 'video_features.h5')
IMAGE_FEATURES_FILE = os.path.join(FEATURES_DIR, 'image_features.h5')
TEXT_FEATURES_FILE = os.path.join(FEATURES_DIR, 'text_features.h5')
AUDIO_FEATURES_FILE = os.path.join(FEATURES_DIR, 'audio_features.h5')

# ─── Feature Database ─────────────────────────────────────────────────────────
class FeatureDatabase:
    """Loads and manages all video features for retrieval from .h5 files."""
    
    def __init__(self):
        self.video_ids = []
        self.video_features = {}  # video_id → feature dict
        # Preload all feature arrays for efficiency
        self.video_features_array = None
        self.image_features_array = None
        self.text_features_array = None
        self.audio_features_array = None
        self._load_all_features()
    
    def _load_all_features(self):
        """Load all features from .h5 files into memory."""
        print("Loading video features...")
        
        # Load all feature arrays
        with h5py.File(VIDEO_FEATURES_FILE, 'r') as f:
            if 'features' in f:
                self.video_features_array = f['features'][:]  # (N, 512)
        
        with h5py.File(IMAGE_FEATURES_FILE, 'r') as f:
            if 'features' in f:
                self.image_features_array = f['features'][:]  # (M, 512)
        
        with h5py.File(TEXT_FEATURES_FILE, 'r') as f:
            if 'features' in f:
                self.text_features_array = f['features'][:]  # (N, 512)
        
        with h5py.File(AUDIO_FEATURES_FILE, 'r') as f:
            if 'features' in f:
                self.audio_features_array = f['features'][:]  # (K, 1024)
        
        # Generate video IDs based on min modality length
        num_videos = min([
            len(self.video_features_array) if self.video_features_array is not None else float('inf'),
            len(self.image_features_array) if self.image_features_array is not None else float('inf'),
            len(self.text_features_array) if self.text_features_array is not None else float('inf'),
            len(self.audio_features_array) if self.audio_features_array is not None else float('inf'),
        ])
        
        if num_videos == float('inf'):
            print("✗ No features loaded!")
            return
        
        self.video_ids = [f'video{i}' for i in range(num_videos)]
        print(f"Found {len(self.video_ids)} videos with all 4 modalities")
        
        if len(self.video_ids) == 0:
            print(f"⚠ Warning: No videos found")
            return
        
        # Load all features into memory for fast access
        for vid in tqdm(self.video_ids, desc="Loading features"):
            self.video_features[vid] = {
                'video': self._load_video_feature(vid),
                'image': self._load_image_feature(vid),
                'text': self._load_text_feature(vid),
                'audio': self._load_audio_feature(vid)
            }
    
    def _load_video_feature(self, vid):
        """Load video feature from preloaded array by video ID index."""
        try:
            vid_idx = int(vid.replace('video', ''))
            if self.video_features_array is not None and vid_idx < len(self.video_features_array):
                return self.video_features_array[vid_idx]
        except Exception as e:
            pass
        return None
    
    def _load_image_feature(self, vid):
        """Load image feature from preloaded array by video ID index."""
        try:
            vid_idx = int(vid.replace('video', ''))
            if self.image_features_array is not None and vid_idx < len(self.image_features_array):
                return self.image_features_array[vid_idx]
        except Exception as e:
            pass
        return None
    
    def _load_text_feature(self, vid):
        """Load text feature from preloaded array by video ID index."""
        try:
            vid_idx = int(vid.replace('video', ''))
            if self.text_features_array is not None and vid_idx < len(self.text_features_array):
                return self.text_features_array[vid_idx]
        except Exception as e:
            pass
        return None
    
    def _load_audio_feature(self, vid):
        """Load audio feature from preloaded array by video ID index."""
        try:
            vid_idx = int(vid.replace('video', ''))
            if self.audio_features_array is not None and vid_idx < len(self.audio_features_array):
                return self.audio_features_array[vid_idx]
        except Exception as e:
            pass
        return None
    
    def get_feature(self, video_id, modality):
        """Get specific modality feature for a video."""
        return self.video_features.get(video_id, {}).get(modality)
    
    def has_feature(self, video_id, modality):
        """Check if video has a specific modality feature."""
        feat = self.get_feature(video_id, modality)
        return feat is not None


# ─── Retrieval Functions ──────────────────────────────────────────────────────

def cosine_similarity(a, b):
    """Cosine similarity between two vectors."""
    if a is None or b is None:
        return 0.0
    # Ensure 1D
    a = a.flatten()
    b = b.flatten()
    
    # Handle dimension mismatch by padding/truncating
    if len(a) != len(b):
        min_len = min(len(a), len(b))
        a = a[:min_len]
        b = b[:min_len]
    
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return np.dot(a, b) / (norm_a * norm_b)

def retrieve(query_embedding, weights, db, top_k=10, query_modality='text'):
    """
    Retrieve top-k videos using weighted multimodal fusion.
    
    Args:
        query_embedding: CLIP text embedding (512,) - used for text/image similarity
        weights: [w_video, w_image, w_text, w_audio]
        db: FeatureDatabase instance
        top_k: number of results to return
        query_modality: which modality space to project query into
    
    Returns:
        List of (video_id, score_dict) tuples, ranked by score
    """
    scores = {}
    
    for vid in db.video_ids:
        # Compute similarity in each modality space
        sims = {}
        
        # Video similarity
        video_feat = db.get_feature(vid, 'video')
        if video_feat is not None:
            # Project query to video space (simple: use query as-is, similarity handles mismatch)
            sims['video'] = cosine_similarity(query_embedding, video_feat)
        else:
            sims['video'] = 0.0
        
        # Image similarity (CLIP text-to-image)
        image_feat = db.get_feature(vid, 'image')
        if image_feat is not None:
            sims['image'] = cosine_similarity(query_embedding, image_feat)
        else:
            sims['image'] = 0.0
        
        # Text similarity (CLIP text-to-text)
        text_feat = db.get_feature(vid, 'text')
        if text_feat is not None:
            sims['text'] = cosine_similarity(query_embedding, text_feat)
        else:
            sims['text'] = 0.0
        
        # Audio similarity
        audio_feat = db.get_feature(vid, 'audio')
        if audio_feat is not None:
            sims['audio'] = cosine_similarity(query_embedding, audio_feat)
        else:
            sims['audio'] = 0.0
        
        # Weighted fusion
        final_score = (
            weights[0] * sims['video'] +
            weights[1] * sims['image'] +
            weights[2] * sims['text'] +
            weights[3] * sims['audio']
        )
        
        scores[vid] = {
            'final_score': final_score,
            'video_sim': sims['video'],
            'image_sim': sims['image'],
            'text_sim': sims['text'],
            'audio_sim': sims['audio']
        }
    
    # Rank by final score
    ranked = sorted(scores.items(), key=lambda x: x[1]['final_score'], reverse=True)
    
    return ranked[:top_k]


# ─── Evaluation Metrics ───────────────────────────────────────────────────────

def compute_rank(ranked_results, target_video_id):
    """Find rank of target video in results (1-indexed)."""
    for rank, (vid, score_dict) in enumerate(ranked_results, start=1):
        if vid == target_video_id:
            return rank
    return len(ranked_results) + 1  # Not found

def recall_at_k(ranked_results, target_video_id, k):
    """Returns 1 if target is in top-k, else 0."""
    top_k_videos = [vid for vid, _ in ranked_results[:k]]
    return 1 if target_video_id in top_k_videos else 0

def reciprocal_rank(ranked_results, target_video_id):
    """Reciprocal rank (1/rank)."""
    rank = compute_rank(ranked_results, target_video_id)
    return 1.0 / rank

def evaluate_retrieval(queries, db, weights, top_k=10):
    """
    Evaluate retrieval on a set of queries.
    
    Returns:
        Dictionary with metrics
    """
    metrics = {
        'recall@1': [],
        'recall@5': [],
        'recall@10': [],
        'reciprocal_ranks': [],
        'ranks': []
    }
    
    for query in tqdm(queries, desc="Evaluating"):
        query_emb = query['embedding']  # Assume preloaded
        target_vid = query['source_video']
        
        # Retrieve
        results = retrieve(query_emb, weights, db, top_k=top_k)
        
        # Compute metrics
        rank = compute_rank(results, target_vid)
        metrics['ranks'].append(rank)
        metrics['reciprocal_ranks'].append(1.0 / rank)
        metrics['recall@1'].append(recall_at_k(results, target_vid, 1))
        metrics['recall@5'].append(recall_at_k(results, target_vid, 5))
        metrics['recall@10'].append(recall_at_k(results, target_vid, 10))
    
    # Aggregate
    return {
        'mean_reciprocal_rank': np.mean(metrics['reciprocal_ranks']),
        'recall@1': np.mean(metrics['recall@1']),
        'recall@5': np.mean(metrics['recall@5']),
        'recall@10': np.mean(metrics['recall@10']),
        'median_rank': np.median(metrics['ranks'])
    }


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Initializing feature database...")
    db = FeatureDatabase()
    
    print(f"\nLoaded {len(db.video_ids)} videos")
    
    if len(db.video_ids) == 0:
        print("✗ No videos loaded! Check your .h5 file paths.")
        exit(1)
    
    # Check first video
    first_vid = db.video_ids[0]
    print(f"\nChecking features for {first_vid}:")
    for mod in ['video', 'image', 'text', 'audio']:
        feat = db.get_feature(first_vid, mod)
        if feat is not None:
            print(f"  {mod}: shape {feat.shape}")
        else:
            print(f"  {mod}: NOT FOUND")
    
    # Test retrieval with uniform weights
    test_query = np.random.randn(512)
    uniform_weights = [0.25, 0.25, 0.25, 0.25]
    
    print("\nTesting retrieval with uniform weights...")
    results = retrieve(test_query, uniform_weights, db, top_k=5)
    
    print("\nTop 5 results:")
    for rank, (vid, score_dict) in enumerate(results, start=1):
        print(f"  {rank}. {vid} (score: {score_dict['final_score']:.3f})")
    
    print("\n✓ Retrieval engine ready!")