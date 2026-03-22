"""
V2 Training: End-to-End Retrieval-Optimized Modal Weight Prediction
=====================================================================
Trains a weight predictor directly on retrieval performance (InfoNCE loss)
instead of MSE against static labels.

3 modalities only: video, image, text (audio dropped).
Modality-aware input. Learnable temperature softmax for sharp weights.
Mixed multi-video queries for harder training signal.

Usage:
    python src/v2_train.py
"""

import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import clip
from tqdm import tqdm
import sys
import time

# ==================== CONFIGURATION ====================

MODALITIES = ['video_caption', 'image_caption', 'text_caption']
MODALITY_NAMES = ['video', 'image', 'text']
NUM_MODALITIES = 3

# Official fixed split by MSR-VTT-style index ranges
# Train: video0..video6512 (6513 videos)
# Val:   video6513..video7009 (497 videos)
# Test:  video7010..video9999 (2990 videos)
TRAIN_ID_MIN, TRAIN_ID_MAX = 0, 6512
VAL_ID_MIN, VAL_ID_MAX = 6513, 7009
TEST_ID_MIN, TEST_ID_MAX = 7010, 9999

# Training
EPOCHS = 150
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 25
EMBEDDING_NOISE_STD = 0.15       # Gaussian noise on query embeddings during training
MIXED_QUERY_RATIO = 0.5          # Fraction of training batches using mixed multi-video queries
MIXED_QUERY_COUNT = 3            # Number of videos to mix per compound query
INFONCE_TEMPERATURE = 0.05       # Temperature for InfoNCE loss (lower = harder)
INIT_WEIGHT_TEMPERATURE = 0.1    # Initial temperature for weight softmax (sharp)
ENTROPY_REG_WEIGHT = 0.15        # Penalty for low-entropy (collapsed) weights
MIN_WEIGHT_FLOOR = 0.05          # Minimum weight per modality (prevents 0/1 collapse)

# Paths
CAPTIONS_PATH = 'captions/generated_captions.json'
OUTPUT_MODEL_PATH = 'src/trained_model.pt'
OUTPUT_RESULTS_PATH = 'queries/training_results.json'

# ==================== SETUP ====================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")
print(f"Modalities: {MODALITY_NAMES} ({NUM_MODALITIES})")

# ==================== LOAD DATA ====================

print("\nLoading captions...")
with open(CAPTIONS_PATH, 'r') as f:
    captions_data = json.load(f)

# Filter to videos with all 3 captions
valid_videos = {}
for vid, caps in captions_data.items():
    if all(caps.get(k) for k in MODALITIES):
        valid_videos[vid] = caps

sorted_video_ids = sorted(valid_videos.keys())
num_videos = len(sorted_video_ids)
vid_to_idx = {vid: idx for idx, vid in enumerate(sorted_video_ids)}
idx_to_vid = {idx: vid for vid, idx in vid_to_idx.items()}

print(f"Videos with all 3 captions: {num_videos}")

# ==================== VIDEO-LEVEL SPLIT ====================

print("\nSplitting with fixed index ranges (official protocol)...")

def parse_video_id(vid):
    # Expected format: video1234
    return int(vid.replace('video', ''))

train_vids = [v for v in sorted_video_ids if TRAIN_ID_MIN <= parse_video_id(v) <= TRAIN_ID_MAX]
val_vids = [v for v in sorted_video_ids if VAL_ID_MIN <= parse_video_id(v) <= VAL_ID_MAX]
test_vids = [v for v in sorted_video_ids if TEST_ID_MIN <= parse_video_id(v) <= TEST_ID_MAX]

train_indices = [vid_to_idx[v] for v in train_vids]
val_indices = [vid_to_idx[v] for v in val_vids]
test_indices = [vid_to_idx[v] for v in test_vids]

print(f"Train: {len(train_vids)} | Val: {len(val_vids)} | Test: {len(test_vids)}")
print(f"Ranges: Train video{TRAIN_ID_MIN}-video{TRAIN_ID_MAX}, "
    f"Val video{VAL_ID_MIN}-video{VAL_ID_MAX}, "
    f"Test video{TEST_ID_MIN}-video{TEST_ID_MAX}")

# ==================== PRECOMPUTE CLIP EMBEDDINGS ====================

print("\nLoading CLIP...")
clip_model, _ = clip.load("ViT-B/32", device=device)

print("Encoding all captions with CLIP (done once, frozen)...")
# Shape per modality: (num_videos, 512)
db_embeddings = {}

for mod in MODALITIES:
    mod_name = mod.replace('_caption', '')
    print(f"  Encoding {mod_name}...")
    texts = [valid_videos[vid][mod] for vid in sorted_video_ids]
    
    all_embs = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        tokens = clip.tokenize(batch, truncate=True).to(device)
        with torch.no_grad():
            embs = clip_model.encode_text(tokens)
            embs = F.normalize(embs, p=2, dim=-1)
            all_embs.append(embs)
    
    db_embeddings[mod] = torch.cat(all_embs, dim=0).float()  # (num_videos, 512)
    print(f"    Shape: {db_embeddings[mod].shape}")

# Precompute full similarity matrices: (num_videos, num_videos) per modality
# sim_matrices[mod][i, j] = cosine_sim(video_i's caption, video_j's caption) in that modality
print("\nPrecomputing similarity matrices...")
sim_matrices = {}
for mod in MODALITIES:
    mod_name = mod.replace('_caption', '')
    with torch.no_grad():
        sim = torch.mm(db_embeddings[mod], db_embeddings[mod].t())  # (N, N)
    sim_matrices[mod] = sim.to(device)
    print(f"  {mod_name}: {sim.shape}")

print("Done! All embeddings and similarities are frozen.")

# ==================== MODEL ====================

class ModalWeightPredictorV2(nn.Module):
    """
    Predicts per-query modal weights from a CLIP text embedding + modality indicator.
    
    Input: query_embedding (512) + modality_onehot (3) = 515
    Output: 3 weights summing to 1.0 via temperature-scaled softmax
    """
    def __init__(self, embedding_dim=512, num_modalities=NUM_MODALITIES):
        super().__init__()
        input_dim = embedding_dim + num_modalities
        
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, num_modalities)
        
        self.dropout = nn.Dropout(0.3)
        
        # Learnable temperature — initialized low for sharp distributions
        # log scale to keep it positive
        self.log_temperature = nn.Parameter(torch.tensor(np.log(INIT_WEIGHT_TEMPERATURE)))
    
    def forward(self, query_embedding, modality_onehot):
        """
        Args:
            query_embedding: (batch, 512) CLIP embedding
            modality_onehot: (batch, 3) one-hot indicating query modality
        Returns:
            weights: (batch, 3) weights summing to 1.0
        """
        x = torch.cat([query_embedding, modality_onehot], dim=1)  # (batch, 515)
        
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        logits = self.fc3(x)  # (batch, 3)
        
        temperature = torch.exp(self.log_temperature).clamp(min=0.01, max=2.0)
        raw_weights = F.softmax(logits / temperature, dim=1)
        
        # Mix with uniform to enforce minimum weight floor
        # Each modality gets at least MIN_WEIGHT_FLOOR
        epsilon = NUM_MODALITIES * MIN_WEIGHT_FLOOR  # e.g. 3 * 0.05 = 0.15
        uniform = torch.ones_like(raw_weights) / NUM_MODALITIES
        weights = (1 - epsilon) * raw_weights + epsilon * uniform
        
        return weights
    
    @property
    def temperature(self):
        return torch.exp(self.log_temperature).item()

# ==================== DATASET ====================

class RetrievalDataset(Dataset):
    """
    Each sample: (video_index, modality_index)
    The query is that video's caption in that modality.
    """
    def __init__(self, video_indices, num_modalities=NUM_MODALITIES):
        self.samples = []
        for vid_idx in video_indices:
            for mod_idx in range(num_modalities):
                self.samples.append((vid_idx, mod_idx))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        vid_idx, mod_idx = self.samples[idx]
        return vid_idx, mod_idx

# ==================== TRAINING FUNCTIONS ====================

def compute_retrieval_scores(weights, query_indices, all_vid_indices=None):
    """
    Compute weighted similarity scores for a batch of queries against all db videos.
    
    Args:
        weights: (batch, 3) predicted modal weights
        query_indices: (batch,) video indices for the queries
        all_vid_indices: which db videos to score against (None = all)
    
    Returns:
        scores: (batch, num_db_videos) weighted similarity scores
    """
    batch_size = weights.shape[0]
    n_db = num_videos if all_vid_indices is None else len(all_vid_indices)
    
    scores = torch.zeros(batch_size, n_db, device=device)
    
    for mod_idx, mod in enumerate(MODALITIES):
        # sim_matrices[mod] is (N, N)
        # query_indices selects rows, all columns are db videos
        if all_vid_indices is None:
            sim_slice = sim_matrices[mod][query_indices]  # (batch, N)
        else:
            sim_slice = sim_matrices[mod][query_indices][:, all_vid_indices]  # (batch, n_db)
        
        scores += weights[:, mod_idx:mod_idx+1] * sim_slice
    
    return scores


def add_noise_to_queries(query_indices, modality_indices, noise_std=EMBEDDING_NOISE_STD):
    """
    Get query embeddings with Gaussian noise added (simulates paraphrasing).
    Returns noisy embeddings and modality one-hots.
    """
    batch_size = len(query_indices)
    
    # Gather query embeddings
    query_embs = torch.zeros(batch_size, 512, device=device)
    for i, (vid_idx, mod_idx) in enumerate(zip(query_indices, modality_indices)):
        mod = MODALITIES[mod_idx]
        query_embs[i] = db_embeddings[mod][vid_idx]
    
    # Add noise
    if noise_std > 0:
        noise = torch.randn_like(query_embs) * noise_std
        query_embs = F.normalize(query_embs + noise, p=2, dim=-1)
    
    # Modality one-hot
    mod_onehot = torch.zeros(batch_size, NUM_MODALITIES, device=device)
    for i, mod_idx in enumerate(modality_indices):
        mod_onehot[i, mod_idx] = 1.0
    
    return query_embs, mod_onehot


def train_step_single(model, batch_vid_indices, batch_mod_indices):
    """
    Single-video query training step.
    Each query targets one video. Loss = InfoNCE (cross-entropy over video scores).
    """
    query_embs, mod_onehot = add_noise_to_queries(batch_vid_indices, batch_mod_indices)
    
    # Predict weights
    weights = model(query_embs, mod_onehot)  # (batch, 3)
    
    # Compute scores against ALL db videos
    scores = compute_retrieval_scores(weights, batch_vid_indices)  # (batch, N)
    
    # InfoNCE loss: target video should score highest
    # Scale scores to make softmax sharper
    logits = scores / INFONCE_TEMPERATURE
    targets = torch.tensor(batch_vid_indices, device=device, dtype=torch.long)
    
    loss = F.cross_entropy(logits, targets)
    
    # Entropy regularization: penalize collapsed weight distributions
    # H(w) = -Σ w_i * log(w_i), maximize entropy → minimize -H(w)
    weight_entropy = -(weights * torch.log(weights + 1e-8)).sum(dim=1).mean()
    max_entropy = np.log(NUM_MODALITIES)  # = log(3) ≈ 1.099
    entropy_penalty = (max_entropy - weight_entropy) / max_entropy  # normalized [0, 1]
    loss = loss + ENTROPY_REG_WEIGHT * entropy_penalty
    
    return loss, weights


def train_step_mixed(model, all_train_indices):
    """
    Mixed multi-video query training step.
    Sample groups of 3 videos, average their query embeddings, train model to rank all targets highly.
    """
    # Sample random triplets from training set
    n_triplets = BATCH_SIZE // MIXED_QUERY_COUNT
    
    triplet_indices = []
    for _ in range(n_triplets):
        chosen = np.random.choice(all_train_indices, size=MIXED_QUERY_COUNT, replace=False)
        triplet_indices.append(chosen)
    
    # Random modality for each triplet
    mod_indices = np.random.randint(0, NUM_MODALITIES, size=n_triplets)
    
    # Build mixed query embeddings: average the embeddings of the N videos in each group
    mixed_embs = torch.zeros(n_triplets, 512, device=device)
    for i, (triplet, mod_idx) in enumerate(zip(triplet_indices, mod_indices)):
        mod = MODALITIES[mod_idx]
        embs = db_embeddings[mod][triplet]  # (3, 512)
        mixed_embs[i] = embs.mean(dim=0)
    
    # Add noise
    if EMBEDDING_NOISE_STD > 0:
        noise = torch.randn_like(mixed_embs) * EMBEDDING_NOISE_STD
        mixed_embs = F.normalize(mixed_embs + noise, p=2, dim=-1)
    
    # Modality one-hot
    mod_onehot = torch.zeros(n_triplets, NUM_MODALITIES, device=device)
    for i, mod_idx in enumerate(mod_indices):
        mod_onehot[i, mod_idx] = 1.0
    
    # Predict weights
    weights = model(mixed_embs, mod_onehot)  # (n_triplets, 3)
    
    # Compute scores against all db videos
    # We need custom scoring since queries aren't single-video indices
    scores = torch.zeros(n_triplets, num_videos, device=device)
    for mod_idx_w, mod in enumerate(MODALITIES):
        # For mixed queries, compute similarity of the mixed embedding to all db captions
        sim = torch.mm(F.normalize(mixed_embs, p=2, dim=-1), db_embeddings[mod].t())  # (n_triplets, N)
        scores += weights[:, mod_idx_w:mod_idx_w+1] * sim
    
    # Multi-target loss: sum of cross-entropy for each target in the triplet
    # For each triplet, each target video should rank highly
    logits = scores / INFONCE_TEMPERATURE
    
    total_loss = torch.tensor(0.0, device=device)
    for target_pos in range(MIXED_QUERY_COUNT):
        targets = torch.tensor(
            [triplet[target_pos] for triplet in triplet_indices],
            device=device, dtype=torch.long
        )
        total_loss += F.cross_entropy(logits, targets)
    
    total_loss /= MIXED_QUERY_COUNT  # Average over targets
    
    # Entropy regularization
    weight_entropy = -(weights * torch.log(weights + 1e-8)).sum(dim=1).mean()
    max_entropy = np.log(NUM_MODALITIES)
    entropy_penalty = (max_entropy - weight_entropy) / max_entropy
    total_loss = total_loss + ENTROPY_REG_WEIGHT * entropy_penalty
    
    return total_loss, weights


# ==================== VALIDATION ====================

@torch.no_grad()
def evaluate_mrr(model, video_indices, k=10):
    """
    Compute MRR@K on a set of videos using clean (no noise) queries.
    Each video × each modality = one query.
    """
    model.eval()
    
    reciprocal_ranks = []
    
    for vid_idx in video_indices:
        for mod_idx in range(NUM_MODALITIES):
            mod = MODALITIES[mod_idx]
            query_emb = db_embeddings[mod][vid_idx].unsqueeze(0)  # (1, 512)
            
            mod_onehot = torch.zeros(1, NUM_MODALITIES, device=device)
            mod_onehot[0, mod_idx] = 1.0
            
            weights = model(query_emb, mod_onehot)  # (1, 3)
            
            # Score all videos
            scores = torch.zeros(num_videos, device=device)
            for m_idx, m in enumerate(MODALITIES):
                sim = torch.mm(query_emb, db_embeddings[m].t()).squeeze(0)  # (N,)
                scores += weights[0, m_idx] * sim
            
            # Find rank of correct video
            ranked = torch.argsort(scores, descending=True)
            rank = (ranked == vid_idx).nonzero(as_tuple=True)[0].item() + 1
            
            if rank <= k:
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)
    
    return np.mean(reciprocal_ranks)


@torch.no_grad()
def evaluate_baseline_mrr(video_indices, k=10):
    """Compute MRR@K with uniform [1/3, 1/3, 1/3] weights."""
    weight = 1.0 / NUM_MODALITIES
    reciprocal_ranks = []
    
    for vid_idx in video_indices:
        for mod_idx in range(NUM_MODALITIES):
            mod = MODALITIES[mod_idx]
            query_emb = db_embeddings[mod][vid_idx].unsqueeze(0)
            
            scores = torch.zeros(num_videos, device=device)
            for m_idx, m in enumerate(MODALITIES):
                sim = torch.mm(query_emb, db_embeddings[m].t()).squeeze(0)
                scores += weight * sim
            
            ranked = torch.argsort(scores, descending=True)
            rank = (ranked == vid_idx).nonzero(as_tuple=True)[0].item() + 1
            
            if rank <= k:
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)
    
    return np.mean(reciprocal_ranks)


@torch.no_grad()
def compute_full_metrics(model, video_indices, ks=[5, 10, 20], label=""):
    """Compute full retrieval metrics (MRR, Recall, NDCG, Mean Rank) at multiple K values."""
    model.eval()
    
    all_ranks = []
    
    for vid_idx in video_indices:
        for mod_idx in range(NUM_MODALITIES):
            mod = MODALITIES[mod_idx]
            query_emb = db_embeddings[mod][vid_idx].unsqueeze(0)
            
            mod_onehot = torch.zeros(1, NUM_MODALITIES, device=device)
            mod_onehot[0, mod_idx] = 1.0
            
            weights = model(query_emb, mod_onehot)
            
            scores = torch.zeros(num_videos, device=device)
            for m_idx, m in enumerate(MODALITIES):
                sim = torch.mm(query_emb, db_embeddings[m].t()).squeeze(0)
                scores += weights[0, m_idx] * sim
            
            ranked = torch.argsort(scores, descending=True)
            rank = (ranked == vid_idx).nonzero(as_tuple=True)[0].item() + 1
            all_ranks.append(rank)
    
    all_ranks = np.array(all_ranks)
    
    metrics = {}
    for k in ks:
        metrics[f'mrr@{k}'] = float(np.mean([1.0/r if r <= k else 0.0 for r in all_ranks]))
        metrics[f'recall@{k}'] = float(np.mean([1.0 if r <= k else 0.0 for r in all_ranks]))
        ndcg_scores = [1.0/np.log2(r+1) if r <= k else 0.0 for r in all_ranks]
        metrics[f'ndcg@{k}'] = float(np.mean(ndcg_scores))
    
    metrics['mean_rank'] = float(np.mean(all_ranks))
    metrics['median_rank'] = float(np.median(all_ranks))
    
    if label:
        print(f"\n  {label}:")
        for k in ks:
            print(f"    MRR@{k}: {metrics[f'mrr@{k}']:.4f}  Recall@{k}: {metrics[f'recall@{k}']:.4f}  NDCG@{k}: {metrics[f'ndcg@{k}']:.4f}")
        print(f"    Mean Rank: {metrics['mean_rank']:.1f}  Median Rank: {metrics['median_rank']:.1f}")
    
    return metrics


@torch.no_grad()
def compute_full_metrics_baseline(video_indices, ks=[5, 10, 20], label=""):
    """Compute full retrieval metrics with uniform weights."""
    weight = 1.0 / NUM_MODALITIES
    all_ranks = []
    
    for vid_idx in video_indices:
        for mod_idx in range(NUM_MODALITIES):
            mod = MODALITIES[mod_idx]
            query_emb = db_embeddings[mod][vid_idx].unsqueeze(0)
            
            scores = torch.zeros(num_videos, device=device)
            for m_idx, m in enumerate(MODALITIES):
                sim = torch.mm(query_emb, db_embeddings[m].t()).squeeze(0)
                scores += weight * sim
            
            ranked = torch.argsort(scores, descending=True)
            rank = (ranked == vid_idx).nonzero(as_tuple=True)[0].item() + 1
            all_ranks.append(rank)
    
    all_ranks = np.array(all_ranks)
    
    metrics = {}
    for k in ks:
        metrics[f'mrr@{k}'] = float(np.mean([1.0/r if r <= k else 0.0 for r in all_ranks]))
        metrics[f'recall@{k}'] = float(np.mean([1.0 if r <= k else 0.0 for r in all_ranks]))
        ndcg_scores = [1.0/np.log2(r+1) if r <= k else 0.0 for r in all_ranks]
        metrics[f'ndcg@{k}'] = float(np.mean(ndcg_scores))
    
    metrics['mean_rank'] = float(np.mean(all_ranks))
    metrics['median_rank'] = float(np.median(all_ranks))
    
    if label:
        print(f"\n  {label}:")
        for k in ks:
            print(f"    MRR@{k}: {metrics[f'mrr@{k}']:.4f}  Recall@{k}: {metrics[f'recall@{k}']:.4f}  NDCG@{k}: {metrics[f'ndcg@{k}']:.4f}")
        print(f"    Mean Rank: {metrics['mean_rank']:.1f}  Median Rank: {metrics['median_rank']:.1f}")
    
    return metrics


# ==================== MAIN TRAINING LOOP ====================

print("\n" + "="*70)
print("TRAINING: End-to-End Retrieval-Optimized Weight Predictor")
print("="*70)

# Compute baseline MRR for reference
print("\nComputing baseline MRR@10 (uniform weights)...")
baseline_val_mrr = evaluate_baseline_mrr(val_indices, k=10)
baseline_test_mrr = evaluate_baseline_mrr(test_indices, k=10)
print(f"  Baseline Val MRR@10:  {baseline_val_mrr:.4f}")
print(f"  Baseline Test MRR@10: {baseline_test_mrr:.4f}")

# Initialize model
model = ModalWeightPredictorV2().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

# Training dataset
train_dataset = RetrievalDataset(train_indices)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# Training history
history = {
    'train_loss': [],
    'val_mrr': [],
    'best_val_mrr': 0.0,
    'best_epoch': 0,
    'temperature': [],
    'learning_rate': []
}

best_val_mrr = 0.0
patience_counter = 0
best_model_state = None

print(f"\nTraining for up to {EPOCHS} epochs...")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  LR: {LR} (cosine annealing)")
print(f"  Embedding noise: σ={EMBEDDING_NOISE_STD}")
print(f"  Mixed query ratio: {MIXED_QUERY_RATIO}")
print(f"  InfoNCE temperature: {INFONCE_TEMPERATURE}")
print(f"  Initial weight temperature: {INIT_WEIGHT_TEMPERATURE}")
print(f"  Entropy regularization: λ={ENTROPY_REG_WEIGHT}")
print(f"  Minimum weight floor: {MIN_WEIGHT_FLOOR} per modality")
print(f"  Early stopping patience: {EARLY_STOP_PATIENCE}")

start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    epoch_losses = []
    epoch_weights = []
    
    for batch_idx, (batch_vid_indices, batch_mod_indices) in enumerate(train_loader):
        batch_vid_indices = batch_vid_indices.numpy()
        batch_mod_indices = batch_mod_indices.numpy()
        
        optimizer.zero_grad()
        
        # Alternate between single and mixed queries
        use_mixed = np.random.random() < MIXED_QUERY_RATIO
        
        if use_mixed:
            loss, weights = train_step_mixed(model, train_indices)
        else:
            loss, weights = train_step_single(model, batch_vid_indices, batch_mod_indices)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        epoch_losses.append(loss.item())
        epoch_weights.append(weights.detach().cpu().numpy())
    
    scheduler.step()
    
    avg_loss = np.mean(epoch_losses)
    
    # Validation
    val_mrr = evaluate_mrr(model, val_indices, k=10)
    
    # Weight statistics
    all_weights = np.vstack(epoch_weights)
    weight_means = all_weights.mean(axis=0)
    weight_stds = all_weights.std(axis=0)
    
    history['train_loss'].append(avg_loss)
    history['val_mrr'].append(val_mrr)
    history['temperature'].append(model.temperature)
    history['learning_rate'].append(scheduler.get_last_lr()[0])
    
    # Progress
    improvement_over_baseline = ((val_mrr - baseline_val_mrr) / baseline_val_mrr * 100) if baseline_val_mrr > 0 else 0
    
    print(f"Epoch {epoch+1:3d}/{EPOCHS} | Loss: {avg_loss:.4f} | "
          f"Val MRR@10: {val_mrr:.4f} ({improvement_over_baseline:+.1f}% vs baseline) | "
          f"τ: {model.temperature:.4f} | "
          f"weights: [{weight_means[0]:.3f}, {weight_means[1]:.3f}, {weight_means[2]:.3f}] "
          f"± [{weight_stds[0]:.3f}, {weight_stds[1]:.3f}, {weight_stds[2]:.3f}]")
    
    # Early stopping
    if val_mrr > best_val_mrr:
        best_val_mrr = val_mrr
        best_epoch = epoch + 1
        patience_counter = 0
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  ★ New best! Saving model...")
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
            break

training_time = time.time() - start_time
print(f"\nTraining complete in {training_time:.1f}s")
print(f"Best epoch: {best_epoch} with Val MRR@10: {best_val_mrr:.4f}")

# ==================== RESTORE BEST MODEL & EVALUATE ====================

print("\n" + "="*70)
print("FINAL EVALUATION (best model)")
print("="*70)

model.load_state_dict(best_model_state)
model.eval()

# Save model
torch.save(best_model_state, OUTPUT_MODEL_PATH)
print(f"✓ Model saved to {OUTPUT_MODEL_PATH}")

# Full metrics on test set
print("\nTest set metrics:")
test_baseline = compute_full_metrics_baseline(test_indices, label="Baseline [1/3, 1/3, 1/3]")
test_model = compute_full_metrics(model, test_indices, label="V2 Model (learned)")

# Improvement summary
print("\n" + "-"*70)
print("IMPROVEMENT OVER BASELINE:")
print("-"*70)
for metric in ['mrr@5', 'mrr@10', 'mrr@20', 'recall@5', 'recall@10', 'recall@20', 'mean_rank']:
    b = test_baseline[metric]
    m = test_model[metric]
    if metric == 'mean_rank':
        # Lower is better
        pct = ((b - m) / b * 100) if b > 0 else 0
        print(f"  {metric:12s}: {b:.4f} → {m:.4f}  ({pct:+.1f}% improvement)")
    else:
        pct = ((m - b) / b * 100) if b > 0 else 0
        print(f"  {metric:12s}: {b:.4f} → {m:.4f}  ({pct:+.1f}%)")

# Per-modality breakdown
print("\n" + "-"*70)
print("PER-MODALITY TEST RESULTS:")
print("-"*70)

per_modality_results = {}

for mod_idx, mod_name in enumerate(MODALITY_NAMES):
    mod = MODALITIES[mod_idx]
    
    # Model predictions for this modality's queries
    all_ranks_model = []
    all_ranks_baseline = []
    weight_dist = []
    
    for vid_idx in test_indices:
        query_emb = db_embeddings[mod][vid_idx].unsqueeze(0)
        mod_onehot = torch.zeros(1, NUM_MODALITIES, device=device)
        mod_onehot[0, mod_idx] = 1.0
        
        with torch.no_grad():
            weights = model(query_emb, mod_onehot)
        weight_dist.append(weights.cpu().numpy()[0])
        
        # Model scores
        scores_m = torch.zeros(num_videos, device=device)
        scores_b = torch.zeros(num_videos, device=device)
        for m_idx, m in enumerate(MODALITIES):
            sim = torch.mm(query_emb, db_embeddings[m].t()).squeeze(0)
            scores_m += weights[0, m_idx] * sim
            scores_b += (1.0/NUM_MODALITIES) * sim
        
        rank_m = (torch.argsort(scores_m, descending=True) == vid_idx).nonzero(as_tuple=True)[0].item() + 1
        rank_b = (torch.argsort(scores_b, descending=True) == vid_idx).nonzero(as_tuple=True)[0].item() + 1
        all_ranks_model.append(rank_m)
        all_ranks_baseline.append(rank_b)
    
    all_ranks_model = np.array(all_ranks_model)
    all_ranks_baseline = np.array(all_ranks_baseline)
    weight_dist = np.array(weight_dist)
    
    mrr10_m = np.mean([1.0/r if r <= 10 else 0.0 for r in all_ranks_model])
    mrr10_b = np.mean([1.0/r if r <= 10 else 0.0 for r in all_ranks_baseline])
    recall20_m = np.mean(all_ranks_model <= 20)
    recall20_b = np.mean(all_ranks_baseline <= 20)
    
    per_modality_results[mod_name] = {
        'model_mrr@10': float(mrr10_m),
        'baseline_mrr@10': float(mrr10_b),
        'model_recall@20': float(recall20_m),
        'baseline_recall@20': float(recall20_b),
        'model_mean_rank': float(all_ranks_model.mean()),
        'baseline_mean_rank': float(all_ranks_baseline.mean()),
        'mean_weights': weight_dist.mean(axis=0).tolist(),
        'std_weights': weight_dist.std(axis=0).tolist()
    }
    
    imp = ((mrr10_m - mrr10_b) / mrr10_b * 100) if mrr10_b > 0 else 0
    print(f"\n  {mod_name.upper()} queries:")
    print(f"    MRR@10:     {mrr10_b:.4f} → {mrr10_m:.4f}  ({imp:+.1f}%)")
    print(f"    Recall@20:  {recall20_b:.4f} → {recall20_m:.4f}")
    print(f"    Mean Rank:  {all_ranks_baseline.mean():.1f} → {all_ranks_model.mean():.1f}")
    print(f"    Avg weights: [{weight_dist.mean(0)[0]:.3f}, {weight_dist.mean(0)[1]:.3f}, {weight_dist.mean(0)[2]:.3f}]")

# ==================== SAVE RESULTS ====================

print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

results = {
    'metadata': {
        'version': 'v2',
        'modalities': MODALITY_NAMES,
        'num_modalities': NUM_MODALITIES,
        'total_videos': num_videos,
        'train_videos': len(train_indices),
        'val_videos': len(val_indices),
        'test_videos': len(test_indices),
        'split_protocol': 'fixed_index_ranges',
        'split_ranges': {
            'train': [TRAIN_ID_MIN, TRAIN_ID_MAX],
            'val': [VAL_ID_MIN, VAL_ID_MAX],
            'test': [TEST_ID_MIN, TEST_ID_MAX],
        },
        'epochs_trained': best_epoch,
        'training_time_seconds': training_time,
        'embedding_noise_std': EMBEDDING_NOISE_STD,
        'mixed_query_ratio': MIXED_QUERY_RATIO,
        'infonce_temperature': INFONCE_TEMPERATURE,
        'entropy_reg_weight': ENTROPY_REG_WEIGHT,
        'min_weight_floor': MIN_WEIGHT_FLOOR,
        'final_weight_temperature': model.temperature,
        'architecture': '515 -> 256(BN+ReLU) -> 128(BN+ReLU) -> 3(temp-softmax + weight floor)',
    },
    'baseline_metrics': test_baseline,
    'model_metrics': test_model,
    'best_epoch': best_epoch,
    'per_modality_results': per_modality_results,
    'training_history': [
        {
            'epoch': i + 1,
            'train_loss': history['train_loss'][i],
            'val_mrr@10': history['val_mrr'][i],
            'temperature': history['temperature'][i],
            'learning_rate': history['learning_rate'][i],
        }
        for i in range(len(history['train_loss']))
    ],
    'train_videos': [idx_to_vid[i] for i in train_indices],
    'test_videos': [idx_to_vid[i] for i in test_indices],
    'val_videos': [idx_to_vid[i] for i in val_indices],
}

with open(OUTPUT_RESULTS_PATH, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Results saved to {OUTPUT_RESULTS_PATH}")

print("\n" + "="*70)
print("DONE")
print("="*70)
print(f"\nNext steps:")
print(f"  1. python src/3_paraphrase_captions.py  (paraphrase test captions)")
print(f"  2. python src/4_evaluate.py             (full evaluation with mixed queries)")
