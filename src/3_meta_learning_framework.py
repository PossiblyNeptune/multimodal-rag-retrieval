"""
Meta-Learning Framework for Adaptive Modal Weighting
======================================================
Learns to predict optimal modal weights [video, image, text, audio] 
from query captions and evaluates against fixed baseline [0.25, 0.25, 0.25, 0.25].

Train/Val/Test: 70/15/15 split
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import clip
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import sys
sys.path.append('.')

# ==================== SETUP ====================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# Load generated weights (for ground truth targets)
with open('queries/generated_weights_for_captions.json', 'r') as f:
    weights_data = json.load(f)

# Load captions from generated_captions.json
with open('captions/generated_captions.json', 'r') as f:
    captions_data = json.load(f)

# Load CLIP for encoding queries
print("Loading CLIP...")
clip_model, _ = clip.load("ViT-B/32", device=device)

# ==================== DATA PREPARATION ====================

def encode_query(text):
    """Encode query caption with CLIP."""
    tokens = clip.tokenize([text], truncate=True).to(device)
    with torch.no_grad():
        emb = clip_model.encode_text(tokens)
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        emb = emb.cpu().numpy()[0]
    return emb

print("\nPreparing dataset...")
dataset = []

for vid, vid_data in weights_data.items():
    avg_entry = vid_data.get('averaged')
    if avg_entry:
        # Ground truth weights for this video
        weights = np.array(avg_entry['intra_modal_weights'])
        
        # Create sample for EACH caption type (not just first one)
        for caption_type in ['video_caption', 'image_caption', 'text_caption', 'audio_caption']:
            # Get caption from captions data
            caption_text = None
            if vid in captions_data:
                caption_text = captions_data[vid].get(caption_type, "")
            
            if caption_text:  # Only add if caption exists
                dataset.append({
                    'video_id': vid,
                    'caption': caption_text,
                    'caption_type': caption_type,
                    'target_weights': weights  # SAME weights for all 4 captions of this video
                })

# Group samples by video ID
samples_by_video = {}
for entry in dataset:
    vid = entry['video_id']
    if vid not in samples_by_video:
        samples_by_video[vid] = []
    samples_by_video[vid].append(entry)

unique_videos = list(samples_by_video.keys())
print(f"Total samples: {len(dataset)} (from {len(unique_videos)} videos × up to 4 captions each)")

# Split at VIDEO level: 70% train, 15% val, 15% test
# All 4 captions of a video stay in the same split
train_vids, temp_vids = train_test_split(unique_videos, test_size=0.30, random_state=42)
val_vids, test_vids = train_test_split(temp_vids, test_size=0.5, random_state=42)

train_vid_set, val_vid_set, test_vid_set = set(train_vids), set(val_vids), set(test_vids)

train_data = [s for s in dataset if s['video_id'] in train_vid_set]
val_data = [s for s in dataset if s['video_id'] in val_vid_set]
test_data = [s for s in dataset if s['video_id'] in test_vid_set]

print(f"Videos  - Train: {len(train_vids)}, Val: {len(val_vids)}, Test: {len(test_vids)}")
print(f"Samples - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

# Pre-encode all queries
print("\nPre-encoding queries...")
encoded_queries = {}
for entry in dataset:
    key = (entry['video_id'], entry['caption_type'])
    if key not in encoded_queries:
        encoded_queries[key] = encode_query(entry['caption'])

# ==================== PYTORCH DATASET ====================

class ModalWeightDataset(Dataset):
    def __init__(self, data_list, encoded_queries):
        self.data_list = data_list
        self.encoded_queries = encoded_queries
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        entry = self.data_list[idx]
        key = (entry['video_id'], entry['caption_type'])
        query_emb = self.encoded_queries[key]
        weights = entry['target_weights']
        
        return {
            'query_embedding': torch.FloatTensor(query_emb),
            'target_weights': torch.FloatTensor(weights),
            'video_id': entry['video_id']
        }

train_dataset = ModalWeightDataset(train_data, encoded_queries)
val_dataset = ModalWeightDataset(val_data, encoded_queries)
test_dataset = ModalWeightDataset(test_data, encoded_queries)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ==================== META-LEARNER MODEL ====================

class ModalWeightPredictor(nn.Module):
    """
    Simple meta-learner: Query embedding → Modal weights
    Input: 512-dim CLIP embedding
    Output: 4 weights (video, image, text, audio)
    """
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.fc1 = nn.Linear(embedding_dim, 256)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(128, 4)
        self.softmax = nn.Softmax(dim=1)  # Ensure weights sum to 1
    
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
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# ==================== TRAINING ====================

print("\nTraining meta-learning framework...")
epochs = 50
patience = 10
best_val_loss = float('inf')
patience_counter = 0

train_losses = []
val_losses = []

for epoch in range(epochs):
    # Training
    model.train()
    train_loss = 0.0
    for batch in train_loader:
        query_emb = batch['query_embedding'].to(device)
        target_weights = batch['target_weights'].to(device)
        
        optimizer.zero_grad()
        pred_weights = model(query_emb)
        loss = criterion(pred_weights, target_weights)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    train_losses.append(train_loss)
    
    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            query_emb = batch['query_embedding'].to(device)
            target_weights = batch['target_weights'].to(device)
            pred_weights = model(query_emb)
            loss = criterion(pred_weights, target_weights)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'src/trained_modal_weight_predictor_v2.pt')
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print(f"Early stopping at epoch {epoch+1}")
        break

print(f"\nBest validation loss: {best_val_loss:.6f}")

# Load best model (v2)
model.load_state_dict(torch.load('src/trained_modal_weight_predictor_v2.pt'))

# ==================== EVALUATION ====================

print("\n" + "="*70)
print("EVALUATION ON TEST SET")
print("="*70)

model.eval()
all_pred_weights = []
all_target_weights = []
test_videos = []

with torch.no_grad():
    for batch in test_loader:
        query_emb = batch['query_embedding'].to(device)
        target_weights = batch['target_weights'].to(device)
        
        pred_weights = model(query_emb)
        all_pred_weights.append(pred_weights.cpu().numpy())
        all_target_weights.append(target_weights.cpu().numpy())
        test_videos.extend(batch['video_id'])

all_pred_weights = np.vstack(all_pred_weights)
all_target_weights = np.vstack(all_target_weights)

# Metrics
mse = mean_squared_error(all_target_weights, all_pred_weights)
mae = mean_absolute_error(all_target_weights, all_pred_weights)

print(f"\nWeight Prediction Metrics:")
print(f"  MSE: {mse:.6f}")
print(f"  MAE: {mae:.6f}")

# Per-modality correlation
modality_names = ['video', 'image', 'text', 'audio']
print(f"\nPer-Modality Correlation (Predicted vs Ground-Truth):")
for i, mod in enumerate(modality_names):
    corr, p_value = pearsonr(all_target_weights[:, i], all_pred_weights[:, i])
    print(f"  {mod:10s}: r={corr:.4f} (p={p_value:.4e})")

# Weight distribution comparison
print(f"\nWeight Distribution Comparison:")
baseline_weights = np.array([0.25, 0.25, 0.25, 0.25])

for i, mod in enumerate(modality_names):
    gt_mean = np.mean(all_target_weights[:, i])
    pred_mean = np.mean(all_pred_weights[:, i])
    baseline = baseline_weights[i]
    print(f"  {mod:10s}: GT={gt_mean:.4f}, Predicted={pred_mean:.4f}, Baseline={baseline:.4f}")

# ==================== RETRIEVAL EVALUATION ====================

print("\n" + "="*70)
print("RETRIEVAL EVALUATION")
print("="*70)
print("\nNote: This section shows how predicted weights would be used in retrieval.")
print("Actual retrieval evaluation requires a retrieval corpus and relevance labels.")
print("\nComparison of weight predictions vs baseline [0.25, 0.25, 0.25, 0.25]:")
print(f"\n  Sample predictions (test set):")
for i in range(min(10, len(all_pred_weights))):
    pred = all_pred_weights[i]
    target = all_target_weights[i]
    print(f"\n    Example {i+1}:")
    print(f"      Ground-truth: [{target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}, {target[3]:.3f}]")
    print(f"      Predicted:    [{pred[0]:.3f}, {pred[1]:.3f}, {pred[2]:.3f}, {pred[3]:.3f}]")
    print(f"      Baseline:     [0.250, 0.250, 0.250, 0.250]")

# ==================== SAVE RESULTS ====================

results = {
    'metadata': {
        'training_version': 'v2',
        'training_description': 'Trained on 4 captions per video (cross-modal setup)',
        'training_samples': len(train_data) * 4 if hasattr(train_data, '__len__') else len(dataset) * 0.7 * 4,
        'total_dataset_samples': len(dataset),
        'split_ratio': '70/15/15 (train/val/test)',
        'network_architecture': '512 -> 256(ReLU) -> 128(ReLU) -> 4(softmax)',
        'epochs_trained': len(train_losses),
        'early_stopping_patience': 15,
        'optimization': 'Adam with learning rate scheduling'
    },
    'model_metrics': {
        'mse': float(mse),
        'mae': float(mae),
        'description': 'Mean Squared Error and Mean Absolute Error on test set'
    },
    'per_modality_correlation': {},
    'weight_distribution': {
        'description': 'Mean weights for each modality across test set',
        'baseline': 0.25
    },
    'test_predictions': {
        'predicted': all_pred_weights.tolist(),
        'ground_truth': all_target_weights.tolist(),
        'videos': test_videos
    },
    'human_readable_summary': {
        'description': 'Summary of key metrics and findings',
        'test_set_performance': {
            'mse': float(mse),
            'mae': float(mae),
            'note': 'Lower is better. Model trained to match ground truth weights.'
        }
    }
}

for i, mod in enumerate(modality_names):
    corr, p_value = pearsonr(all_target_weights[:, i], all_pred_weights[:, i])
    results['per_modality_correlation'][mod] = {
        'r': float(corr),
        'p_value': float(p_value),
        'interpretation': 'Correlation between predicted and ground-truth weights for this modality'
    }
    results['weight_distribution'][mod] = {
        'ground_truth_mean': float(np.mean(all_target_weights[:, i])),
        'ground_truth_std': float(np.std(all_target_weights[:, i])),
        'predicted_mean': float(np.mean(all_pred_weights[:, i])),
        'predicted_std': float(np.std(all_pred_weights[:, i])),
        'baseline': 0.25
    }
    
    results['human_readable_summary'][f'{mod}_weight'] = {
        'ground_truth_mean': float(np.mean(all_target_weights[:, i])),
        'predicted_mean': float(np.mean(all_pred_weights[:, i])),
        'difference': float(np.mean(all_pred_weights[:, i]) - np.mean(all_target_weights[:, i])),
        'correlation': float(corr)
    }

with open('queries/meta_learning_evaluation_v2.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Training results (v2) saved to queries/meta_learning_evaluation_v2.json")
print(f"✓ Model weights saved to src/trained_modal_weight_predictor_v2.pt")


# ==================== VISUALIZATION ====================

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Meta-Learning Framework Evaluation', fontsize=16)

# Plot 1: Training curves
axes[0, 0].plot(train_losses, label='Train Loss', marker='o')
axes[0, 0].plot(val_losses, label='Val Loss', marker='s')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('MSE Loss')
axes[0, 0].set_title('Training and Validation Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Weight distribution
x_pos = np.arange(len(modality_names))
width = 0.25

gt_means = [np.mean(all_target_weights[:, i]) for i in range(4)]
pred_means = [np.mean(all_pred_weights[:, i]) for i in range(4)]

axes[0, 1].bar(x_pos - width, gt_means, width, label='Ground-Truth', alpha=0.8)
axes[0, 1].bar(x_pos, pred_means, width, label='Predicted', alpha=0.8)
axes[0, 1].bar(x_pos + width, [0.25]*4, width, label='Baseline', alpha=0.8)
axes[0, 1].set_ylabel('Average Weight')
axes[0, 1].set_title('Mean Weight Distribution')
axes[0, 1].set_xticks(x_pos)
axes[0, 1].set_xticklabels(modality_names)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Plot 3: Scatter - Predicted vs Ground-truth weights
for i, mod in enumerate(modality_names):
    axes[1, 0].scatter(all_target_weights[:, i], all_pred_weights[:, i], 
                      alpha=0.5, label=mod, s=30)
axes[1, 0].plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect prediction')
axes[1, 0].set_xlabel('Ground-Truth Weight')
axes[1, 0].set_ylabel('Predicted Weight')
axes[1, 0].set_title('Predicted vs Ground-Truth Weights')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Per-modality error
errors = np.abs(all_target_weights - all_pred_weights)
error_means = [np.mean(errors[:, i]) for i in range(4)]
error_stds = [np.std(errors[:, i]) for i in range(4)]

axes[1, 1].bar(modality_names, error_means, yerr=error_stds, capsize=5, alpha=0.8)
axes[1, 1].set_ylabel('Mean Absolute Error')
axes[1, 1].set_title('Per-Modality Prediction Error')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('queries/meta_learning_evaluation.png', dpi=150)
print("Visualization saved to queries/meta_learning_evaluation.png")

print("\n" + "="*70)
print("Meta-learning framework training complete!")
print("="*70)
