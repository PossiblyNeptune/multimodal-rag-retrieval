"""
Train Meta-Learner
==================
Trains the ConfidencePredictor on the generated queries.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import sys
sys.path.append('.')

from models.meta_learner import ConfidencePredictor, WeightPredictionLoss, query_type_to_onehot

# ─── Paths ────────────────────────────────────────────────────────────────────
QUERIES_DIR = 'queries'
CHECKPOINTS_DIR = 'checkpoints'
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

# ─── Hyperparameters ──────────────────────────────────────────────────────────
BATCH_SIZE = 64
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ─── Dataset ──────────────────────────────────────────────────────────────────
class QueryDataset(Dataset):
    """Dataset for query-weight pairs."""
    
    def __init__(self, queries_file, embeddings_file, id_to_idx_file):
        # Load queries
        with open(queries_file, 'r') as f:
            self.queries = json.load(f)
        
        # Load embeddings
        self.embeddings = np.load(embeddings_file)
        
        # Load ID to index mapping
        with open(id_to_idx_file, 'r') as f:
            self.id_to_idx = json.load(f)
    
    def __len__(self):
        return len(self.queries)
    
    def __getitem__(self, idx):
        query = self.queries[idx]
        
        # Get embedding
        emb_idx = self.id_to_idx[query['query_id']]
        query_emb = self.embeddings[emb_idx]
        
        # Get query type one-hot
        query_type = query_type_to_onehot(query['query_type'])
        
        # Get oracle weights (empirical ground truth)
        gt_weights = np.array(query['oracle_weights'], dtype=np.float32)
        
        return {
            'query_id': query['query_id'],
            'query_emb': torch.FloatTensor(query_emb),
            'query_type': query_type,
            'gt_weights': torch.FloatTensor(gt_weights),
            'source_video': query['source_video'],
            'source_modality': query['source_modality']
        }

# ─── Training Loop ────────────────────────────────────────────────────────────
def train_epoch(model, dataloader, optimizer, loss_fn, device):
    """Train for one epoch."""
    model.train()
    epoch_loss = 0
    epoch_mse = 0
    epoch_kl = 0
    
    for batch in tqdm(dataloader, desc="Training", leave=False):
        query_emb = batch['query_emb'].to(device)
        query_type = batch['query_type'].to(device)
        gt_weights = batch['gt_weights'].to(device)
        
        # Forward pass
        pred_weights = model(query_emb, query_type)
        
        # Compute loss
        total_loss, mse, kl = loss_fn(pred_weights, gt_weights)
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Accumulate metrics
        epoch_loss += total_loss.item()
        epoch_mse += mse.item()
        epoch_kl += kl.item()
    
    n = len(dataloader)
    return epoch_loss / n, epoch_mse / n, epoch_kl / n

def validate(model, dataloader, loss_fn, device):
    """Validate on validation set."""
    model.eval()
    val_loss = 0
    val_mse = 0
    val_kl = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            query_emb = batch['query_emb'].to(device)
            query_type = batch['query_type'].to(device)
            gt_weights = batch['gt_weights'].to(device)
            
            pred_weights = model(query_emb, query_type)
            total_loss, mse, kl = loss_fn(pred_weights, gt_weights)
            
            val_loss += total_loss.item()
            val_mse += mse.item()
            val_kl += kl.item()
    
    n = len(dataloader)
    return val_loss / n, val_mse / n, val_kl / n

# ─── Main Training ────────────────────────────────────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    
    # Load datasets
    print("\nLoading datasets...")
    train_dataset = QueryDataset(
        os.path.join(QUERIES_DIR, 'train_queries.json'),
        os.path.join(QUERIES_DIR, 'query_embeddings.npy'),
        os.path.join(QUERIES_DIR, 'query_id_to_idx.json')
    )
    
    val_dataset = QueryDataset(
        os.path.join(QUERIES_DIR, 'val_queries.json'),
        os.path.join(QUERIES_DIR, 'query_embeddings.npy'),
        os.path.join(QUERIES_DIR, 'query_id_to_idx.json')
    )
    
    print(f"Train: {len(train_dataset)} queries")
    print(f"Val:   {len(val_dataset)} queries")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Create model
    print("\nInitializing model...")
    model = ConfidencePredictor().to(DEVICE)
    print(model)
    
    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = WeightPredictionLoss()
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Training loop
    print("\nTraining...")
    best_val_loss = float('inf')
    training_history = []
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        
        # Train
        train_loss, train_mse, train_kl = train_epoch(
            model, train_loader, optimizer, loss_fn, DEVICE
        )
        
        # Validate
        val_loss, val_mse, val_kl = validate(model, val_loader, loss_fn, DEVICE)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Log
        print(f"  Train Loss: {train_loss:.4f} (MSE: {train_mse:.4f}, KL: {train_kl:.4f})")
        print(f"  Val Loss:   {val_loss:.4f} (MSE: {val_mse:.4f}, KL: {val_kl:.4f})")
        
        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_mse': train_mse,
            'train_kl': train_kl,
            'val_loss': val_loss,
            'val_mse': val_mse,
            'val_kl': val_kl
        })
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, os.path.join(CHECKPOINTS_DIR, 'best_model.pth'))
            print(f"  ✓ Saved best model (val_loss: {val_loss:.4f})")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, os.path.join(CHECKPOINTS_DIR, f'checkpoint_epoch_{epoch + 1}.pth'))
    
    # Save training history
    with open(os.path.join(CHECKPOINTS_DIR, 'training_history.json'), 'w') as f:
        json.dump(training_history, f, indent=2)
    
    print("\n✓ Training complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()