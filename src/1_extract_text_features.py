import torch
import torch.nn.functional as F
import numpy as np
import h5py
import json
from pathlib import Path
from tqdm import tqdm
import clip

# Configuration
ANNOTATION_FILE = "annotation/MSR_VTT.json"
OUTPUT_FILE = "features/text_features.h5"
BATCH_SIZE = 128  # Process 128 captions at a time
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_captions(annotation_file):
    """Load captions from MSR_VTT.json and organize by video ID"""
    with open(annotation_file, 'r') as f:
        data = json.load(f)
    
    # Create mapping: video_id -> list of captions
    video_captions = {}
    
    for annotation in data['annotations']:
        video_id = annotation['image_id']  # e.g., "video0"
        caption = annotation['caption']
        
        if video_id not in video_captions:
            video_captions[video_id] = []
        
        video_captions[video_id].append(caption)
    
    return video_captions

def extract_text_features(model, captions):
    """Extract features for a batch of text captions"""
    # Tokenize captions
    text_tokens = clip.tokenize(captions, truncate=True).to(DEVICE)
    
    # Extract features
    with torch.no_grad():
        features = model.encode_text(text_tokens)  # [batch, 512]
    
    # CRITICAL: Normalize features
    features = F.normalize(features, p=2, dim=-1)
    
    return features.cpu().numpy()

def verify_normalization(features):
    """Verify features are L2-normalized"""
    norms = np.linalg.norm(features, axis=1)
    mean_norm = norms.mean()
    max_deviation = np.abs(norms - 1.0).max()
    
    print(f"\nNormalization check:")
    print(f"  Mean norm: {mean_norm:.6f} (should be 1.0)")
    print(f"  Max deviation: {max_deviation:.6f} (should be < 1e-4)")
    
    if max_deviation < 1e-4:
        print("  ✓ Features are properly normalized")
    else:
        print("  ✗ WARNING: Features may not be normalized!")

def main():
    # Create output directory
    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Device: {DEVICE}")
    print("Loading CLIP model...")
    
    # Load CLIP model
    model, _ = clip.load("ViT-B/32", device=DEVICE)
    model.eval()
    
    print("CLIP model loaded!")
    
    # Load captions
    print(f"Loading captions from {ANNOTATION_FILE}...")
    video_captions = load_captions(ANNOTATION_FILE)
    
    # Sort video IDs (video0, video1, ..., video9999)
    video_ids = sorted(video_captions.keys(), key=lambda x: int(x.replace('video', '')))
    print(f"Found captions for {len(video_ids)} videos")
    
    # Get first caption for each video
    captions = []
    for video_id in video_ids:
        # Use first caption (or empty string if no captions)
        caption = video_captions[video_id][0] if video_captions[video_id] else ""
        captions.append(caption)
    
    # Extract features in batches
    all_features = []
    
    for i in tqdm(range(0, len(captions), BATCH_SIZE), desc="Extracting text features"):
        batch_captions = captions[i:i + BATCH_SIZE]
        batch_features = extract_text_features(model, batch_captions)
        all_features.append(batch_features)
    
    # Concatenate all features
    all_features = np.vstack(all_features)  # [10000, 512]
    
    print(f"\nExtracted features shape: {all_features.shape}")
    
    # Verify normalization
    verify_normalization(all_features)
    
    # Save to HDF5
    print(f"\nSaving features to {OUTPUT_FILE}...")
    with h5py.File(OUTPUT_FILE, 'w') as f:
        f.create_dataset('features', data=all_features, dtype='float32')
        f.attrs['num_captions'] = len(captions)
        f.attrs['feature_dim'] = 512
    
    print("✓ Text features extraction complete!")

if __name__ == "__main__":
    main()
