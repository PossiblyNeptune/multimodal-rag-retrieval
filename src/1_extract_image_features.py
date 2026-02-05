import torch
import torch.nn.functional as F
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import clip

# Configuration
KEYFRAME_DIR = "extracted/keyframes"
OUTPUT_FILE = "features/image_features.h5"
BATCH_SIZE = 64  # Process 64 images at a time
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def extract_image_features(model, preprocess, image_paths):
    """Extract features for a batch of images"""
    # Load and preprocess images
    images = []
    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert('RGB')
            images.append(preprocess(img))
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Use black image as fallback
            images.append(preprocess(Image.new('RGB', (224, 224), (0, 0, 0))))
    
    images_tensor = torch.stack(images).to(DEVICE)
    
    # Extract features
    with torch.no_grad():
        features = model.encode_image(images_tensor)  # [batch, 512]
    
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
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    model.eval()
    
    print("CLIP model loaded!")
    
    # Get all keyframe files (should be sorted by video ID)
    keyframe_files = sorted(Path(KEYFRAME_DIR).glob("*_frame.jpg"))
    print(f"Found {len(keyframe_files)} keyframes")
    
    if len(keyframe_files) == 0:
        print("ERROR: No keyframes found! Run 0_extract_keyframes.py first.")
        return
    
    # Extract features in batches
    all_features = []
    
    for i in tqdm(range(0, len(keyframe_files), BATCH_SIZE), desc="Extracting image features"):
        batch_paths = keyframe_files[i:i + BATCH_SIZE]
        batch_features = extract_image_features(model, preprocess, batch_paths)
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
        f.attrs['num_images'] = len(keyframe_files)
        f.attrs['feature_dim'] = 512
    
    print("✓ Image features extraction complete!")

if __name__ == "__main__":
    main()
