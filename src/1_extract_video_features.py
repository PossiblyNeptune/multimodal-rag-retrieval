import torch
import torch.nn.functional as F
import cv2
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import clip

# Configuration
VIDEO_DIR = "videos/all"
OUTPUT_FILE = "features/video_features.h5"
BATCH_SIZE = 8  # Process 8 videos at a time
NUM_FRAMES = 12  # Sample 12 frames per video
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def sample_frames(video_path, num_frames=12):
    """Sample frames uniformly from video"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        return None
    
    # Calculate frame indices to sample uniformly
    if total_frames < num_frames:
        # If video has fewer frames, sample with repetition
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    else:
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if ret:
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert to PIL Image
            frame = Image.fromarray(frame)
            frames.append(frame)
        else:
            # If frame read fails, use black frame
            frames.append(Image.new('RGB', (224, 224), (0, 0, 0)))
    
    cap.release()
    
    if len(frames) == 0:
        return None
    
    return frames

def extract_video_features(model, preprocess, video_paths):
    """Extract features for a batch of videos"""
    batch_features = []
    
    for video_path in video_paths:
        # Sample frames
        frames = sample_frames(str(video_path), NUM_FRAMES)
        
        if frames is None:
            # Return zero vector for failed videos
            batch_features.append(np.zeros(512, dtype=np.float32))
            continue
        
        # Preprocess frames
        frames_tensor = torch.stack([preprocess(f) for f in frames]).to(DEVICE)
        
        # Extract features for each frame
        with torch.no_grad():
            frame_features = model.encode_image(frames_tensor)  # [12, 512]
        
        # Average across frames
        video_feature = frame_features.mean(dim=0)  # [512]
        
        # CRITICAL: Re-normalize after averaging
        video_feature = F.normalize(video_feature.unsqueeze(0), p=2, dim=-1).squeeze(0)
        
        batch_features.append(video_feature.cpu().numpy())
    
    return np.array(batch_features)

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
    
    # Get all video files
    video_files = sorted(Path(VIDEO_DIR).glob("*.mp4"))
    print(f"Found {len(video_files)} videos")
    
    # Extract features in batches
    all_features = []
    
    for i in tqdm(range(0, len(video_files), BATCH_SIZE), desc="Extracting video features"):
        batch_paths = video_files[i:i + BATCH_SIZE]
        batch_features = extract_video_features(model, preprocess, batch_paths)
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
        f.attrs['num_videos'] = len(video_files)
        f.attrs['feature_dim'] = 512
        f.attrs['num_frames_sampled'] = NUM_FRAMES
    
    print("✓ Video features extraction complete!")

if __name__ == "__main__":
    main()
