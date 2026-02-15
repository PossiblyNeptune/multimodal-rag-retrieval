import torch
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm
import librosa

# Configuration
AUDIO_DIR = "extracted/audio"
OUTPUT_FILE = "features/audio_features.h5"
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def extract_audio_features_simple(audio_paths, target_dim=512):
    """Fallback: Improved MFCC with Temporal Dynamics"""
    batch_features = []
    for audio_path in audio_paths:
        try:
            y, sr = librosa.load(str(audio_path), sr=22050, duration=10.0)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=64)
            mfcc_delta = librosa.feature.delta(mfcc)
            
            # Combine Mean and Std Dev for better representation
            feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1), mfcc_delta.mean(axis=1)])
            
            # Dynamically pad to the required dimension
            if len(feat) < target_dim:
                feat = np.pad(feat, (0, target_dim - len(feat)))
            else:
                feat = feat[:target_dim]
            batch_features.append(feat)
        except Exception:
            batch_features.append(np.zeros(target_dim, dtype=np.float32))
    
    return np.array(batch_features)

def project_to_512(features_1024):
    """Project 1024-dim features to 512-dim using PCA-like approach"""
    # Simple approach: weighted combination of first and second half
    if features_1024.shape[1] == 1024:
        # Average first and second 512 dims, then add some interaction
        first_half = features_1024[:, :512]
        second_half = features_1024[:, 512:]
        combined = (first_half + second_half) / 2
        # L2 normalize
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        combined = combined / np.where(norms == 0, 1, norms)
        return combined
    elif features_1024.shape[1] > 512:
        # Truncate to 512
        return features_1024[:, :512]
    else:
        # Pad if too small
        padding = 512 - features_1024.shape[1]
        return np.pad(features_1024, ((0, 0), (0, padding)), mode='constant')

def main():
    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    audio_files = sorted(list(Path(AUDIO_DIR).glob("*.wav")))
    
    if not audio_files:
        print(f"ERROR: No audio files found in {AUDIO_DIR}")
        return

    print(f"INFO: Found {len(audio_files)} files. Using device: {DEVICE}")

    # 1. Initialize Model (output will be projected to 512-dim)
    use_clap = False
    clap_model = None

    try:
        from msclap import CLAP
        print("[INFO] Loading Microsoft CLAP model...")
        clap_model = CLAP(version='2023', use_cuda=(DEVICE == 'cuda'))
        use_clap = True
        
        # Detect output dimension (will be handled by projection if needed)
        print("[INFO] Detecting model output dimension...")
        with torch.no_grad():
            dummy_feat = clap_model.get_audio_embeddings([str(audio_files[0])])
            output_dim = dummy_feat.shape[1]
        print(f"[SUCCESS] CLAP outputs {output_dim}d -> Will project to 512d for consistency")
        
    except ImportError:
        print("[WARNING] msclap not found. Using MFCC fallback (512 dims).")
    except Exception as e:
        print(f"[WARNING] CLAP init failed: {e}. Using MFCC fallback.")
        use_clap = False

    # 2. Process and Save Directly to HDF5
    with h5py.File(OUTPUT_FILE, 'w') as f:
        # Always use 512 dims for consistency with other modalities
        dset = f.create_dataset('features', (len(audio_files), 512), dtype='float32')
        
        for i in tqdm(range(0, len(audio_files), BATCH_SIZE), desc="Extracting Audio"):
            batch_paths = [str(p) for p in audio_files[i:i + BATCH_SIZE]]
            
            if use_clap:
                try:
                    with torch.no_grad():
                        batch_features = clap_model.get_audio_embeddings(batch_paths)
                        if torch.is_tensor(batch_features):
                            batch_features = batch_features.cpu().numpy()
                        # Project to 512-dim if needed
                        if batch_features.shape[1] != 512:
                            batch_features = project_to_512(batch_features)
                except Exception as e:
                    print(f"\n[ERROR] Batch failure at index {i}: {e}")
                    batch_features = np.zeros((len(batch_paths), 512))
            else:
                batch_features = extract_audio_features_simple(batch_paths, target_dim=512)

            # L2 Normalization (Essential for retrieval)
            norms = np.linalg.norm(batch_features, axis=1, keepdims=True)
            batch_features = batch_features / np.where(norms == 0, 1, norms)
            
            # Save slice
            dset[i:i + len(batch_features)] = batch_features

        f.attrs['method'] = 'CLAP' if use_clap else 'MFCC'
        f.attrs['dim'] = 512

    print(f"\n[SUCCESS] Complete! Saved {len(audio_files)} vectors (512d) to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()