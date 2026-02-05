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

def main():
    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    audio_files = sorted(list(Path(AUDIO_DIR).glob("*.wav")))
    
    if not audio_files:
        print(f"❌ Error: No audio files found in {AUDIO_DIR}")
        return

    print(f"🚀 Found {len(audio_files)} files. Using device: {DEVICE}")

    # 1. Initialize Model & Detect Dimension
    use_clap = False
    clap_model = None
    feature_dim = 512 # Default fallback

    try:
        from msclap import CLAP
        print("🛠️ Loading Microsoft CLAP model...")
        clap_model = CLAP(version='2023', use_cuda=(DEVICE == 'cuda'))
        use_clap = True
        
        # PRO TIP: Run one dummy file to find the actual dimension
        print("🔍 Detecting model output dimension...")
        with torch.no_grad():
            dummy_feat = clap_model.get_audio_embeddings([str(audio_files[0])])
            feature_dim = dummy_feat.shape[1]
        print(f"✅ Detected Feature Dimension: {feature_dim}")
        
    except ImportError:
        print("⚠️ msclap not found. Falling back to MFCC (512 dims).")
    except Exception as e:
        print(f"⚠️ CLAP init failed: {e}. Falling back to MFCC.")
        use_clap = False

    # 2. Process and Save Directly to HDF5
    with h5py.File(OUTPUT_FILE, 'w') as f:
        # We now use the 'feature_dim' we detected!
        dset = f.create_dataset('features', (len(audio_files), feature_dim), dtype='float32')
        
        for i in tqdm(range(0, len(audio_files), BATCH_SIZE), desc="Extracting Audio"):
            batch_paths = [str(p) for p in audio_files[i:i + BATCH_SIZE]]
            
            if use_clap:
                try:
                    with torch.no_grad():
                        batch_features = clap_model.get_audio_embeddings(batch_paths)
                        if torch.is_tensor(batch_features):
                            batch_features = batch_features.cpu().numpy()
                except Exception as e:
                    print(f"\n❌ Batch failure at index {i}: {e}")
                    batch_features = np.zeros((len(batch_paths), feature_dim))
            else:
                batch_features = extract_audio_features_simple(batch_paths, target_dim=feature_dim)

            # L2 Normalization (Essential for retrieval)
            norms = np.linalg.norm(batch_features, axis=1, keepdims=True)
            batch_features = batch_features / np.where(norms == 0, 1, norms)
            
            # Save slice
            dset[i:i + len(batch_features)] = batch_features

        f.attrs['method'] = 'CLAP' if use_clap else 'MFCC'
        f.attrs['dim'] = feature_dim

    print(f"\n✅ Complete! Saved {len(audio_files)} vectors ({feature_dim}d) to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()