import subprocess
import os
from pathlib import Path
from tqdm import tqdm

# Paths
VIDEO_DIR = "videos/all"
OUTPUT_DIR = "extracted/audio"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_audio(video_path, output_path):
    """Extract audio from video using FFmpeg"""
    command = [
        'ffmpeg',
        '-i', video_path,           # Input video
        '-vn',                       # No video
        '-acodec', 'pcm_s16le',     # Audio codec: 16-bit PCM
        '-ar', '44100',              # Sample rate: 44.1kHz
        '-ac', '2',                  # Stereo audio
        '-y',                        # Overwrite output
        output_path
    ]
    
    try:
        # Run FFmpeg (suppress output)
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60  # 60 second timeout per video
        )
        return result.returncode == 0
    
    except subprocess.TimeoutExpired:
        print(f"Timeout extracting audio from: {video_path}")
        return False
    except Exception as e:
        print(f"Error extracting audio from {video_path}: {e}")
        return False

def main():
    # Check if FFmpeg is installed
    try:
        subprocess.run(['ffmpeg', '-version'], 
                      stdout=subprocess.DEVNULL, 
                      stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        print("ERROR: FFmpeg not found. Please install FFmpeg first.")
        print("Ubuntu/Debian: sudo apt-get install ffmpeg")
        print("macOS: brew install ffmpeg")
        print("Windows: Download from https://ffmpeg.org/download.html")
        return
    
    # Get all video files
    video_files = sorted(Path(VIDEO_DIR).glob("*.mp4"))
    
    print(f"Found {len(video_files)} videos")
    print(f"Extracting audio to {OUTPUT_DIR}")
    
    success_count = 0
    fail_count = 0
    no_audio_count = 0
    
    for video_path in tqdm(video_files, desc="Extracting audio"):
        # Get video ID
        video_id = video_path.stem
        
        # Output path
        output_path = os.path.join(OUTPUT_DIR, f"{video_id}.wav")
        
        # Skip if already exists
        if os.path.exists(output_path):
            success_count += 1
            continue
        
        # Extract audio
        if extract_audio(str(video_path), output_path):
            # Check if audio file has content (>1KB)
            if os.path.getsize(output_path) > 1000:
                success_count += 1
            else:
                no_audio_count += 1
                # Keep the file but note it has no audio
        else:
            fail_count += 1
    
    print(f"\nExtraction complete!")
    print(f"  Success: {success_count}")
    print(f"  No audio track: {no_audio_count}")
    print(f"  Failed: {fail_count}")
    print(f"  Total: {len(video_files)}")

if __name__ == "__main__":
    main()
