import cv2
import os
from pathlib import Path
from tqdm import tqdm

# Paths
VIDEO_DIR = "videos/all"
OUTPUT_DIR = "extracted/keyframes"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_middle_frame(video_path, output_path):
    """Extract middle frame from video"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return False
    
    # Get total frame count
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        print(f"No frames in video: {video_path}")
        cap.release()
        return False
    
    # Jump to middle frame
    middle_frame_idx = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_idx)
    
    # Read frame
    ret, frame = cap.read()
    
    if ret:
        cv2.imwrite(output_path, frame)
        cap.release()
        return True
    else:
        print(f"Failed to read frame from: {video_path}")
        cap.release()
        return False

def main():
    # Get all video files
    video_files = sorted(Path(VIDEO_DIR).glob("*.mp4"))
    
    print(f"Found {len(video_files)} videos")
    print(f"Extracting middle frames to {OUTPUT_DIR}")
    
    success_count = 0
    fail_count = 0
    
    for video_path in tqdm(video_files, desc="Extracting keyframes"):
        # Get video ID (e.g., video0, video1, etc.)
        video_id = video_path.stem  # filename without extension
        
        # Output path
        output_path = os.path.join(OUTPUT_DIR, f"{video_id}_frame.jpg")
        
        # Skip if already exists
        if os.path.exists(output_path):
            success_count += 1
            continue
        
        # Extract frame
        if extract_middle_frame(str(video_path), output_path):
            success_count += 1
        else:
            fail_count += 1
    
    print(f"\nExtraction complete!")
    print(f"  Success: {success_count}")
    print(f"  Failed: {fail_count}")
    print(f"  Total: {len(video_files)}")

if __name__ == "__main__":
    main()
