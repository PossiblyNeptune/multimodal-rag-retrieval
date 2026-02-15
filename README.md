# Multimodal GraphRAG — Adaptive Modal Weighting for Video Retrieval

A multimodal video retrieval system that learns adaptive weights across four modalities (video, image, text, audio) instead of treating them equally. Given a query, the system predicts how much to rely on each modality when searching a database of videos.

**Dataset:** MSR-VTT (10,000 videos, ~200,000 human-written captions)

**Core idea:** Instead of a fixed `[0.25, 0.25, 0.25, 0.25]` weighting across modalities, a neural network predicts query-specific weights like `[0.26, 0.19, 0.25, 0.30]` — giving more importance to modalities that are more useful for any given query.

---

## Folder Structure

```
multimodal-graphrag/
│
├── videos/
│   └── all/                          # 10,004 MP4 video files (video0.mp4, video1.mp4, ...)
│
├── annotation/
│   └── MSR_VTT.json                  # MSR-VTT dataset annotations (~200k human captions for 10k videos)
│
├── extracted/
│   ├── keyframes/                    # Middle-frame JPGs extracted from each video (video0_frame.jpg, ...)
│   └── audio/                        # WAV audio tracks extracted from each video (video0.wav, ...)
│
├── features/
│   ├── video_features.h5            # CLIP video features (512-dim, from sampled frames)
│   ├── image_features.h5            # CLIP image features (512-dim, from keyframes)
│   ├── text_features.h5             # CLIP text features (512-dim, from MSR-VTT captions)
│   └── audio_features.h5            # Audio features (512-dim, MFCC-based)
│
├── captions/
│   ├── generated_captions.json      # 4 AI-generated captions per video (video, image, text, audio)
│   └── paraphrased_captions.json    # Paraphrased versions of test set captions (for harder evaluation)
│
├── queries/
│   ├── generated_weights_for_captions.json                # Ground truth modal weights per video
│   ├── meta_learning_evaluation_v2.json                   # Training results, test predictions, train/val/test split
│   ├── meta_learning_evaluation.png                       # Training visualisation (loss curves, weight distributions)
│   ├── query_based_retrieval_evaluation_crossmodal.json   # Full retrieval evaluation results
│   └── crossmodal_analysis_results.json                   # Human-readable analysis of retrieval results
│
├── src/
│   ├── 0_extract_keyframes.py                   # Step 0a: Extract middle frame from each video
│   ├── 0_extract_audio.py                       # Step 0b: Extract audio track from each video
│   ├── 1_extract_video_features.py              # Step 1a: CLIP features from sampled video frames
│   ├── 1_extract_image_features.py              # Step 1b: CLIP features from keyframe images
│   ├── 1_extract_text_features.py               # Step 1c: CLIP features from MSR-VTT captions
│   ├── 1_extract_audio_features.py              # Step 1d: MFCC-based audio features
│   ├── 2_caption_gen.py                         # Step 2a: Generate 4 modality-specific captions per video
│   ├── 2_caption_weight_gen.py                  # Step 2b: Compute ground truth modal weights
│   ├── 3_meta_learning_framework.py             # Step 3a: Train weight prediction network
│   ├── 3_paraphrase_captions.py                 # Step 3b: Paraphrase test captions with Ollama
│   ├── 4_query_based_retrieval_evaluation_crossmodal.py  # Step 4: Cross-modal retrieval evaluation
│   ├── 5_analyze_crossmodal_results.py          # Step 5: Analyze and summarise results
│   └── trained_modal_weight_predictor_v2.pt     # Trained model weights
│
└── README.md
```

---

## Pipeline Overview

The pipeline runs in numbered steps. Each script's output is the next script's input.

### Step 0 — Extract Raw Data from Videos

**Scripts:** `0_extract_keyframes.py`, `0_extract_audio.py`

Extracts two things from each MP4 video:
- **Keyframe:** The middle frame of the video, saved as a JPG image in `extracted/keyframes/`.
- **Audio:** The full audio track, saved as a WAV file in `extracted/audio/`.

These raw extractions are used by both the feature extraction scripts (Step 1) and the caption generation script (Step 2).

**Requirements:** FFmpeg (for audio), OpenCV (for keyframes)

```bash
python src/0_extract_keyframes.py
python src/0_extract_audio.py
```

---

### Step 1 — Extract Features (HDF5)

**Scripts:** `1_extract_video_features.py`, `1_extract_image_features.py`, `1_extract_text_features.py`, `1_extract_audio_features.py`

Extracts 512-dimensional feature vectors and saves them to HDF5 files in `features/`.

| Script | Input | Method | Output |
|---|---|---|---|
| `1_extract_video_features.py` | `videos/all/*.mp4` | CLIP ViT-B/32 on 12 sampled frames, averaged | `features/video_features.h5` |
| `1_extract_image_features.py` | `extracted/keyframes/*.jpg` | CLIP ViT-B/32 on keyframe | `features/image_features.h5` |
| `1_extract_text_features.py` | `annotation/MSR_VTT.json` | CLIP ViT-B/32 on human captions | `features/text_features.h5` |
| `1_extract_audio_features.py` | `extracted/audio/*.wav` | MFCC + delta features (librosa) | `features/audio_features.h5` |

All features are L2-normalised. These HDF5 features are not used by the main retrieval pipeline (which uses CLIP text embeddings of captions instead), but are available for alternative approaches.

```bash
python src/1_extract_video_features.py
python src/1_extract_image_features.py
python src/1_extract_text_features.py
python src/1_extract_audio_features.py
```

---

### Step 2a — Generate Modality-Specific Captions

**Script:** `2_caption_gen.py`

For each video, generates 4 captions — one per modality — using LLMs via Ollama:

| Caption Type | How It's Generated |
|---|---|
| **video_caption** | 12 evenly-spaced frames sent to `qwen3-vl:235b-cloud`. Prompt: describe motion and actions only. |
| **image_caption** | Single keyframe sent to `qwen3-vl:235b-cloud`. Prompt: describe static objects, colors, scene layout only. |
| **text_caption** | All ~20 human MSR-VTT captions sent to `deepseek-v3.1:671b-cloud`. Prompt: synthesise into one concise caption. |
| **audio_caption** | Two-pass: (1) Whisper transcribes speech, (2) mel-spectrogram image sent to `qwen3-vl:235b-cloud` for non-speech sounds. If both exist, `deepseek-v3.1:671b-cloud` merges them. |

**Output:** `captions/generated_captions.json` — a JSON dict keyed by video ID, each containing 4 caption strings.

The script has resume support: it saves after every video and skips already-processed ones. Run it multiple times to process more videos.

```bash
# Test on 3 videos first
python src/2_caption_gen.py

# Process all videos (in batches of 500)
python src/2_caption_gen.py all
```

**Requirements:** Ollama running locally with `qwen3-vl:235b-cloud` and `deepseek-v3.1:671b-cloud` models. Whisper (`base` model) for speech transcription.

---

### Step 2b — Compute Ground Truth Modal Weights

**Script:** `2_caption_weight_gen.py`

Computes how important each modality is for each video by measuring cross-modal caption similarity using CLIP.

**How it works:**

1. Encode all 4 captions for every video into CLIP embeddings (512-dim).
2. For each video, for each caption type (e.g., video_caption):
   - Compute cosine similarity of that caption to all other videos' captions across all 4 modalities.
   - The average similarity per modality becomes the "modality score".
3. Normalise the 4 modality scores to sum to 1.0 — these are the **ground truth weights**.
4. Average across all 4 caption types to get one final weight vector per video.

A typical result: `[0.26, 0.19, 0.25, 0.30]` — meaning audio (0.30) is most discriminative for this video, while image (0.19) is least discriminative.

**Output:** `queries/generated_weights_for_captions.json` — per-video ground truth weights plus per-caption-type breakdowns.

```bash
python src/2_caption_weight_gen.py
```

---

### Step 3a — Train Weight Prediction Network

**Script:** `3_meta_learning_framework.py`

Trains a small neural network that takes a CLIP text embedding (512-dim) and predicts modal weights (4 values that sum to 1).

**Network architecture:**
```
Input (512) → Linear(256) → ReLU → Dropout(0.3)
           → Linear(128) → ReLU → Dropout(0.3)
           → Linear(4)   → Softmax
```

**Data preparation:**
- Each video contributes 4 training samples (one per caption type), all targeting the same ground truth weight vector.
- Videos (not individual samples) are split 70/15/15 into train/val/test — so all 4 captions from the same video stay in the same split.
- Each caption is encoded with CLIP ViT-B/32 into a 512-dim embedding.

**Training:**
- Loss: MSE between predicted and ground truth weights
- Optimizer: Adam (lr=1e-3)
- Early stopping: patience=10, monitoring validation loss
- Typical convergence: ~15 epochs

**Outputs:**
- `src/trained_modal_weight_predictor_v2.pt` — saved model weights
- `queries/meta_learning_evaluation_v2.json` — test set predictions, ground truth, video IDs, metrics
- `queries/meta_learning_evaluation.png` — training curves and weight distribution plots

```bash
python src/3_meta_learning_framework.py
```

---

### Step 3b — Paraphrase Test Captions

**Script:** `3_paraphrase_captions.py`

Paraphrases the test set's captions using a local LLM (Ollama). This makes retrieval harder — without paraphrasing, a query caption would match its own original caption nearly perfectly in the database, making weights irrelevant.

**How it works:**
1. Loads the test video IDs from `meta_learning_evaluation_v2.json` (274 videos in a 15% split).
2. For each test video's 4 captions, sends them to `gpt-oss:20b-cloud` via Ollama with the prompt: "Rephrase with different wording, keep same meaning and length."
3. Saves results incrementally every 10 videos (resume support).

**Output:** `captions/paraphrased_captions.json` — paraphrased captions for the 274 test videos only.

If the script is interrupted, re-running it will skip already-paraphrased videos and continue from where it left off.

```bash
python src/3_paraphrase_captions.py
```

**Requirements:** Ollama running with `gpt-oss:20b-cloud`.

---

### Step 4 — Cross-Modal Retrieval Evaluation

**Script:** `4_query_based_retrieval_evaluation_crossmodal.py`

The core evaluation. Tests whether learned weights improve video retrieval compared to a fixed equal-weight baseline.

**How it works:**

1. **Build database:** Encode all original captions (all videos, all 4 modalities) with CLIP. This is the search corpus.

2. **Prepare test queries:** For each of the 274 test videos, create 4 queries — one per modality. Queries use paraphrased captions (if available), database always uses originals.

3. **For each query:**
   - Compute cosine similarity between the query embedding and all database caption embeddings across all 4 modalities.
   - Apply weights to combine the 4 similarity scores: `final_score = w_video × sim_video + w_image × sim_image + w_text × sim_text + w_audio × sim_audio`
   - Rank all videos by final score.
   - Check where the correct video appears in the ranking.

4. **Four weight configurations are compared:**
   - **Baseline:** Fixed `[0.25, 0.25, 0.25, 0.25]` — equal weighting.
   - **Predicted (stored):** Weights pre-computed during training, looked up per video.
   - **Predicted (dynamic):** Model runs live inference on each query's CLIP embedding — gives different weights per query.
   - **Ground truth:** The oracle weights computed in Step 2b.

**Metrics:** MRR@K, Recall@K, NDCG@K, Mean Rank (at K = 5, 10, 20)

**Output:** `queries/query_based_retrieval_evaluation_crossmodal.json` — full results including aggregate metrics, per-query details, and comparative analysis.

```bash
python src/4_query_based_retrieval_evaluation_crossmodal.py
```

Set `USE_PARAPHRASED_QUERIES = False` at the top of the script to evaluate with original (non-paraphrased) captions.

---

### Step 5 — Analyze Results

**Script:** `5_analyze_crossmodal_results.py`

Reads the evaluation results and produces a structured analysis:

- **Aggregate metrics:** MRR, Recall, NDCG, Mean Rank for all 4 weight configurations.
- **Per-modality breakdown:** How each weight configuration performs when querying with video vs image vs text vs audio captions.
- **Weight specialisation:** How the predicted weights differ depending on query modality.
- **Performance rankings:** Which weight configuration wins for each query modality.

**Output:** `queries/crossmodal_analysis_results.json`

```bash
python src/5_analyze_crossmodal_results.py
```

---

## How to Run (Full Pipeline)

Prerequisites: Python 3.11+, CUDA GPU, Ollama with required models, FFmpeg.

```bash
# Install dependencies
pip install torch clip-by-openai numpy h5py librosa tqdm scikit-learn scipy matplotlib opencv-python Pillow requests openai-whisper

# Step 0: Extract raw data
python src/0_extract_keyframes.py
python src/0_extract_audio.py

# Step 1: Extract features (optional — not used by main pipeline)
python src/1_extract_video_features.py
python src/1_extract_image_features.py
python src/1_extract_text_features.py
python src/1_extract_audio_features.py

# Step 2: Generate captions and compute weights
python src/2_caption_gen.py all
python src/2_caption_weight_gen.py

# Step 3: Train model and paraphrase test queries
python src/3_meta_learning_framework.py
python src/3_paraphrase_captions.py

# Step 4: Evaluate retrieval
python src/4_query_based_retrieval_evaluation_crossmodal.py

# Step 5: Analyze results
python src/5_analyze_crossmodal_results.py
```

---

## Key Design Decisions

**Why captions instead of raw features?**
All modalities are converted to text captions and then encoded with CLIP. This puts everything in the same embedding space (512-dim CLIP text embeddings), making cross-modal similarity straightforward — just cosine similarity between text embeddings.

**Why paraphrase test queries?**
Without paraphrasing, a query caption would match its original in the database almost perfectly (cosine similarity ~1.0), making retrieval trivially easy and weights irrelevant. Paraphrasing introduces enough variation that the weighting strategy matters.

**Why video-level splits?**
Each video has 4 captions. The train/val/test split is done at the video level (not the caption level), so all 4 captions from the same video are always in the same split. This prevents data leakage.

**Why cross-modal evaluation?**
Each caption type is used as a separate query (instead of combining all 4 into one). This forces weights to specialise — an audio query benefits from upweighting audio similarity, while an image query benefits from upweighting image similarity.
