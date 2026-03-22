# Multimodal GraphRAG: Query-Adaptive Modality Weighting for Video Retrieval

## 1) Project Overview

This project builds a multimodal retrieval system over MSR-VTT where each video is represented by three complementary caption modalities:

- video_caption: motion and temporal events
- image_caption: static scene/object description from keyframe
- text_caption: semantic synthesis of human annotations

Instead of combining these modalities with fixed equal weights, the system learns a query-conditioned weighting policy.

Given a query, the model predicts weights such as:

- [0.49, 0.28, 0.23] for video-focused queries
- [0.05, 0.90, 0.05] for image-focused queries
- [0.24, 0.31, 0.45] for text-focused queries

The final retrieval score is a weighted sum of per-modality similarities.

---

## 2) Motivation and Problem Statement

Most multimodal retrieval pipelines use one of two simple fusion strategies:

1. Uniform fusion: all modalities get equal weight.
2. Static learned fusion: one fixed global vector for all queries.

Both are suboptimal when query intent changes. For example:

- A query about an action sequence should favor video_caption.
- A query about static visual details should favor image_caption.
- A query about abstract semantics should favor text_caption.

So the central question in this project is:

Can a small retrieval-optimized network learn dynamic modality weights that improve ranking quality over uniform fusion?

---

## 3) High-Level System Logic

The pipeline has five active stages:

1. Extract keyframes.
2. Generate 3 modality captions per video.
3. Train a retrieval model that predicts modality weights from query embedding + modality type.
4. Paraphrase test queries to reduce lexical leakage.
5. Evaluate single-query and mixed-query retrieval against a uniform baseline.

Core retrieval equation:

S(query, video_j) = w_video * sim_video + w_image * sim_image + w_text * sim_text

where weights come from the learned predictor and sum to 1.

---

## 4) Repository Structure (Current)

```text
multimodal-graphrag/
├── annotation/
│   └── MSR_VTT.json
├── captions/
│   ├── generated_captions.json
│   └── paraphrased_captions.json
├── extracted/
│   ├── keyframes/
├── queries/
│   ├── training_results.json
│   ├── evaluation_results.json
│   └── plots/
├── src/
│   ├── 0_extract_keyframes.py
│   ├── 1_caption_gen.py
│   ├── 2_train.py
│   ├── 3_paraphrase_captions.py
│   ├── 4_evaluate.py
│   └── trained_model.pt
└── README.md
```

---

## 5) Data Status and What Is Current

### 5.1 Caption Coverage (Current File State)

From captions/generated_captions.json:

- Total video IDs present: 10,000 (video0 to video9999)
- Complete non-null 3-modality captions: 10,000

So caption generation coverage is now complete for the 10K ID space.

### 5.2 Training/Evaluation Artifacts (Current Saved Result Files)

From queries/training_results.json and queries/evaluation_results.json:

- The latest saved run is a 10,000-video train/eval run.
- Split in saved results: 6513 / 497 / 2990 (fixed index ranges).
- Evaluation DB size in saved results: 10000.

From current code in src/2_train.py (newly implemented split protocol):

- Splitting is now fixed by index ranges (official-style), not random train_test_split.
- Train: video0 to video6512 (6513 videos)
- Val: video6513 to video7009 (497 videos)
- Test: video7010 to video9999 (2990 videos)

This means:

- Coverage is 10K complete in captions.
- Published metrics below correspond to the latest saved 10K run files with the fixed split.

---

## 6) Script-by-Script Detailed Pipeline

## Step 0: Keyframe Extraction

Script: src/0_extract_keyframes.py

Purpose:

- Reads all MP4 videos in videos/all.
- Extracts the exact middle frame from each video.
- Saves as extracted/keyframes/videoX_frame.jpg.

Implementation logic:

- Uses OpenCV VideoCapture.
- Reads CAP_PROP_FRAME_COUNT.
- Seeks to middle frame index = total_frames // 2.
- Writes JPG with cv2.imwrite.
- Skips existing outputs for resume-friendly behavior.

Why this matters:

- image_caption quality depends on having a representative static frame.

---

## Step 1: Modality-Specific Caption Generation

Script: src/1_caption_gen.py

Purpose:

Generate three captions per video:

1. video_caption using multi-frame visual context
2. image_caption using keyframe only
3. text_caption by synthesizing MSR-VTT annotations

Models configured:

- qwen3-vl:235b-cloud for video_caption and image_caption
- deepseek-v3.1:671b-cloud for text_caption synthesis

Detailed behavior:

- video_caption:
  - Samples 12 evenly spaced frames.
  - Prompt asks for motion/action focused 3-4 sentence description.
- image_caption:
  - Uses single keyframe image.
  - Prompt asks for static scene/object/color layout.
- text_caption:
  - Loads all human captions for that video from annotation/MSR_VTT.json.
  - Asks model to synthesize into one concise 3-4 sentence caption.

Robustness features:

- Exponential backoff retries for HTTP 429 and connection errors.
- Immediate save after each processed video.
- Resume support from captions/generated_captions.json.

CLI behavior:

- python src/1_caption_gen.py runs test mode on a small sample.
- python src/1_caption_gen.py all runs batch mode.

---

## Step 2: End-to-End Retrieval Training

Script: src/2_train.py

Purpose:

Train a modality weight predictor directly on retrieval quality using InfoNCE, not label regression.

Training data construction:

- Loads captions/generated_captions.json.
- Keeps only videos where all 3 modality captions are present.
- Splits using fixed index ranges (official-style protocol):
  - Train: video0 to video6512
  - Val: video6513 to video7009
  - Test: video7010 to video9999

Feature pipeline:

- Encodes all modality captions with CLIP ViT-B/32 text encoder.
- L2-normalizes embeddings.
- Precomputes per-modality similarity matrices for fast training scoring.

Model architecture (current code):

- Input: query_embedding (512) + modality_onehot (3) = 515
- Layers:
  - Linear 515 -> 256 + BN + ReLU + Dropout(0.3)
  - Linear 256 -> 128 + BN + ReLU + Dropout(0.3)
  - Linear 128 -> 3
- Output transform:
  - temperature-scaled softmax (learnable temperature)
  - floor mixing with uniform prior (min weight floor = 0.05)

Optimization objective:

- Main loss: InfoNCE over retrieval scores.
- Entropy regularization encourages non-collapsed weight distributions.
- Mixed-query training introduces harder multi-video supervision on a subset of batches.
- Embedding noise augmentation improves robustness.

Key hyperparameters in code:

- EPOCHS = 150
- BATCH_SIZE = 128
- LR = 1e-3
- WEIGHT_DECAY = 1e-4
- EARLY_STOP_PATIENCE = 25
- EMBEDDING_NOISE_STD = 0.15
- MIXED_QUERY_RATIO = 0.5
- MIXED_QUERY_COUNT = 3
- INFONCE_TEMPERATURE = 0.05
- ENTROPY_REG_WEIGHT = 0.15
- MIN_WEIGHT_FLOOR = 0.05

Outputs:

- src/trained_model.pt
- queries/training_results.json

---

## Step 3: Query Paraphrasing for Harder Evaluation

Script: src/3_paraphrase_captions.py

Purpose:

Reduce lexical overlap between query and database captions so retrieval tests semantic matching instead of near-exact phrase reuse.

Behavior:

- Loads test video IDs from queries/training_results.json.
- Paraphrases only 3 modalities (video/image/text).
- Uses Ollama generate endpoint with gpt-oss:20b-cloud.
- On paraphrase failure, stores "NA" (does not fall back to original text).
- Saves incrementally with resume support.

Output:

- captions/paraphrased_captions.json

---

## Step 4: Evaluation and Visualization

Script: src/4_evaluate.py

Purpose:

Evaluate learned adaptive weighting against uniform baseline on:

1. Single-query retrieval
2. Mixed multi-video retrieval

Single-query evaluation:

- For each test video and each query modality:
  - Build query text from paraphrased caption when available, else original.
  - Encode query with CLIP.
  - Predict modality weights using learned model.
  - Compute weighted scores against all DB videos.
  - Rank target video and accumulate metrics.

Mixed-query evaluation:

- Samples NUM_MIXED_TRIPLETS random triplets from test set.
- For each triplet and modality:
  - Encodes each query caption, averages embeddings, normalizes.
  - Predicts adaptive weights and compares vs uniform baseline.
  - Records ranks of all target videos and full-set recall.

Metrics computed:

- MRR at K = 5, 10, 20
- Recall at K = 5, 10, 20
- NDCG at K = 5, 10, 20
- Mean rank, median rank
- full_set_recall at K (mixed-query only)

Saved output:

- queries/evaluation_results.json

Generated plots (queries/plots):

1. 1_single_query_metrics.png
2. 2_mixed_query_metrics.png
3. 3_per_modality_single.png
4. 4_per_modality_mixed.png
5. 5_weight_distribution.png
6. 6_rank_distributions.png
7. 7_mean_rank_comparison.png
8. 8_training_curves.png
9. 9_summary_dashboard.png
10. 10_weight_boxplots.png

---

## 7) Current Quantitative Results (From Saved JSON Files)

These values are from the latest saved run in queries/training_results.json and queries/evaluation_results.json.

### 7.1 Training Summary

- Videos used: 10000
- Split: 6513 train / 497 val / 2990 test
- Best epoch: 9
- Best val MRR@10: 0.8575
- Final learned temperature: 0.1988
- Training time: 335.6 sec

### 7.2 Single-Query Retrieval

| Metric | Model | Uniform Baseline |
|---|---:|---:|
| MRR@5 | 0.7363 | 0.6073 |
| MRR@10 | 0.7420 | 0.6164 |
| Recall@5 | 0.8077 | 0.7247 |
| Recall@10 | 0.8504 | 0.7928 |
| Recall@20 | 0.8874 | 0.8476 |
| Mean Rank | 34.96 | 45.65 |

### 7.3 Mixed Multi-Video Retrieval

| Metric | Model | Uniform Baseline |
|---|---:|---:|
| MRR@5 | 0.1533 | 0.0635 |
| MRR@10 | 0.1614 | 0.0695 |
| Recall@5 | 0.2379 | 0.1040 |
| Recall@10 | 0.2969 | 0.1493 |
| Recall@20 | 0.3551 | 0.2047 |
| Mean Rank | 597.17 | 731.50 |

### 7.4 Per-Modality Single-Query MRR@10

| Query Modality | Model | Baseline |
|---|---:|---:|
| Video | 0.5968 | 0.5834 |
| Image | 0.9875 | 0.6921 |
| Text | 0.6417 | 0.5738 |

### 7.5 Mean Learned Weights by Query Type (Training Results)

- Video query -> [0.3886, 0.3709, 0.2405]
- Image query -> [0.0517, 0.8980, 0.0503]
- Text query -> [0.1496, 0.3614, 0.4889]

Interpretation:

- The model strongly specializes image queries toward image modality.
- Video queries remain video-dominant but still use cross-modal support.
- Text queries allocate most weight to text, with non-trivial image support.

---

## 8) End-to-End Run Commands

```bash
python src/0_extract_keyframes.py
python src/1_caption_gen.py all
python src/2_train.py
python src/3_paraphrase_captions.py
python src/4_evaluate.py
```

Note:

- Script headers may still mention old v2 naming in docstrings (for example src/v2_train.py), but active filenames in this repo are numeric: src/2_train.py and src/4_evaluate.py.

---

## 9) Design Decisions and Rationale

1. Caption-level multimodal unification

All modalities become text-like descriptors before CLIP encoding, so retrieval can happen in one common embedding space.

2. Query-conditioned weighting

A fixed fusion rule cannot capture query-dependent evidence quality. The one-hot modality indicator and query embedding let the model adapt per query type.

3. Retrieval-first objective

Using InfoNCE ties learning directly to ranking behavior, unlike static pseudo-label regression.

4. Paraphrased query evaluation

Prevents optimistic scores caused by exact string overlap with database captions.

5. Mixed-query stress test

Evaluates whether learned weighting remains useful when query signal is diluted across multiple targets.

---

## 10) Reproducibility and Practical Notes

- Training split is fixed by video ID ranges (video0-6512 / video6513-7009 / video7010-9999).
- Triplet sampling seed is fixed in evaluation (MIXED_RANDOM_SEED=123).
- With full 10K complete captions and the fixed split protocol, expected counts are 6513/497/2990.
- Current metric tables above are tied to the latest saved 10K fixed-split artifact files.

---

## 11) Dependencies

- Python 3.8+
- PyTorch
- OpenAI CLIP package
- OpenCV
- NumPy
- scikit-learn
- tqdm
- matplotlib
- requests
- Ollama (for caption generation and paraphrasing scripts)

---

## 12) Troubleshooting

1. 401 Unauthorized from Ollama cloud models

Cause: cloud credential/quota issue, not local script logic.

2. Caption generation interruption

Safe to rerun; src/1_caption_gen.py resumes from captions/generated_captions.json.

3. Paraphrase interruption

Safe to rerun; src/3_paraphrase_captions.py resumes and skips completed entries.

4. Model load mismatch

Ensure src/trained_model.pt was produced by current src/2_train.py architecture.

---

This README is intentionally aligned with the current repository scripts and current saved result artifacts.
