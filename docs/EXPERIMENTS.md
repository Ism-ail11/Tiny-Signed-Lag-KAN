# Experimental protocol

## Data and split coverage

| Corpus | Isolated signs | Training clips | Validation clips | Test clips | Signer assignment |
|---|---:|---:|---:|---:|---|
| LSA64 | 64 | 2,238 | 318 | 628 | Train `001`–`007`, validation `008`, test `009`–`010` |
| LIBRAS-UFOP | 56 | 1,857 | 583 | 600 | Train `p01`–`p03`, validation `p04`, test `p05` |

LSA64 uses the public hand landmark release. Numeric clip identifiers determine the gloss and signer. The release contains 3,184 of the 3,200 original clips. [LSA64 corpus](https://facundoq.github.io/datasets/lsa64/) · [Landmark release](https://www.kaggle.com/datasets/marcmarais/lsa64handskeletaldata)

LIBRAS-UFOP comprises Brazilian Sign Language signs collected in minimal-pair categories. This benchmark uses the 3,040 released MediaPipe segments from five participants. We assigned participants in their published identifier order before training. Each source sequence and all its segments remain in one partition. All 56 signs appear in each partition. This is a fixed held-out-signer evaluation. [Original dataset paper](https://doi.org/10.1016/j.eswa.2020.114179) · [MediaPipe snapshot](https://huggingface.co/datasets/danielelvs/ufop_mediapipe)

For LIBRAS-UFOP, hand blocks 0 and 1 are loaded as anatomical left and right. Their roots were checked against MediaPipe pose wrists 15 and 16. The adapter includes upper-body landmarks and eye-centered eyebrow, eyelid, and lip geometry. The additional face coordinates enter the pose encoder. The signed-lag stream uses the same articulatory tracks and pair definitions for both datasets. The download code pins the three Parquet shards to the exact revision, and their hashes are recorded in `results/data_provenance.json`.

## Model selection and comparisons

The main seed is 17. Early stopping and INT8 deployment selection use validation top-1, followed by validation negative log-likelihood. The compact models use signed-lag splines and a temporal or kinematic pose encoder. Pose initialization trials use checkpoints trained on each dataset's own training split. Quantization-aware fine-tuning uses training clips. Each deployment directory records its selected run and completed validation scores.

Earlier refinement trials compare viewpoint augmentation, temporal attention, and combinations of complementary pose encoders. The combinations use fusion weights selected from one-third and one-half, with the auxiliary logits scaled by the ratio of the validation calibration temperatures. A compact single-encoder distillation trial learns from the best validation combination. The new candidate runs store validation scores only. The selection command evaluates the selected exported INT8 checkpoint on its original held-out test split. Both corpora keep the same signer assignments and baseline checkpoints.

Paired-view refinement fine-tunes temporal, Transformer, and hand-graph encoders using their stored training-split checkpoints. Calibration compares predeclared combinations of these encoders and the existing pose encoders using three stratified folds of validation. The most accurate combinations are refitted on all validation clips and exported to weight-only INT8. Selection compares the reloaded INT8 checkpoints by validation top-1, validation negative log-likelihood, and stored size. Candidate test scores are withheld until deployment selection.

The LSA64 follow-up adds a graph-extended pose blend and jointly fine-tunes the compact and graph-extended blends with quantization-aware training. This follow-up was motivated by the aggregate LSA64 result of the first calibrated model. Its training, calibration and checkpoint selection use only training and validation clips, and its results describe the same previously used test signers.

Seven independently trained baselines use the same splits and prepared landmarks. The six neural comparisons use elapsed-time and motion-progress pose at FP32 precision. The RBF-SVM also uses pooled signed lags from the same landmarks. The deployed KAN uses weight-only INT8 checkpoints. The main table reports top-1, top-5, macro-F1, clip-bootstrap intervals, parameter counts, and measured artifact sizes. The SVM parameter count includes stored preprocessing coefficients, support vectors, and classifier coefficients. Per-run `metrics.json` files contain the training settings and selection measurements.

### Additional baselines

| Method | Implementation |
|---|---|
| Hand ST-GCN | An anatomical graph aggregates 21 joints per hand. Dilated temporal convolutions combine the hand features and upper-body context. The encoder uses a temporal stride of two. [Yan et al.](https://doi.org/10.1609/aaai.v32i1.12328) |
| InceptionTime-style CNN | One classifier with two residual blocks. Each block has parallel temporal kernels of widths 5, 9, and 17 and a max-pooling branch. [Ismail Fawaz et al.](https://arxiv.org/abs/1909.04939) |
| Temporal MLP-Mixer | Separate residual MLPs mix information along 16 ordered temporal tokens and across feature channels. [Tolstikhin et al.](https://research.google/pubs/mlp-mixer-an-all-mlp-architecture-for-vision/) |
| RBF-SVM | One-vs-rest classifiers use six pooled segments and motion statistics per pose view, plus eight lag bins per event pair. Standardization and PCA are fitted on training clips. Validation selects the cost and kernel width. [Cortes and Vapnik](https://doi.org/10.1007/BF00994018) |

The neural baselines use the same per-dataset optimizer, augmentation, and early-stopping schedule. For the SVM, the cost grid is 1, 10, and 100. The RBF scale grid multiplies the inverse median squared training distance by 0.5, 1, or 2. PCA retains up to 128 components. The final archive includes scores from reloading all 14 baseline checkpoints and both deployed INT8 checkpoints.

The LSA64 ablations measure the contribution of label supervision, logit and attribution distillation, pose, signed versus unsigned lag, elapsed time versus motion progress, spline versus MLP scoring, even/odd constraints, and relevance-based pruning. The same ablation runner accepts LIBRAS-UFOP.

## Tests and measurements

- **Recognition.** Top-1, top-5, macro-F1, calibrated ECE, and negative log-likelihood. Calibration temperatures and confusion foils are estimated on validation.
- **Perturbations.** Monotone time warps, coordinate jitter, and contiguous masking of one hand. Lag features are recomputed on a fixed test subset. Full recognition results use the prepared features.
- **Explanations.** Closure of the signed-lag margin decomposition and tests that neutralize selected order evidence while preserving absolute lag magnitudes. Clip timestamps link the evidence to approximate frame intervals.
- **Device costs.** Serialized size, parameter count, CPU inference and explanation latency, and process peak RSS. The archived LSA64 video example documents an end-to-end landmark extraction path from an earlier deployment. The current timing table measures the selected INT8 checkpoints on prepared features.
- **Uncertainty.** Intervals resample clips. LIBRAS-UFOP testing uses one signer, and LSA64 testing uses two signers. Per-signer results identify the people represented by those test sets using the release IDs.

The confusion foils are selected from errors on validation. To evaluate linguistically verified pairs, supply a CSV with `gloss_a,gloss_b,source` columns to `python -m experiments.curated_pairs PREDICTIONS METADATA PAIRS`.

## Rebuilding the report

The archive includes the model weights, run metrics, test decisions, and full test scores for the dense and deployed models. Run `python -m reporting.build` to regenerate the Markdown, CSV, and LaTeX tables and the PNG, PDF, and SVG figures. Full validation predictions can be regenerated using the preparation and training commands.
