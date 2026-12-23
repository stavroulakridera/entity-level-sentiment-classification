# Transformer checkpoint audit — 23 December 2026

## Initial GPU run

Kaggle notebook version 3 completed the five fixed seeds (42, 52, 62, 72, 82) for BERT and RoBERTa, using training source commit `663b43b21bb97148a6bdc339a0b5ac1e38020862`. Each model's aggregate contained exactly 34,325 predictions: 6,865 fixed external test rows per seed. The per-seed result files and aggregated prediction files were independently reconciled against the frozen external test cohort. All seven reported classification metrics and four mean/sample-SD summaries matched recomputation. The test cohort contains 1,227 Tweet_ID clusters.

However, the BERT logs contain five warnings during checkpoint restoration: native LayerNorm weight/bias keys were missing and legacy gamma/beta keys were unexpected. The initial BERT outputs are **provisional and not eligible for manuscript tables**, even though metric arithmetic is internally consistent. No corresponding best-checkpoint missing/unexpected-key warnings were found for RoBERTa in the inspected logs. Preserve all original outputs privately.

## Corrective execution

Training source commit `88c7fd20fbe6dad18864bb797a267485af66df1f` adds exact key/shape checks, permits only the observed matching LayerNorm naming aliases, and strictly restores the development-selected checkpoint before external prediction. Re-evaluation on the development cohort must reproduce the recorded best macro-F1 and that metric must match the highest logged development macro-F1; otherwise execution fails. Each verified selected model file and its hash/metric manifest are retained before periodic checkpoints are pruned. Three focused CPU/mock tests passed locally and in the Kaggle GPU environment.

Kaggle version 4 was submitted with two T4 GPUs (separate single-GPU seed shards: 42/52/62 and 72/82). The frozen split, native paired input, training hyperparameters, selection metric, seed set and external evaluation methodology are unchanged. The two shard directories are explicitly partial; only after completion and validation of all five seeds may they be aggregated. 
### Version 4 execution outcome (23 December 2026)

[Private Kaggle version 4](https://www.kaggle.com/code/stavroulakridera/frontiers-entity-sentiment-reviewer-gpu-runs?scriptVersionId=386796379) finished successfully in 3h 22m 31s (two T4 GPUs). The logs record `SHARD_EXIT_STATUS {'gpu0': 0, 'gpu1': 0}` and `VERIFIED_FIVE_SEED_BERT`. All five training seeds have a strict checkpoint restoration message (201 tensors, including 50 mapped LayerNorm aliases) and a separate `VERIFIED_BEST_CHECKPOINT` message confirming the development metric. The built-in Trainer still emitted the original naming warning; the explicit strict restoration succeeded afterward, before test prediction. The frozen split integrity checks passed on both shards. The notebook reports 39 output files and verifies the aggregate contains all five fixed seeds and 6,865 predictions per seed. The raw prediction audit was completed subsequently (see below); independent full checkpoint file rehashing remains pending. Neither historical nor new raw results are committed to the public repository.

## Remaining acceptance checks

- [x] Inspect the version 4 logs for five verified checkpoint messages and successful exits from both GPU shards.
- [x] Independently reconcile all prediction rows and recompute per-seed metrics (see below).
- Validate the five archived checkpoint manifests and independently rehash the model files; compare the corrected BERT results with the original run and retain both privately.
- Combine the verified BERT and RoBERTa outputs with the corrected DNN/CNN predictions; produce the full five-seed and Tweet_ID cluster bootstrap report.
- Complete and reconcile separate controlled-overlap experiments, reviewer-specific requested analyses, LLM protocol decision, independent annotation where requested, and manuscript/rebuttal edits.
- Do not upload raw prediction files or model checkpoints to the public repository. No merge to main without author approval.

## Independent prediction audit — 23 December 2026

Reacquired both aggregate prediction CSVs from the private Kaggle outputs (BERT v4, RoBERTa v3). Compared every row in each of the five seeds to the frozen test reference from source commit `88c7fd20fbe6dad18864bb797a267485af66df1f`, including Tweet_ID, Entity, Tweet and True_Label, in the original order; validated predicted labels and recomputed all metrics using `src/evaluation/reviewer_group_report.py`. Both files passed: 34,325 rows each, 68,650 predictions total, 6,865 test rows per seed, 1,227 Tweet_ID clusters. The corrected BERT and historical eligible RoBERTa summaries match their reported metrics.

| Model | Accuracy (mean ± sample SD) | Macro-F1 | Macro-precision | Macro-recall / balanced accuracy | MCC |
|---|---:|---:|---:|---:|---:|
| BERT | 0.652819 ± 0.005610 | 0.634254 ± 0.004554 | 0.638588 ± 0.005851 | 0.632427 ± 0.004597 | 0.529042 ± 0.007528 |
| RoBERTa | 0.669716 ± 0.007520 | 0.653068 ± 0.007284 | 0.655432 ± 0.007789 | 0.652032 ± 0.007681 | 0.552377 ± 0.010464 |

| Model | Negative F1 | Neutral F1 | Positive F1 | Irrelevant F1 |
|---|---:|---:|---:|---:|
| BERT | 0.743089 ± 0.005168 | 0.593349 ± 0.010965 | 0.672365 ± 0.011058 | 0.528214 ± 0.007490 |
| RoBERTa | 0.758117 ± 0.005953 | 0.607671 ± 0.011082 | 0.685909 ± 0.015432 | 0.560574 ± 0.017774 |

| Model / contrast | Macro-F1 estimate [95% CI] | Accuracy estimate [95% CI] |
|---|---|---|
| BERT | 0.634254 [0.612171, 0.655790] | 0.652819 [0.631620, 0.673344] |
| RoBERTa | 0.653068 [0.631872, 0.674565] | 0.669716 [0.649257, 0.691010] |
| RoBERTa minus BERT | 0.018814 [0.006812, 0.031208] | 0.016897 [0.005134, 0.028770] |

Paired percentile bootstrap, 2,000 draws with replacement of Tweet_ID clusters, fixed bootstrap seed 20261214, shared resampling across both models and five fitted training seeds. Intervals are conditional on fitted models and do not account for training-seed population uncertainty or multiplicity. Distinguish from the separately designed controlled overlap-removal experiments. The independent checkpoint file hash verification is not complete (full model files were not retrieved); the GPU logs establish successful strict restoration and development verification. Raw predictions remain private; the browser-rendered CSV export was row-validated but not asserted to be byte-identical to Kaggle source files.

Frozen test Git blob SHA: `0d1ca35655e1af53a845b3510eb03d7f7fe372b6`. Frozen test SHA-256: `37b2528c09abc369b758ad8e59acb7bc17f83dddbb13e74b89b7b4b66005c239`.

This is a two-model interim report, not a four-model acceptance report. Remaining: corrected DNN/CNN artifact audit and integrated report, separate controlled-overlap BERT/RoBERTa executions, original reviewer-comment reconciliation and remaining manuscript/annotation/LLM decisions. No merge to main.
