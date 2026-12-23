# Transformer checkpoint audit — 23 December 2026

## Initial GPU run

Kaggle notebook version 3 completed the five fixed seeds (42, 52, 62, 72, 82) for BERT and RoBERTa, using training source commit `663b43b21bb97148a6bdc339a0b5ac1e38020862`. Each model's aggregate contained exactly 34,325 predictions: 6,865 fixed external test rows per seed. The per-seed result files and aggregated prediction files were independently reconciled against the frozen external test cohort. All seven reported classification metrics and four mean/sample-SD summaries matched recomputation. The test cohort contains 1,227 Tweet_ID clusters.

However, the BERT logs contain five warnings during checkpoint restoration: native LayerNorm weight/bias keys were missing and legacy gamma/beta keys were unexpected. The initial BERT outputs are **provisional and not eligible for manuscript tables**, even though metric arithmetic is internally consistent. No corresponding best-checkpoint missing/unexpected-key warnings were found for RoBERTa in the inspected logs. Preserve all original outputs privately.

## Corrective execution

Training source commit `88c7fd20fbe6dad18864bb797a267485af66df1f` adds exact key/shape checks, permits only the observed matching LayerNorm naming aliases, and strictly restores the development-selected checkpoint before external prediction. Re-evaluation on the development cohort must reproduce the recorded best macro-F1 and that metric must match the highest logged development macro-F1; otherwise execution fails. Each verified selected model file and its hash/metric manifest are retained before periodic checkpoints are pruned. Three focused CPU/mock tests passed locally and in the Kaggle GPU environment.

Kaggle version 4 was submitted with two T4 GPUs (separate single-GPU seed shards: 42/52/62 and 72/82). The frozen split, native paired input, training hyperparameters, selection metric, seed set and external evaluation methodology are unchanged. The two shard directories are explicitly partial; only after completion and validation of all five seeds may they be aggregated. 
### Version 4 execution outcome (23 December 2026)

[Private Kaggle version 4](https://www.kaggle.com/code/stavroulakridera/frontiers-entity-sentiment-reviewer-gpu-runs?scriptVersionId=386796379) finished successfully in 3h 22m 31s (two T4 GPUs). The logs record `SHARD_EXIT_STATUS {'gpu0': 0, 'gpu1': 0}` and `VERIFIED_FIVE_SEED_BERT`. All five training seeds have a strict checkpoint restoration message (201 tensors, including 50 mapped LayerNorm aliases) and a separate `VERIFIED_BEST_CHECKPOINT` message confirming the development metric. The built-in Trainer still emitted the original naming warning; the explicit strict restoration succeeded afterward, before test prediction. The frozen split integrity checks passed on both shards. The notebook reports 39 output files and verifies the aggregate contains all five fixed seeds and 6,865 predictions per seed. The full raw-output/checkpoint hash audit is still pending; neither historical nor new raw results are committed to the public repository.

## Remaining acceptance checks

- [x] Inspect the version 4 logs for five verified checkpoint messages and successful exits from both GPU shards.
- Validate the five checkpoint manifests/hashes and independently reconcile all prediction rows and per-seed metrics. Compare the corrected BERT results with the original run; retain both privately.
- Combine the verified BERT and RoBERTa outputs with the corrected DNN/CNN predictions; produce the full five-seed and Tweet_ID cluster bootstrap report.
- Complete and reconcile separate controlled-overlap experiments, reviewer-specific requested analyses, LLM protocol decision, independent annotation where requested, and manuscript/rebuttal edits.
- Do not upload raw prediction files or model checkpoints to the public repository. No merge to main without author approval.
