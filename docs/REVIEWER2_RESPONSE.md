# Reviewer 2 — internal revision tracker (not a submitted response)

This tracker is based on the authors' prior summary of the review, not a verbatim copy of the reviewer report. Reconcile against the original report before submitting any point-by-point response. Code availability does not establish that an experiment has finished.

| Reported concern | Revision / evidence | Remaining work |
| --- | --- | --- |
| Leakage and generalization as central finding | Tweet-ID overlap audit, matched-removal controls and frozen group-disjoint evaluation; see `REVIEWER1_REVISION.md`. | Revise abstract and conclusions; distinguish cohorts and unknown LLM pretraining exposure. |
| BERT/RoBERTa robustness and multiple seeds | Native sequence-pair group scripts, five seeds (42, 52, 62, 72, 82), persistent checkpoints and GPU preflight. | Five seeds per Transformer completed; independently validated 68,650 prediction rows and recalculated metrics. See [audit](TRANSFORMER_CHECKPOINT_AUDIT.md). Preserve original concatenation benchmark separately. |
| Tweet-ID-grouped internal split | Corrected DNN/CNN/Transformer scripts and frozen external split. | Verify run manifests and fit/dev disjointness. |
| Entity-disjoint evaluation | `src/robustness/reviewer2_entity_disjoint_ml.py` | Inspect artifacts; do not generalize ML evidence to Transformers. |
| Entity-conditioning statistics | `src/statistical_evaluation/reviewer2_entity_conditioning_stats.py` | Confirm final paired inputs and interpret estimates. |
| Unified LLM protocol / restricted claims | `src/genai/reviewer_shared_prompt_grid.py` uses identical prompts per strategy for all three models, same evaluation rows, parser, temperature, seed; records prompt and model digests. | Authors decide whether to rerun all nine or retain qualified descriptive historical comparison; no new LLM results asserted. |
| Native Transformer pair encoding | Group-disjoint models use native pairs. Historical concatenated controlled-overlap protocol is intentionally unchanged. | If original report requires a native-pair primary benchmark rerun, agree additional scope before reporting. |
| Rerun discrepancies | `src/evaluation/reviewer_group_report.py` validates exact frozen test rows and all five seeds before recomputing metrics, mean/sample SD and tables. | Reconcile numeric old/new outputs and explain differences transparently. |
| Human re-annotation/agreement | Requires independent human judgments, not model-generated labels. | Agree sample, independent raters, guidelines and agreement statistic; collect ratings and report protocol. |
| Cluster bootstrap | New report resamples whole Tweet-ID groups jointly across models/seeds; historical single-seed analysis remains separate. | Two-model BERT/RoBERTa paired cluster intervals computed and documented; integrate corrected DNN/CNN before full report. Intervals conditional on fitted seeds, not training-seed uncertainty. |
| Minor presentation changes | Report script exports reproducible CSV and LaTeX. | Final manuscript and actual point-by-point response; verify all reviewer wording. |

No claim of reviewer acceptance or completion is made. Do not merge to main before author sign-off.

23 December 2026: corrected BERT and RoBERTa group-disjoint predictions are independently reconciled; both have five complete training seeds. RoBERTa minus BERT macro-F1 = 0.018814 (paired Tweet-ID cluster bootstrap 95% interval 0.006812–0.031208, 2,000 draws across 1,227 clusters). The controlled-overlap Transformer runs are separate and queued on Kaggle. Do not equate this evidence with completion of the full reviewer request or imply independent human annotation has occurred.
