# Revision analysis handoff — both reviewers

## Strict five-seed group-disjoint report

After collecting the corrected DNN/CNN aggregate predictions and BERT/RoBERTa GPU outputs, run from the repository root in an environment with pandas, NumPy and scikit-learn:

```bash
python src/evaluation/reviewer_group_report.py \
  --neural-dir results/tables \
  --transformer-dir "$REVIEWER_STORAGE/<training-commit>/tables" \
  --out results/reviewer1/final_group_report
```

Replace `<training-commit>` with the actual training commit, which may be older than the current reporting-code commit. Do not mix the last single-seed CSV with the aggregate. The program refuses missing models, incomplete seed sets, altered row identities/labels and invalid supervised predictions. A model subset can be selected explicitly with `--models DNN CNN` (manifest labels the report incomplete). Choose a new output directory every time.

Outputs: per-seed accuracy, macro-F1, macro-precision/recall, balanced accuracy and MCC; per-class precision/recall/F1/support; five-seed mean and sample SD; LaTeX summary; paired Tweet-ID-cluster percentile intervals for macro-F1 and accuracy; input SHA-256 manifest. The same cluster draws are used across all models and seeds. Each draw averages the statistics of the five fixed fitted models; it does not pool their predictions as additional independent test examples. Pairwise intervals are unadjusted, descriptive contrasts, not multiplicity-controlled hypothesis tests. The historical standard-benchmark statistics remain separate.

## Optional standardized LLM comparison

If the authors select a new controlled nine-configuration comparison, install/start local Ollama and pull the three model versions listed in README. Run:

```bash
python src/genai/reviewer_shared_prompt_grid.py --out results/reviewer2/shared_llm_pilot --limit 20
python src/genai/reviewer_shared_prompt_grid.py --out results/reviewer2/shared_llm_full
```

The pilot is explicitly marked and must not enter manuscript full-result tables. For every strategy the three models receive the same existing Qwen prompt (including identical illustrative four-shot examples), identical fixed primary validation rows and decoding options. The script records model digests, Ollama version, prompt hashes and input hash. Invalid model responses count as errors; connection failures abort rather than being misreported as classification errors. Outputs are separated from the historical nine runs. No external API or paid GPU is required by this script. It does not test external pretraining contamination, and does not guarantee bitwise determinism across hardware.

## Before submission

- Verify results against the actual reviewer reports, including any scope beyond the group-disjoint experiments.
- Complete the separate controlled-overlap Transformer runs; do not conflate their fixed model seed with the five removal seeds or the five-seed group protocol.
- Reconcile rerun discrepancies, decide the LLM protocol, collect independent human annotations where required, revise manuscript and response letter.
- Keep generated results private/untracked and preserve all historical results. No main-branch merge without approval.

## Local code checks (22 December 2026)

All 11 unit tests in the revision source set passed locally (group split, metric recalculation, prompt handling, five-seed reporting and mocked LLM inference). An end-to-end report with synthetic 6,865-row data, four models, five seeds and 2,000 cluster resamples also passed; those artificial values are not experimental findings. No live Ollama inference or new GPU training was performed as part of these code-only checks. Run the tests again in the pinned university environment before final release.
