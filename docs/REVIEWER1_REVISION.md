# Reviewer 1 Revision Workplan

This branch contains revision-only experiments and analysis requested during
Interactive Review. Existing manuscript results and historical outputs are not
overwritten.

## 1. Main finding / abstract emphasis

Reviewer request: foreground the collapse from the primary benchmark to
Tweet-ID-disjoint evaluation instead of leading mainly with the high primary
DNN score.

Action after new group-disjoint runs:
- revise Abstract to lead with evaluation sensitivity/generalization;
- report five-seed group-disjoint DNN/CNN/BERT/RoBERTa results;
- clearly distinguish primary-benchmark and group-disjoint populations.

## 2. Five-seed group-disjoint neural/Transformer evaluation

Existing:
- DNN + CNN: `src/robustness/run_group_neural_5seeds.py --model all`
- BERT: `src/robustness/group_bert_entity_5seeds.py`

Added for revision:
- RoBERTa: `src/robustness/group_roberta_entity_5seeds.py`

Run:

```bash
python src/robustness/run_group_neural_5seeds.py --model all
python src/robustness/group_bert_entity_5seeds.py
python src/robustness/group_roberta_entity_5seeds.py
```

These experiments use the frozen external group-disjoint test set and five
training seeds: 42, 52, 62, 72, 82.

## 3. Controlled overlap-removal for leading models

Reviewer request: extend the fixed-evaluation controlled overlap analysis
beyond four conventional ML classifiers to the models leading the primary
benchmark.

Added:
- DNN: `src/robustness/reviewer1_controlled_overlap_dnn.py`
- BERT/RoBERTa:
  `src/robustness/reviewer1_controlled_overlap_transformers.py`

The fixed evaluation set contains the same 1,000 primary-benchmark instances.
Each model compares:
1. full cleaned training (68,625 rows),
2. removal of the 5,070 rows associated with the 985 shared Tweet IDs,
3. five random-removal controls with the same training size and exact
   sentiment-class counts as the overlap-purged condition.

The model/training seed is fixed at 42 for these controlled comparisons to
focus the contrast on training-corpus composition. Paired bootstrap intervals
use the same evaluation-instance resamples.

Run:

```bash
python src/robustness/reviewer1_controlled_overlap_dnn.py
python src/robustness/reviewer1_controlled_overlap_transformers.py --model bert
python src/robustness/reviewer1_controlled_overlap_transformers.py --model roberta
```

Outputs are generated locally under:
- `results/reviewer1/controlled_overlap_dnn/`
- `results/reviewer1/controlled_overlap_bert/`
- `results/reviewer1/controlled_overlap_roberta/`

## 4. Shared Tweet-ID characterization

Reviewer request: make the overlap mechanism more interpretable with a
similarity-bin breakdown and examples.

Added:
- `src/robustness/reviewer1_overlap_characterization.py`

Run:

```bash
python src/robustness/reviewer1_overlap_characterization.py
```

Outputs:
- `results/reviewer1/overlap_overview.csv`
- `results/reviewer1/overlap_similarity_bins.csv`
- `results/reviewer1/overlap_representative_examples.csv`

The script deliberately does not infer that a pair is a retweet, duplicate,
or paraphrase solely from Tweet ID or string similarity. Representative pairs
are saved for manual interpretation.

## 5. LLM pretraining contamination

No local group split can prove absence of benchmark exposure during external
LLM pretraining. Revision response should therefore:
- explicitly separate task-specific train/test overlap from unknown external
  pretraining contamination;
- state that the latter cannot be verified from the locally deployed model
  artifacts;
- avoid claiming that group-disjoint evaluation eliminates LLM contamination.

## 6. Reasoning-enhanced prompting

Revision discussion should explain the observed degradation cautiously rather
than claiming a demonstrated mechanism. A defensible interpretation is that
the structured relevance-first decision procedure may overconstrain the small
3B–4B models or alter decision boundaries between Neutral/Irrelevant and
polar classes. Because intermediate reasoning traces were not collected, the
mechanism remains a hypothesis rather than a directly observed cause.

## 7. McNemar wording

Clarify in the Abstract/Results that the DNN-vs-BERT McNemar comparison uses
the selected seed-42 model realizations, whereas the main neural/Transformer
benchmark summaries report five-seed means and standard deviations.

## 8. DNN Irrelevant-class result

Add a short interpretation that class frequency alone does not determine
class-level F1. The very high Irrelevant F1 under the primary benchmark should
be interpreted together with the shared-ID structure and the group-disjoint
results, rather than as evidence that the least frequent class is intrinsically
easy.

## 9. Few-shot demonstration provenance

State prominently that the original nine LLM configurations are not a fully
controlled cross-model prompt comparison:
- Llama uses one training example per class selected with a fixed seed;
- Qwen/Gemma use fixed illustrative examples.

The repository already includes
`src/genai/controlled_few_shot_comparison.py` for an optional identical
four-shot comparison.

## 10. Writing revision

After numerical results are finalized:
- shorten long sentences;
- lead result paragraphs with interpretation before dense numbers;
- reduce repeated reporting of values already visible in tables;
- emphasize what each analysis changes about the reliability/generalization
  conclusion.

## 11. Execution status — 22 December 2026

- Controlled-overlap DNN: [Actions run 50971994722](https://github.com/stavroulakridera/entity-level-sentiment-classification/actions/runs/50971994722), successful. Artifact `reviewer1-controlled-dnn`, ID 17511940848, includes metrics, summary, predictions and paired bootstrap. Independently checked 7 conditions, 1,000 identical labeled evaluation rows per condition, and recomputed accuracy and macro-F1 from all 7,000 predictions.

| Condition | Accuracy | Macro-F1 |
|---|---:|---:|
| Full | 0.976 | 0.976345 |
| Matched random removal (mean, five removal seeds) | 0.974 | 0.974417 |
| Purged | 0.557 | 0.544129 |

The matched-control mean minus purged macro-F1 is 0.430288 (paired instance bootstrap 95% CI 0.400761–0.460646; 2,000 resamples). The training/model seed is fixed at 42 for this controlled comparison; the five removal seeds are distinct from the five training seeds in the group-disjoint protocol. Do not frame this as evidence of external LLM pretraining exposure.

- Code verification: [Actions run 50972000918](https://github.com/stavroulakridera/entity-level-sentiment-classification/actions/runs/50972000918), successful (compilation, group splits, metric logic, frozen input checks).
- At the 22 December recorded status, group-disjoint BERT/RoBERTa and controlled-overlap Transformers were still pending. See the 23 December update below.
- Final manuscript tables, paired statistical analysis and reviewer response remain open until validated outputs are available. No merge to main.

## 12. Execution update — 23 December 2026

- Group-disjoint five-seed BERT (corrected Kaggle v4) and RoBERTa (Kaggle v3) completed and all 68,650 prediction rows were independently aligned against the frozen test set; metrics and two-model paired cluster bootstrap recomputed. See [Transformer checkpoint audit](TRANSFORMER_CHECKPOINT_AUDIT.md) for per-class and aggregate results and qualifications. The original BERT v3 checkpoint restoration was not accepted. The full model checkpoint hashes have not been independently rehashed.
- The separate 14 controlled-overlap Transformer runs (seven conditions per model, fixed model seed 42, five matched removal seeds) were submitted as private Kaggle notebook version 5, with two T4 GPUs. Observed status at submission: **Queued**. Source commit `7698188a3aed9b75de75e326d65797bf8ac3f6e0` requires strict development-selected checkpoint restoration and rejects unverified cached condition outputs. No numerical results claimed before execution and validation. No paid service selected.
- Outstanding: corrected DNN/CNN artifact audit and four-model comparison, controlled-overlap Transformer completion, other reviewer-specific analysis and revision of original manuscript/rebuttal. Reconcile against original reviewer report and obtain actual independent human ratings if required. No merge to main.
