# Experiment inventory and commands

All scripts are run from the repository root. Outputs are generated locally
under `results/` and are ignored by Git.

## Data preparation

| Experiment or check | Script |
| --- | --- |
| Clean raw data | `src/preprocessing/sentiment_analysis.py` |
| Create entity-aware inputs | `src/preprocessing/create_entity_tweet_data.py` |
| Audit train/test related-ID overlaps | `src/robustness/tweet_id_leakage_audit.py` |
| Rebuild a group-disjoint split (only if intentionally needed) | `src/robustness/group_disjoint_split.py` |

Frozen inputs are already saved in `data/group_disjoint/`. Do not
silently regenerate them when replicating existing comparisons.

## Standard supervised experiments

| Family | Tweet-only | Entity+Tweet |
| --- | --- | --- |
| Naive Bayes | `src/ml/naive_bayes.py` | `src/ml/naive_bayes_entity.py` |
| Logistic Regression | `src/ml/logistic_regression.py` | `src/ml/logistic_regression_entity.py` |
| Linear SVM | `src/ml/linear_svm.py` | `src/ml/linear_svm_entity.py` |
| SGD | `src/ml/sgd_classifier.py` | `src/ml/sgd_entity.py` |
| Random Forest | `src/ml/random_forest.py` | `src/ml/random_forest_entity.py` |
| DNN (five seeds) | `src/dl/dnn_tweet_only_5seeds.py` | `src/dl/dnn_entity_5seeds.py` |
| 1D CNN (five seeds) | `src/dl/cnn_tweet_only_5seeds.py` | `src/dl/cnn_entity_5seeds.py` |
| LSTM (five seeds) | `src/dl/lstm_tweet_only_5seeds.py` | `src/dl/lstm_entity_5seeds.py` |
| GRU (five seeds) | `src/dl/gru_tweet_only_5seeds.py` | `src/dl/gru_entity_5seeds.py` |
| BiLSTM (five seeds) | `src/dl/bilstm_tweet_only_5seeds.py` | `src/dl/bilstm_entity_5seeds.py` |
| BERT (five seeds) | `src/transformers/bert_tweet_only_5seeds.py` | `src/transformers/bert_entity_5seeds.py` |
| RoBERTa (five seeds) | `src/transformers/roberta_tweet_only_5seeds.py` | `src/transformers/roberta_entity_5seeds.py` |

Original single-run DL scripts are retained for historical baselines. The
five-seed versions are preferred for manuscript-comparable stochastic runs.

## Original LLM experiments

All scripts are in `src/genai/`.

| Model | Zero-shot | Four-shot | Reasoning-guided |
| --- | --- | --- | --- |
| Llama 3.2 3B | `llama_zero_shot_ollama.py` | `llama_few_shot_ollama.py` | `llama_reasoning_ollama.py` |
| Qwen2.5 3B | `qwen_zero_shot_ollama.py` | `qwen_few_shot_ollama.py` | `qwen_reasoning_ollama.py` |
| Gemma 3 4B | `gemma_zero_shot_ollama.py` | `gemma_few_shot_ollama.py` | `gemma_reasoning_ollama.py` |

Exact original prompt templates are preserved under `prompts/`.
The original Llama four-shot demonstrations come from the training set;
Qwen and Gemma use fixed illustrative examples.

## Generalization, overlap and robustness experiments

| Experiment | Script |
| --- | --- |
| Linear SVM Tweet-only | `src/robustness/group_linear_svm.py` |
| Linear SVM Entity+Tweet | `src/robustness/group_linear_svm_entity.py` |
| DNN with Tweet-ID-disjoint internal development | `src/robustness/group_dnn_entity.py` |
| CNN with Tweet-ID-disjoint internal development | `src/robustness/group_cnn_entity.py` |
| Five-seed corrected group DNN and CNN | `src/robustness/run_group_neural_5seeds.py --model all` |
| Five-seed group-disjoint BERT | `src/robustness/group_bert_entity_5seeds.py` |
| Qwen four-shot on group-disjoint cohort | `src/robustness/group_qwen_few_shot_ollama.py` |
| Controlled Tweet-ID purging and class-count-matched random removal | `src/robustness/run_controlled_overlap.py` |
| Five group-disjoint cohorts and entity-only/majority baselines | `src/robustness/run_controlled_overlap.py` |
| Quantitative similarity and overlap distribution | `src/robustness/reviewer1_overlap_characterization.py` |
| Controlled overlap DNN | `src/robustness/reviewer1_controlled_overlap_dnn.py` |
| Controlled overlap BERT and RoBERTa | `src/robustness/reviewer1_controlled_overlap_transformers.py --model all` |
| Five-seed group-disjoint RoBERTa | `src/robustness/group_roberta_entity_5seeds.py` |
| All five group-disjoint ML models, both input conditions, five training seeds for stochastic models, deduplication sensitivity | `src/robustness/group_ml_evaluation.py` |
| Entity-disjoint evaluation and entity-only/majority baselines | `src/robustness/reviewer2_entity_disjoint_ml.py` |
| Controlled identical four-shot prompt across Llama/Qwen/Gemma | `src/genai/controlled_few_shot_comparison.py --model all` |

The five-seed DNN/CNN runner passes `SENTIMENT_SEED` to the existing
group-aware DNN/CNN scripts. Outputs from different seeds are aggregated
locally; original result files are not required in the public repository.

The controlled overlap runner fits Linear SVM, LR, MNB and SGD using
training-only TF–IDF. It holds the original validation cohort fixed and
compares full training, removal of all related Tweet-ID rows, and five
random removals from non-overlapping rows with exactly matched class counts.
The same runner preserves the frozen group split and evaluates four
resampled 90/10 Tweet-ID-disjoint cohorts (integer IDs, seeds 52, 62, 72, 82),
including one-hot entity-only logistic regression and majority-class baselines.
Outputs are written to `results/controlled_overlap/`; the paired bootstrap
uses 2,000 joint test-row resamples and is conditional on the fitted models
and sampled controls. The CPU group-ML reference environment is specified in `environment/requirements-group-ml.txt`. Record the environment used for each experiment.

## Statistical and error analyses

| Analysis | Script |
| --- | --- |
| Consolidated model comparison | `src/evaluation/all_models_comparison.py` |
| Class precision, recall, F1 and invalid-output-aware metrics | `src/evaluation/recompute_class_metrics.py` |
| Bootstrap intervals and Holm-adjusted McNemar comparisons | `src/statistical_evaluation/statistical_significance_analysis.py` |
| Paired Macro-F1 intervals for fixed-cohort overlap controls | `src/robustness/run_controlled_overlap.py` |
| Representative per-class classification errors | `src/evaluation/export_class_errors.py` |
| Group-disjoint cluster intervals and Holm-adjusted sign permutations | `src/statistical_evaluation/paired_group_statistics.py` |
| Paired multi-seed entity-conditioning significance | `src/statistical_evaluation/reviewer2_entity_conditioning_stats.py` |
| Dataset-quality diagnostics and blinded annotation sample | `src/robustness/reviewer2_dataset_diagnostics.py` |
| Independent human annotation agreement and Cohen’s kappa | `src/evaluation/human_annotation_agreement.py` |
| Five-seed neural/Transformer metric reconciliation | `src/evaluation/reviewer_group_report.py` |

Statistics require locally generated row-level predictions as inputs.

## Interpretation

Original standard validation shares Tweet-ID groups with cleaned training.
Group-disjoint evaluation uses an alternative set of test samples. Hence
differences between the two protocols must not be interpreted as a causal
measure of leakage. The fixed-cohort matched-removal comparison evaluates
the contrast between related and unrelated training-row removal at equal
training size and class counts. Results need not be published in GitHub for the
experiment scripts to be complete or useful.

## Generated prediction inputs for paired analyses

Run the five-classifier group-ML evaluation, five-seed DNN/CNN runner,
and Qwen group-disjoint inference before `paired_group_statistics.py`.
The default prediction inputs are `results/group_ml/predictions.csv.gz`
and `results/tables/group_{dnn,cnn}_entity_groupaware_5seeds_predictions.csv`
and `results/tables/group_qwen_few_shot_predictions.csv`. The script
validates identifiers and reference labels before paired analysis.
The 2,000 cluster-bootstrap draws average metrics over fixed fitted
seeds; the 20,000 sign permutations assess paired correctness with Holm
correction across the six frozen comparisons. Macro-F1 intervals are
unadjusted. Partition summaries average scores across seeds before
calculating partition variability. No raw predictions are required in Git.

The blinded annotation sample and reference key must be stored separately
until annotation is complete. Agreement computation rejects incomplete
labels, mismatched item identities and incorrect class counts.
