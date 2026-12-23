# Reliability and Generalization of Supervised Models and Large Language Models in Entity-Level Sentiment Classification

Research code for the manuscript by **Stavroula Kridera and Andreas Kanavos** (Department of Informatics, Ionian University, Greece).

**Journal:** *Frontiers in Artificial Intelligence*  
**Research Topic:** [Societal Implications of Artificial Intelligence and Natural Language Processing: Trust, Ethics, and Human-Centered AI](https://www.frontiersin.org/research-topics/81031/societal-implications-of-artificial-intelligence-and-natural-language-processing-trust-ethics-and-human-centered-ai)

This is a **code-first research repository**. It provides the experimental scripts, original and processed input datasets, prompt templates, software environment and basic validation tests. **Generated predictions, metrics, figures, logs and checkpoints are not version-controlled**. Scripts create their results locally under `results/`.

## Research scope

Four-class, target-aware Twitter sentiment classification (**Negative, Neutral, Positive, Irrelevant**), including:

- Five traditional ML classifiers: Multinomial Naive Bayes, Logistic Regression, Linear SVM, SGD and Random Forest.
- Five supervised deep learning models: TF–IDF DNN, CNN, LSTM, GRU and BiLSTM.
- Two fine-tuned Transformers: BERT-base and RoBERTa-base.
- Three locally run generative LLMs: Llama 3.2 3B, Qwen2.5 3B and Gemma 3 4B, with zero-shot, four-shot and reasoning-guided prompting.

Supervised models have **Tweet-only** and **Entity+Tweet** variants. The main stochastic experiments use **five seeds: 42, 52, 62, 72, 82**.

## Repository structure

```text
data/
  raw/                   Original Twitter CSV files
  processed/             Cleaned CSVs and Entity+Tweet representations
  group_disjoint/        Frozen Tweet-ID-separated training/test input files
src/
  preprocessing/         Cleaning and input preparation
  ml/                    Five traditional ML classifier families
  dl/                    DNN, CNN, LSTM, GRU, BiLSTM
  transformers/          BERT and RoBERTa
  genai/                 Llama/Qwen/Gemma scripts, plus controlled four-shot test
  robustness/            Overlap controls, group splits, entity-only and robustness tests
  evaluation/            Metric calculation and comparison
  statistical_evaluation/ Bootstrap confidence intervals and McNemar tests
prompts/                 Original prompt templates
environment/             Software and local LLM version snapshots
tests/                   Small reproducibility tests
docs/EXPERIMENTS.md      Full experiment-to-script reference
requirements.txt
results/                  GENERATED LOCALLY; ignored by Git
```

Historical duplicate source files have been removed from the working tree; previous versions are recoverable through Git history.

## Setup

Execute from the **repository root** in the Python environment specified for the experiment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For the local GenAI scripts install and start [Ollama](https://ollama.com/) and download the specified models:

```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull gemma3:4b
```

Exact Python-package and Ollama-version snapshots are documented in `environment/`.

## Input preparation

```bash
python src/preprocessing/sentiment_analysis.py
python src/preprocessing/create_entity_tweet_data.py
```

The fixed group-disjoint datasets are included in `data/group_disjoint/`. The split-generation script is also retained for auditability; **do not silently overwrite the frozen split** with a new experimental cohort.

## Main supervised experiments

```bash
python src/ml/linear_svm_entity.py
python src/dl/dnn_entity_5seeds.py
python src/dl/cnn_entity_5seeds.py
python src/transformers/bert_entity_5seeds.py
python src/transformers/roberta_entity_5seeds.py
```

The full Tweet-only/Entity+Tweet mapping of all 12 supervised models is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). The original single-run DL scripts are retained to reproduce baseline configurations; the named five-seed scripts are used for multi-seed comparisons.

## Original nine LLM configurations

```bash
python src/genai/llama_zero_shot_ollama.py
python src/genai/llama_few_shot_ollama.py
python src/genai/llama_reasoning_ollama.py
python src/genai/qwen_zero_shot_ollama.py
python src/genai/qwen_few_shot_ollama.py
python src/genai/qwen_reasoning_ollama.py
python src/genai/gemma_zero_shot_ollama.py
python src/genai/gemma_few_shot_ollama.py
python src/genai/gemma_reasoning_ollama.py
```

The original few-shot protocols differ: Llama draws one example per sentiment class from the training data; Qwen and Gemma use fixed illustrative examples. The nine original experiments are therefore descriptive across model/prompt configurations, **not a single identical-prompt model comparison**.

## Generalization, overlap and robustness experiments

The complete experiment-to-script reference is [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). The following commands reproduce the experiment protocols with local outputs:

```bash
python src/robustness/reviewer1_overlap_characterization.py
python src/robustness/run_controlled_overlap.py
python src/robustness/reviewer1_controlled_overlap_dnn.py
python src/robustness/reviewer1_controlled_overlap_transformers.py --model all
python src/robustness/group_ml_evaluation.py
python src/robustness/run_group_neural_5seeds.py --model all
python src/robustness/group_bert_entity_5seeds.py
python src/robustness/group_roberta_entity_5seeds.py
python src/robustness/reviewer2_entity_disjoint_ml.py
python src/robustness/group_qwen_few_shot_ollama.py
python src/genai/controlled_few_shot_comparison.py --model all
```

The fixed evaluation cohorts remain unchanged. Conventional group-disjoint ML experiments use both input representations over five partitions, with five training seeds for Linear SVM, SGD and RF, and a single deterministic fit for MNB and LR. That runner also implements the alternative entity–text deduplication policy.

The original and controlled-overlap Transformers use concatenated input; the group-disjoint Transformer scripts use native sentence-pair encoding. For resumable Transformer training, use [the GPU notebook](notebooks/reviewer_gpu_resume.ipynb) or `python src/robustness/run_reviewer_gpu.py --persistent-root /path/to/private/storage --model all`. The checkpoint validation procedure and recorded execution provenance are documented in [TRANSFORMER_CHECKPOINT_AUDIT.md](docs/TRANSFORMER_CHECKPOINT_AUDIT.md). Keep checkpoints private and record the actual executed configurations and output provenance.

For the CPU group-ML and paired-statistics reference environment, use Python 3.12.16 and `environment/requirements-group-ml.txt` in a separate virtual environment. The full environment snapshots provide the other experiment dependencies. Run scripts from the repository root.

## Statistical and error analyses

```bash
python src/evaluation/recompute_class_metrics.py
python src/statistical_evaluation/statistical_significance_analysis.py
python src/statistical_evaluation/reviewer2_entity_conditioning_stats.py --input-dir results/tables --out results/entity_conditioning_stats
python src/statistical_evaluation/paired_group_statistics.py
python src/robustness/reviewer2_dataset_diagnostics.py
```

Human annotations are independently completed using the blinded sheet generated by the dataset diagnostics script. Keep the labels and hidden key local. Calculate agreement with:

```bash
python src/evaluation/human_annotation_agreement.py --annotations /path/to/completed.csv --key /path/to/key.csv
```

The paired group statistics require the generated ML, five-seed DNN/CNN, and single-run group Qwen predictions. See the experiment reference for the input paths and aggregation rules. No output is inferred from the presence of training code.

## Manuscript figures

Generate vector PDF figures from local experimental outputs with `python src/visualization/generate_figures.py`. See [the figure-generation reference](src/visualization/README.md) for all required input files and the standalone methodological diagram.

## Code and output policy

The repository provides source code, public dataset inputs, prompt templates, tests, and technical documentation. Generated predictions, metrics, figures, logs and checkpoints remain local under ignored output paths. Git history retains earlier source versions. The smoke-test workflow checks syntax, input split integrity, and reporting logic without training models or running Ollama. Full training workflows are manually dispatched.
