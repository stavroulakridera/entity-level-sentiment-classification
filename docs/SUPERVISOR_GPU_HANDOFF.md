# Supervisor handoff — Reviewer 1 (Frontiers revision)

**Manuscript:** Reliability and Generalization of Supervised Models and Large Language Models in Entity-Level Sentiment Classification  
**Authors:** Stavroula Kridera and Andreas Kanavos, Ionian University

This handoff is a reproducible **revision candidate**, not a final results release. The group-disjoint BERT/RoBERTa outputs and the final reviewer response must still be verified. No changes are required on the main branch.

## Quick start on a university GPU workstation

Use an NVIDIA CUDA workstation with sufficient GPU memory (a Tesla T4 with 15 GiB was sufficient to begin the first training run), a compatible NVIDIA driver, Python 3.13, Git, and durable writable storage. Apple MPS is supported by the existing runner, but hardware/software differences must be documented. Do not select paid compute without explicit authorization. A GPU is required; the launcher refuses CPU-only training.

Clone the revision branch:

```bash
git clone --branch reviewer1-revision https://github.com/stavroulakridera/entity-level-sentiment-classification.git
cd entity-level-sentiment-classification
git rev-parse HEAD
python3.13 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r environment/requirements-reviewer-gpu.txt
```

Record the commit printed above. If a CUDA wheel is required for the site's driver, use the official PyTorch installation instructions and keep the pinned base version 2.14.0; record its full build suffix. The isolated virtual environment avoids modifying the system Python/Colab environment or installing unrelated TensorFlow and Ollama dependencies.

Choose a durable path with adequate storage (replace the example with the university's actual storage path). Run only one launcher at a time for a given checkout and output root:

```bash
export REVIEWER_STORAGE="$HOME/frontiers_sentiment_revision"
python src/robustness/launch_reviewer_gpu.py --persistent-root "$REVIEWER_STORAGE" --check-only
python src/robustness/launch_reviewer_gpu.py --persistent-root "$REVIEWER_STORAGE" --model all
```

The check-only command validates the two frozen Git blobs, external Tweet-ID/exact-text separation, dependency versions, accelerator and write access. It performs no training. The launcher then delegates to the original five-seed runner; it does not change model hyperparameters or sampling. The models download from their standard Hugging Face model repositories; Internet access is required for an uncached first run. No personal Google account, API token, or paid service is required.

To run just BERT or RoBERTa, use `--model bert` or `--model roberta`. Repeat the same command using the same checkout commit, absolute output root and environment after an interruption. Do not upgrade dependencies or switch hardware midway through a resumed run. The runner skips validated completed seeds and saves resumable full-state checkpoints every 500 steps, plus epoch checkpoints. Keep the output root on durable storage. Allow tens of GiB for unpruned completed checkpoints; optionally append `--prune-completed-checkpoints` to remove only validated finished seeds' checkpoint weights. Retain the metric/prediction CSVs and manifests. If a prior run is already in progress, continue at its original commit rather than moving its checkpoints to a different commit directory.

## Scientific protocol

- Frozen external group-disjoint data: 61,760 candidate training rows and 6,865 test rows. Training/development is group-aware; 55,628 fit and 6,132 development rows in the observed seed-42 split.
- Models: bert-base-uncased and roberta-base.
- Training seeds: 42, 52, 62, 72, 82. Split seed 42. Each model trains for 3 epochs with max length 128, batch size 16, learning rate 2e-5, native sequence-pair tokenization, and best-model selection on development macro-F1.
- The test set is for final evaluation only. Metrics are validated against the frozen test labels and predictions before a seed is marked complete.
- The separate controlled-overlap experiment uses the historical concatenated-input protocol and a fixed training/model seed (42) with five matched removal seeds. It must not be conflated with five-seed group-disjoint testing.

## Outputs and pending work

Results go to `$REVIEWER_STORAGE/<commit>/` (per-model/per-seed CSVs and COMPLETE markers, checkpoints, and aggregate `tables/`). Send the aggregate result, prediction and summary CSVs, the terminal log, source commit, package versions and accelerator details to the authors for verification. Keep checkpoints and raw generated outputs private rather than committing them to GitHub. See [Reviewer 1 workplan](REVIEWER1_REVISION.md) for controlled-overlap commands and remaining manuscript items. The verified DNN controlled-overlap result is recorded there; Transformer results are not yet certified. Do not merge to main until the authors review final results.
