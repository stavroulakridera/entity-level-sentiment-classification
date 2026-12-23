# Manuscript figures

The figure generator reads the local outputs of the experiment scripts and
writes vector PDF figures. It does not fit models, infer labels, or contain
numerical experimental results. The plots represent the same data and
aggregation rules as the manuscript; the typography and layout need not be
pixel-identical to earlier exported PDFs.

From the repository root:

```bash
python src/visualization/generate_figures.py
```

Generate individual figures before all result files are available:

```bash
python src/visualization/generate_figures.py --figure similarity --figure entity --figure bootstrap
```

Use `--results /path/to/experiment/results` to select a local result directory,
and `--out /path/to/private/figures` to select the destination. The defaults are
`results/` and `results/figures/`, respectively. Missing, incomplete or invalid
inputs raise errors; the script never estimates or substitutes absent values.

| Figure PDF | Selector | Input paths relative to results/ |
| --- | --- | --- |
| tweet_similarity_distribution.pdf | similarity | reviewer1/overlap_similarity_bins.csv |
| controlled_overlap_performance.pdf | controlled | controlled_overlap/metrics.csv and paired_bootstrap.csv; reviewer1/controlled_overlap_{dnn,bert,roberta}/metrics.csv and paired_bootstrap.csv |
| controlled_overlap_effects.pdf | controlled | Same seven-model controlled comparison files |
| group_disjoint_comparison.pdf | group | tables/*_results.csv for the original benchmark, five-seed DNN/CNN/Transformer and group Qwen results; group_ml/metrics.csv |
| entity_conditioning_comparison.pdf | entity | group_ml/entity_conditioning_differences.csv; reviewer2/entity_disjoint_ml/fold_metrics.csv |
| classification_confusion_matrices.pdf | confusion | derived/confusion_counts.csv from recompute_class_metrics.py |
| group_disjoint_bootstrap_intervals.pdf | bootstrap | group_statistics/frozen_model_cluster_ci.csv from paired_group_statistics.py |

For the group comparison, the original conventional ML inputs are the
Entity+Tweet results for the five classifiers, original neural and Transformer
inputs are each the five-seed Entity+Tweet result files, and Qwen inputs are
the original and frozen-group few-shot results. Place the verified five-seed
GPU output CSVs in the expected local `results/tables/` directory, preserving
their filenames and provenance. Do not mix provisional and verified runs.

The controlled comparison uses one full-training score, one purged score and
five size-and-class-matched random-removal scores per model. The latter error
bars show the sample standard deviations across removal seeds. The effect
panel uses the corresponding paired bootstrap intervals.

The entity-conditioning figure uses five partition-level differences averaged
over training seeds as applicable and five entity-fold differences. Diamonds
are means, circles individual differences, and lines observed ranges. The
confusion matrices display mean counts across five seeds for DNN and BERT,
and single-run counts for Linear SVM and Qwen; shading shows the fraction
of actual-class instances, including an invalid-output column if needed.

The methodological diagram is provided as a standalone TikZ source:
`methodological_framework.tex`. Compile it with a LaTeX installation including
TikZ and the standalone class, e.g.:

```bash
pdflatex -output-directory=results/figures src/visualization/methodological_framework.tex
```

The Python unit test uses temporary synthetic inputs to verify the plotting
paths and missing-input checks. It does not publish figures or results.
