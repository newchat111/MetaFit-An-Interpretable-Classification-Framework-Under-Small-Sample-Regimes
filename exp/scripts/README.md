# Experiment launchers

These scripts adapt `exp/openml/scripts/official_v2` to the reworked
`exp/exp.py`. The rework counts `update_n` as the total number of updates.

Run all six experiment families from any directory:

```bash
bash tmp/LLM-ssl-v2/exp/scripts/run_all.sh
```

Run another family individually, for example:

```bash
bash tmp/LLM-ssl-v2/exp/scripts/feedback_number/run_feedback_number.sh
```

Each experiment has one launcher covering development sizes 60, 80, and 100
and model seeds 0, 1, and 2. Sizes 60 and 80 use `exact_tree`; size 100 uses
`interval_tree`. All launchers use DeepSeek-V4-Pro.

The metadata/feedback ablations retain `best` selection at sizes 60 and 80
and `llm_polish` at 100. The other experiments use `llm_polish` throughout.
Separate `*_llm_to_ml.sh` ablation launchers have been merged into the main
ablation scripts. Outputs include `n_<size>` to keep sizes separate.

The few-shot sweep currently runs 20 and 30 examples. The feedback-number
sweep currently runs 30 incorrect examples at every development size. Edit
`SHOT_COUNTS` or `FEEDBACK_NUMBERS` to change these sweeps.

Each run uses split seed 114514, nine total updates (formerly three epochs
with three updates each), and five proposals per update. `updates_per_epoch`
defaults to three; sampling restarts with model seed + epoch at each boundary.
Example serialization uses the original fixed seed 114514. API generation and
differential evolution receive the model seed. DE settings are embedded in
the scripts, so no original-package configuration file is needed.

Results are saved to `exp/runs/official_v2/<experiment>/.../<dataset>/results.jsonl`
under `tmp/LLM-ssl-v2`. Use distinct experiment/seed paths to keep runs separate.

Each dataset folder also contains `config.json`, `split.json`,
`training_log.json`, `final_model_selection.json`, and training-progress and
test-performance plots in PNG and SVG format. Results contain MetaFit only,
including per-class metrics, the final tree, its rationale, and tree complexity.
The parent run folder contains `summary.csv` and `dataset_test_performance`
plots. The Overall row averages each metric equally across datasets with an
available score; it does not report variation across seeds.

Resume is enabled by default. Rerunning the same command restores completed
updates and reuses final LLM selection when its prompt is unchanged. Increasing
`update_n` continues training; changing `return_weights` reuses fitted trees.
`TrainerLogger` owns the logs, final reports, and resume state. Its
`training_state.json` records training seeds/settings and data/agent fingerprints.
New runs reject incompatible resume settings; older logs without a footprint
are adopted using the current settings. `--resume false` starts over and overwrites the saved
run. Metrics and plots are regenerated without repeating completed
LLM calls. Resume does not restore a local language model's sampling RNG state.

Regenerate plots from saved files without calling the LLM:

```python
from metafit.utils.analysis import plot_training_progress, plot_test_performance, save_summary

plot_training_progress("exp/runs/seed0/37")
plot_test_performance("exp/runs/seed0/37")
save_summary("exp/runs/seed0")
```

Optional environment overrides:

```bash
DATASET_IDS=37,53 PARALLEL_PROCESSES=2 API_KEY_ENV_VAR=OPENAI_API_KEY \
  bash tmp/LLM-ssl-v2/exp/scripts/scalability/run_scalability.sh
```

`DATA_PATH` defaults to `data/uci`, `BASE_URL` to `https://api.deepseek.com`,
and `API_KEY_ENV_VAR` to `my_OPENAI_API_KEY`, as in the source scripts. Paths
are relative to the reworked project root. The named API-key environment
variable must contain your credential.

## Differences from the original runs

- Dataset selection uses the new UCI registry, currently seven datasets,
  including Diabetes US.
  `all` does not include the old PhysioNet or real-world registries.
- Metadata ablations clear the context and rename encoded features to
  `C1`, `C2`, etc. The saved metadata includes the feature-name mapping.
- Feedback contains a fixed number of errors only. The original shot sweep's
  scheduled mixture of correct and incorrect samples becomes ten error samples.
  A zero feedback budget removes sample feedback but retains the previous tree.
- `llm_polish` uses the existing bootstrap scoring and final LLM selection.
  `best` matches the original bootstrap
  mean selection, with validation score and then earliest update breaking ties.
  Disabling bootstrap evaluation selects by validation score alone.
- Data splitting matches the original stratified DataProcessor algorithm when
  the ordered input data, split sizes, and split seed match. The experiment
  saves the split indices. Batch sampling also matches when the same epoch
  boundaries, few-shot size, stratification, and model seed are used.
- The rework saves MetaFit results only, with its own analysis plots and JSON
  resume records. Original conventional-model baselines are not reproduced. Response parsing accepts
  code fences and surrounding text; failed proposals are skipped, and an update
  is retried when none can be fitted. Attempt details remain in trainer history.
