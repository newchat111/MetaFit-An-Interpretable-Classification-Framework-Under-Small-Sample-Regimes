# Diabetes US

The local dataset ID is `diabetes_us`. It uses the same CSV/XML layout as the
other datasets and is discovered automatically by `UCIRegistry`.

- CSV: `data/uci/datasets/diabetes_us/diabetes_us.csv`
- Metadata: `data/uci/datasets_meta/diabetes_us/description.xml`
- Target: `target`, where 1 means readmission within 30 days and 0 means later
  readmission or no readmission.

The table contains 101,766 encounters and 50 predictors. It copies the cleaned
table used by the original experiments, `data/csv/processed/diabetes_us.csv`,
renaming only `readmit_30_days` to `target`. That table was prepared from
`data/csv/diabetes-us/diabetic_data.csv` and `IDS_mapping.csv` by the original
`data/physio_processor.py` preprocessing routine. The alternate
`diabetic_preprocessed.csv` export is not used because it retains readmission
outcomes as predictors.

The XML description comes from `DIABETES_US` in
`data/physionet_registry.py`, with additional notes describing the prepared
columns and target rename. These original paths describe provenance; the new
experiment does not import or load files from the original project.

From the repository root:

```bash
python tmp/LLM-ssl-v2/exp/exp.py --dataset_id diabetes_us
```

`--dataset_id all` also includes this dataset. The experiment one-hot encodes
categorical columns before creating training, validation, and test splits.
