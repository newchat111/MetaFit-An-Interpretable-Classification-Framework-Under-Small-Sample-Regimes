"""Edit these descriptions to match your CSV before running run.py."""

ROLE_DESCRIPTION = "You are an expert in the domain of this classification task."

TASK_DESCRIPTION = """<Describe what each row represents, what to classify,
and what each target label means.>"""

FEATURE_DESCRIPTION = """<Describe each predictor on a separate line.
Include units and categorical encodings where applicable.>"""

METADATA = {
    "task": "classification",
    "output_col": "target",  # Replace with your CSV's label column name.
    "role_description": ROLE_DESCRIPTION,
    "context_description": f"{TASK_DESCRIPTION}\n\n{FEATURE_DESCRIPTION}",
}
