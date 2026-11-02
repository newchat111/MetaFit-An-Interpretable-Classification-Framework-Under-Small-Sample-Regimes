"""LLM decision-tree representation, threshold fitting, and prediction."""

import copy
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .utils.eval import evaluate


class LLMDecisionTree:
    """
    Expects the JSON object described by PromptBuilder. Arrays use feature_names
    order; DataFrame columns are reordered automatically. Range thresholds are
    resolved by the trainer before prediction.
    """

    def __init__(
        self,
        model_json: dict[str, Any],
        rationale: str | None = None,
        *,
        feature_names: list[str] | np.ndarray | pd.Index | None = None,
    ) -> None:
        # Copy the proposal so fitting thresholds does not change the caller's JSON.
        # Store class labels and map feature names to their positions in input rows.
        self.model_json = copy.deepcopy(model_json)
        self.rationale = rationale if rationale is not None else model_json.get("rationale", "")
        self.model_json["rationale"] = self.rationale
        self.classes_ = np.asarray(self.model_json["classes"])
        self.feature_names_in_ = np.asarray(feature_names, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        self._feature_indices = {name: i for i, name in enumerate(self.feature_names_in_)}
        # Keep the original proposal separately from the working tree.
        self.proposal_json = copy.deepcopy(self.model_json)

    def optimize(
        self,
        base_data: pd.DataFrame,
        de_config: dict[str, Any] | None = None,
        metric: str = "f1",
    ) -> "LLMDecisionTree":
        """Maximize accuracy, precision, recall, f1, or roc_auc; return self.

        Precision, recall, and F1 use macro averaging. ``de_config`` accepts
        SciPy options and ``output_col`` (otherwise the single non-feature column).
        """
        nodes, bounds = [], []

        def collect(node: dict[str, Any]) -> None:
            if "value" in node:
                return
            threshold = node["threshold"]
            if isinstance(threshold, dict):
                nodes.append(node)
                bounds.append((threshold["lower"], threshold["upper"]))
            collect(node["left"])
            collect(node["right"])

        collect(self.model_json["tree"])
        if not nodes:
            return self

        config = dict(de_config or {})
        output_col = config.pop("output_col", None)
        if output_col is None:
            output_col, = base_data.columns.difference(self.feature_names_in_)
        y_true = base_data[output_col].to_numpy()
        metrics = {
            "accuracy": accuracy_score,
            "precision": precision_score,
            "recall": recall_score,
            "f1": f1_score,
        }

        def objective(thresholds: np.ndarray) -> float:
            for node, threshold in zip(nodes, thresholds):
                node["threshold"] = float(threshold)
            if metric == "roc_auc":
                probabilities = self.predict_proba(base_data)
                if len(self.classes_) == 2:
                    probabilities = probabilities[:, 1]
                return -roc_auc_score(
                    y_true, probabilities, multi_class="ovr", average="macro", labels=self.classes_
                )
            kwargs = {} if metric == "accuracy" else {"average": "macro", "zero_division": 0}
            return -metrics[metric](y_true, self.predict(base_data), **kwargs)

        result = differential_evolution(objective, bounds, **config)
        for node, threshold in zip(nodes, result.x):
            node["threshold"] = float(threshold)
        return self

    def _prepare_feature_array(self, input_data: pd.DataFrame) -> np.ndarray:
        """HELPER FUNCTION: Convert a DataFrame to a 2D float array in the stored feature order."""
        # Select DataFrame features in the stored order and convert to a float array.
        input_data = input_data.loc[:, self.feature_names_in_]
        return np.asarray(input_data, dtype=float)

    def _traverse(self, row: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """HELPER FUNCTION: Follow one sample from root to leaf, returning the leaf weights and the path."""
        # Follow one sample from root to leaf, recording each split condition.
        # Values <= the threshold go left; larger values go right.
        node = self.model_json["tree"]
        path = []
        while "value" not in node:
            feature, threshold = node["feature"], node["threshold"]
            value = row[self._feature_indices[feature]]
            go_left = value <= threshold
            path.append(f"{feature}={value:g} {'<=' if go_left else '>'} {threshold:g}")
            node = node["left" if go_left else "right"]
        weights = np.asarray(node["value"], dtype=float)
        # Normalize the leaf weights into probabilities in classes_ order.
        return weights / weights.sum(), path

    def predict_proba(self, input_data: pd.DataFrame) -> np.ndarray:
        """Return normalized leaf weights in classes_ order."""
        # Traverse every sample and collect one probability row per sample.
        return np.asarray([self._traverse(row)[0] for row in self._prepare_feature_array(input_data)]).reshape(
            -1, len(self.classes_)
        )

    def predict(self, input_data: pd.DataFrame) -> np.ndarray:
        """Return one class label per DataFrame row or 2D array row."""
        # Map the largest probability's column index back to its class label.
        return self.classes_[self.predict_proba(input_data).argmax(axis=1)]

    def show(self) -> str:
        """Return readable tree JSON; display with print(tree.show())."""
        # Serialize the working tree, including any fitted threshold values.
        return json.dumps(self.model_json, indent=2, ensure_ascii=False)

    def show_fig(
        self,
        output_path: str | None = None,
        *,
        leaf_prefix: str = "M",
        font_family: str = "DejaVu Sans",
        font_dir: str | None = None,
    ):
        """Return a compact Matplotlib figure of the fitted decision tree.

        With output_path (a file stem or PNG/SVG path), save a PNG, an outlined
        SVG for PowerPoint, and an editable SVG. Feature names are unchanged.
        Defaults to Matplotlib's bundled DejaVu Sans. To use Times New Roman,
        specify font_family and install it or supply font_dir. Thresholds must be fitted
        numbers, not unresolved intervals. In notebooks, use display(fig).

        Example: fig = tree.show_fig("results/metafit_tree")
        """
        from pathlib import Path
        import matplotlib.pyplot as plt
        from .utils.tree_plot import draw_tree_diagram

        figure = draw_tree_diagram(
            self.model_json, leaf_prefix=leaf_prefix,
            font_family=font_family, font_dir=font_dir,
        )
        if output_path is not None:
            path = Path(output_path)
            if path.suffix.lower() in {".png", ".svg", ".pdf"}:
                path = path.with_suffix("")
            path.parent.mkdir(parents=True, exist_ok=True)
            options = {"dpi": 300, "bbox_inches": "tight", "facecolor": "white"}
            with plt.rc_context({"svg.fonttype": "path"}):
                figure.savefig(path.with_name(path.name + ".svg"), **options)
            with plt.rc_context({"svg.fonttype": "none"}):
                figure.savefig(path.with_name(path.name + "_editable.svg"), **options)
            figure.savefig(path.with_name(path.name + ".png"), **options)
        return figure

    def explain(self) -> str:
        """Return the LLM's rationale for the tree."""
        # This currently explains the whole tree; input_data is unused.
        return self.rationale


class Candidate:
    """Evaluate a fitted tree on data containing train, val, and full_train splits."""

    def __init__(
        self,
        tree: LLMDecisionTree,
        update: int,
        index: int,
        data: dict[str, pd.DataFrame],
        output_col: str,
    ) -> None:
        self.tree = tree
        self.update = update
        self.candidate_index = index
        self.metrics = {
            split: evaluate(tree, data[split], output_col)
            for split in ("train", "val")
        }
        self.full_train_metrics = evaluate(tree, data["full_train"], output_col)
        self.bootstrap_mean = None
        self.bootstrap_std = None
        self.bootstrap_valid_trials = 0

    def evaluate_bootstrap(
        self,
        data: pd.DataFrame,
        output_col: str,
        bootstrap_indices: list[np.ndarray],
        metric: str = "f1",
    ) -> None:
        """Evaluate shared validation resamples and store their score statistics."""
        scores = [
            evaluate(self.tree, data.iloc[indices], output_col)[metric]
            for indices in bootstrap_indices
        ]
        scores = [value for value in scores if value is not None]
        self.bootstrap_mean = float(np.mean(scores)) if scores else -float("inf")
        self.bootstrap_std = float(np.std(scores)) if scores else None
        self.bootstrap_valid_trials = len(scores)
