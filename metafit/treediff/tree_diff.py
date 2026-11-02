"""Leaf-level diagnostics for comparing classification decision trees.

``TreeDiff`` compares two fitted trees on the same labeled DataFrame.  Its
regret matrix decomposes the global zero-one-loss difference into contributions
from pairs of leaves that receive the same samples.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from .utils import make_tree_adapter


class TreeDiff:
    """Compare two classification decision trees on a labeled DataFrame.

    Parameters
    ----------
    tree_a, tree_b:
        A fitted MetaFit LLMDecisionTree, sklearn DecisionTreeClassifier,
        or nested-tree dictionary. Legacy MetaFit wrappers are also accepted.
        Dictionaries may be either the full
        ``{"tree": ..., "classes": [...]}`` output or a raw tree dictionary.
    data:
        Labeled, preprocessed DataFrame. Every column other than ``target_col``
        is treated as a feature, in DataFrame order.
    target_col:
        Name of the ground-truth classification-label column.

    Notes
    -----
    ``regret_matrix`` uses zero-one loss and divides every leaf-pair loss
    difference by ``len(data)``. Therefore its entries sum to the global error
    rate of ``tree_a`` minus the global error rate of ``tree_b``.
    Use LLMDecisionTree.show_fig() to draw a MetaFit tree.
    """

    def __init__(
        self,
        tree_a: Any,
        tree_b: Any,
        data: pd.DataFrame,
        target_col: str,
    ) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if target_col not in data.columns:
            raise ValueError(f"target_col {target_col!r} is not a DataFrame column.")
        if data.empty:
            raise ValueError("data must contain at least one row.")

        self.data = data.copy()
        self.target_col = target_col
        self.feature_cols = [column for column in data.columns if column != target_col]
        if not self.feature_cols:
            raise ValueError("data must contain at least one feature column.")
        if self.data[self.feature_cols].isna().any().any():
            raise ValueError("data feature columns must not contain missing values.")

        inferred_classes = np.asarray(sorted(self.data[target_col].dropna().unique().tolist()))
        if inferred_classes.size == 0:
            raise ValueError("target_col must contain at least one non-missing label.")
        if self.data[target_col].isna().any():
            raise ValueError("target_col must not contain missing labels.")

        self._tree_a = make_tree_adapter(
            tree_a, "tree_a", self.feature_cols, inferred_classes
        )
        self._tree_b = make_tree_adapter(
            tree_b, "tree_b", self.feature_cols, inferred_classes
        )
        self._assignments: pd.DataFrame | None = None
        self._regret: pd.DataFrame | None = None

    def leaf_assignments(self) -> pd.DataFrame:
        """Return leaf IDs, predictions, labels, and decision paths per sample."""
        if self._assignments is None:
            x = self.data[self.feature_cols].to_numpy(dtype=float)
            columns = {"true_label": self.data[self.target_col].to_numpy()}
            for name, adapter in (("tree_a", self._tree_a), ("tree_b", self._tree_b)):
                routes = [adapter.route(row) for row in x]
                lookup = adapter.leaf_lookup
                columns[f"{name}_leaf_id"] = [leaf_id for leaf_id, _ in routes]
                columns[f"{name}_prediction"] = [prediction for _, prediction in routes]
                columns[f"{name}_path"] = [lookup[leaf_id].path for leaf_id, _ in routes]
            self._assignments = pd.DataFrame(columns, index=self.data.index.copy())
        return self._assignments.copy()

    def regret_matrix(self) -> pd.DataFrame:
        """Return globally normalized leaf-pair zero-one-loss regret.

        Positive cells indicate a region where ``tree_a`` makes more errors
        than ``tree_b``. Every cell is normalized by the total number of rows,
        rather than by its leaf-pair support.
        """
        if self._regret is None:
            assignments = self.leaf_assignments()
            y_true = assignments["true_label"]
            tree_a_loss = (assignments["tree_a_prediction"] != y_true).astype(float)
            tree_b_loss = (assignments["tree_b_prediction"] != y_true).astype(float)
            losses = tree_a_loss - tree_b_loss
            contributions = assignments.assign(_regret=losses).groupby(
                ["tree_a_leaf_id", "tree_b_leaf_id"], sort=False
            )["_regret"].sum()

            index = [leaf.leaf_id for leaf in self._tree_a.leaves]
            columns = [leaf.leaf_id for leaf in self._tree_b.leaves]
            matrix = pd.DataFrame(0.0, index=index, columns=columns)
            for (tree_a_leaf, tree_b_leaf), value in contributions.items():
                matrix.loc[tree_a_leaf, tree_b_leaf] = float(value) / len(self.data)
            matrix.index.name = "tree_a_leaf"
            matrix.columns.name = "tree_b_leaf"
            self._regret = matrix
        return self._regret.copy()

    def show_regret_matrix(self, *, show_paths: bool = False):
        """Return a heatmap with compact leaf IDs by default.

        Set show_paths=True to include wrapped decision paths in tick labels.
        Full paths are also available in leaf_summary().
        """
        from textwrap import fill
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm

        matrix = self.regret_matrix()
        max_abs_value = float(np.abs(matrix.to_numpy()).max())
        def tick_label(adapter, leaf_id):
            if not show_paths:
                return leaf_id
            leaf = adapter.leaf_lookup[leaf_id]
            return leaf_id + "\n" + fill(leaf.path, width=36)

        x_labels = [tick_label(self._tree_b, leaf_id) for leaf_id in matrix.columns]
        y_labels = [tick_label(self._tree_a, leaf_id) for leaf_id in matrix.index]
        figure_width = max(9.0, 4.0 + 1.5 * len(matrix.columns))
        if show_paths:
            figure_width += 4.0
        figure_height = max(5.0, 1.5 + 1.1 * len(matrix.index))
        if show_paths:
            figure_height = max(
                figure_height,
                2.5 + sum(max(1.1, 0.22 * len(label.splitlines())) for label in y_labels),
            )
        fig, axis = plt.subplots(
            figsize=(figure_width, figure_height), layout="constrained"
        )

        if max_abs_value > 0:
            image = axis.imshow(
                matrix.to_numpy(),
                cmap="RdBu_r",
                norm=TwoSlopeNorm(vmin=-max_abs_value, vcenter=0.0, vmax=max_abs_value),
                aspect="auto",
            )
        else:
            image = axis.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")

        axis.set_xticks(range(len(matrix.columns)))
        axis.set_yticks(range(len(matrix.index)))
        axis.set_xticklabels(
            x_labels,
            rotation=45,
            ha="right",
        )
        axis.set_yticklabels(
            y_labels
        )
        axis.set_xlabel("Tree B leaves")
        axis.set_ylabel("Tree A leaves")
        axis.set_title("Leaf-Pair Regret Contributions (Tree A error - Tree B error)")
        colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_label("Regret contribution normalized by total samples")

        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix.iat[row_index, column_index]
                color = "white" if max_abs_value and abs(value) > max_abs_value * 0.55 else "black"
                axis.text(column_index, row_index, f"{value:.3f}", ha="center", va="center", color=color)
        return fig

    def leaf_summary(self) -> pd.DataFrame:
        """Return support, error, and regret contribution information per leaf."""
        assignments = self.leaf_assignments()
        regret = self.regret_matrix()
        rows: list[dict[str, Any]] = []
        for side, adapter, leaf_column, prediction_column in (
            ("tree_a", self._tree_a, "tree_a_leaf_id", "tree_a_prediction"),
            ("tree_b", self._tree_b, "tree_b_leaf_id", "tree_b_prediction"),
        ):
            for leaf in adapter.leaves:
                leaf_rows = assignments[assignments[leaf_column] == leaf.leaf_id]
                error_count = int((leaf_rows[prediction_column] != leaf_rows["true_label"]).sum())
                if side == "tree_a":
                    contribution = float(regret.loc[leaf.leaf_id].sum())
                else:
                    contribution = float(regret[leaf.leaf_id].sum())
                support = len(leaf_rows)
                rows.append(
                    {
                        "tree": side,
                        "leaf_id": leaf.leaf_id,
                        "path": leaf.path,
                        "prediction": leaf.prediction,
                        "support": support,
                        "error_count": error_count,
                        "error_rate": error_count / support if support else 0.0,
                        "regret_contribution": contribution,
                    }
                )
        return pd.DataFrame(rows)

    def sample_disagreements(self) -> pd.DataFrame:
        """Return original data rows where the two trees predict different labels."""
        assignments = self.leaf_assignments()
        disagreement_mask = assignments["tree_a_prediction"] != assignments["tree_b_prediction"]
        augmented = self.data.copy()
        for column in assignments.columns:
            augmented[column] = assignments[column]
        return augmented.loc[disagreement_mask].copy()

    def summary(self) -> dict[str, Any]:
        """Return compact global and highest-contributing-regions diagnostics."""
        assignments = self.leaf_assignments()
        regret = self.regret_matrix()
        flattened = regret.stack()
        max_pair = flattened.idxmax()
        min_pair = flattened.idxmin()
        return {
            "tree_a_error_rate": float(
                (assignments["tree_a_prediction"] != assignments["true_label"]).mean()
            ),
            "tree_b_error_rate": float(
                (assignments["tree_b_prediction"] != assignments["true_label"]).mean()
            ),
            "total_regret": float(regret.to_numpy().sum()),
            "prediction_disagreement_rate": float(
                (assignments["tree_a_prediction"] != assignments["tree_b_prediction"]).mean()
            ),
            "nonempty_leaf_pairs": int(
                assignments[["tree_a_leaf_id", "tree_b_leaf_id"]].drop_duplicates().shape[0]
            ),
            "largest_positive_regret_pair": self._pair_summary(regret, max_pair),
            "largest_negative_regret_pair": self._pair_summary(regret, min_pair),
        }

    def _pair_summary(
        self,
        regret: pd.DataFrame,
        pair: tuple[str, str],
    ) -> dict[str, Any]:
        tree_a_leaf, tree_b_leaf = pair
        assignments = self.leaf_assignments()
        support = int(
            ((assignments["tree_a_leaf_id"] == tree_a_leaf)
             & (assignments["tree_b_leaf_id"] == tree_b_leaf)).sum()
        )
        return {
            "tree_a_leaf_id": tree_a_leaf,
            "tree_a_path": self._tree_a.leaf_lookup[tree_a_leaf].path,
            "tree_b_leaf_id": tree_b_leaf,
            "tree_b_path": self._tree_b.leaf_lookup[tree_b_leaf].path,
            "support": support,
            "regret_contribution": float(regret.loc[tree_a_leaf, tree_b_leaf]),
        }
