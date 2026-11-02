"""Internal tree-routing utilities used by :mod:`metafit.treediff`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.tree import DecisionTreeClassifier, _tree


@dataclass(frozen=True)
class Leaf:
    """Metadata needed to describe a leaf in a supported tree."""

    leaf_id: str
    path: str
    prediction: Any


class TreeAdapter:
    """Common interface for routing rows through a classification tree."""

    def __init__(self, name: str, feature_cols: list[str]):
        self.name = name
        self.feature_cols = feature_cols
        self.leaves: list[Leaf] = []

    @property
    def leaf_lookup(self) -> dict[str, Leaf]:
        return {leaf.leaf_id: leaf for leaf in self.leaves}

    def add_leaf(self, prediction: Any, conditions: list[str]) -> Leaf:
        """Assign leaf IDs in left-to-right traversal order."""
        leaf = Leaf(
            leaf_id=f"{self.name}_leaf_{len(self.leaves) + 1}",
            path=" AND ".join(conditions) if conditions else "root",
            prediction=prediction,
        )
        self.leaves.append(leaf)
        return leaf

    def route(self, x: np.ndarray) -> tuple[str, Any]:
        raise NotImplementedError


class MetaFitTreeAdapter(TreeAdapter):
    """Route data through MetaFit's nested ``feature``/``threshold`` tree."""

    def __init__(
        self,
        tree: dict[str, Any],
        classes: np.ndarray,
        name: str,
        feature_cols: list[str],
    ):
        super().__init__(name=name, feature_cols=feature_cols)
        self.tree = tree
        self.classes = np.asarray(classes)
        if self.classes.size == 0:
            raise ValueError(f"{name} must define at least one class label.")
        self._feature_indices = {feature: index for index, feature in enumerate(feature_cols)}
        self._leaf_by_route: dict[tuple[str, ...], Leaf] = {}
        self._validate_and_collect(self.tree, (), [])

    def _validate_and_collect(
        self,
        node: dict[str, Any],
        route: tuple[str, ...],
        conditions: list[str],
    ) -> None:
        if not isinstance(node, dict):
            raise TypeError(f"{self.name} contains a non-object tree node.")

        is_split = "feature" in node or "threshold" in node
        if not is_split:
            if "value" not in node:
                raise ValueError(f"{self.name} leaf nodes must contain a 'value' field.")
            values = np.asarray(node["value"], dtype=float)
            if values.ndim != 1 or values.size != self.classes.size:
                raise ValueError(
                    f"{self.name} leaf value length ({values.size}) must match its "
                    f"number of classes ({self.classes.size})."
                )
            leaf = self.add_leaf(self.classes[int(np.argmax(values))], conditions)
            self._leaf_by_route[route] = leaf
            return

        required = {"feature", "threshold", "left", "right"}
        missing = required.difference(node)
        if missing:
            raise ValueError(f"{self.name} split node is missing keys: {sorted(missing)}.")
        feature = node["feature"]
        if feature not in self._feature_indices:
            raise ValueError(
                f"{self.name} splits on feature {feature!r}, which is not present in the DataFrame."
            )
        try:
            threshold = float(node["threshold"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{self.name} has a non-numeric threshold for {feature!r}.") from exc

        threshold_text = format_threshold(threshold)
        self._validate_and_collect(
            node["left"], route + ("L",), conditions + [f"{feature} <= {threshold_text}"]
        )
        self._validate_and_collect(
            node["right"], route + ("R",), conditions + [f"{feature} > {threshold_text}"]
        )

    def route(self, x: np.ndarray) -> tuple[str, Any]:
        node = self.tree
        route: tuple[str, ...] = ()
        while "feature" in node or "threshold" in node:
            feature = node["feature"]
            threshold = float(node["threshold"])
            direction = "L" if x[self._feature_indices[feature]] <= threshold else "R"
            node = node["left"] if direction == "L" else node["right"]
            route += (direction,)
        leaf = self._leaf_by_route[route]
        return leaf.leaf_id, leaf.prediction


class SklearnTreeAdapter(TreeAdapter):
    """Route data through a fitted sklearn ``DecisionTreeClassifier``."""

    def __init__(
        self,
        tree: DecisionTreeClassifier,
        name: str,
        feature_cols: list[str],
    ):
        super().__init__(name=name, feature_cols=feature_cols)
        if not hasattr(tree, "tree_"):
            raise ValueError(f"{name} must be a fitted DecisionTreeClassifier.")
        if tree.n_features_in_ != len(feature_cols):
            raise ValueError(
                f"{name} expects {tree.n_features_in_} features, but the DataFrame has "
                f"{len(feature_cols)} feature columns."
            )
        self.tree = tree
        self._leaf_by_node: dict[int, Leaf] = {}
        self._collect_leaves(0, [])

    def _collect_leaves(self, node_id: int, conditions: list[str]) -> None:
        tree_data = self.tree.tree_
        left_child = int(tree_data.children_left[node_id])
        right_child = int(tree_data.children_right[node_id])
        if left_child == _tree.TREE_LEAF and right_child == _tree.TREE_LEAF:
            class_counts = tree_data.value[node_id][0]
            leaf = self.add_leaf(
                self.tree.classes_[int(np.argmax(class_counts))], conditions
            )
            self._leaf_by_node[node_id] = leaf
            return

        feature = self.feature_cols[int(tree_data.feature[node_id])]
        threshold = float(tree_data.threshold[node_id])
        threshold_text = format_threshold(threshold)
        self._collect_leaves(left_child, conditions + [f"{feature} <= {threshold_text}"])
        self._collect_leaves(right_child, conditions + [f"{feature} > {threshold_text}"])

    def route(self, x: np.ndarray) -> tuple[str, Any]:
        tree_data = self.tree.tree_
        node_id = 0
        while tree_data.children_left[node_id] != _tree.TREE_LEAF:
            feature_index = int(tree_data.feature[node_id])
            threshold = float(tree_data.threshold[node_id])
            node_id = (
                int(tree_data.children_left[node_id])
                if x[feature_index] <= threshold
                else int(tree_data.children_right[node_id])
            )
        leaf = self._leaf_by_node[node_id]
        return leaf.leaf_id, leaf.prediction


def make_tree_adapter(
    tree: Any,
    name: str,
    feature_cols: list[str],
    inferred_classes: np.ndarray,
) -> TreeAdapter:
    """Normalize supported MetaFit and sklearn tree representations."""
    if isinstance(tree, DecisionTreeClassifier):
        return SklearnTreeAdapter(tree, name=name, feature_cols=feature_cols)

    if hasattr(tree, "model_json"):
        tree = tree.model_json

    if hasattr(tree, "model") and getattr(tree, "model") is not None:
        tree = tree.model

    if hasattr(tree, "tree_dict") and hasattr(tree, "classes"):
        return MetaFitTreeAdapter(
            tree=tree.tree_dict,
            classes=np.asarray(tree.classes),
            name=name,
            feature_cols=feature_cols,
        )

    if not isinstance(tree, dict):
        raise TypeError(
            f"{name} must be a fitted sklearn DecisionTreeClassifier, a MetaFit "
            "LLMDecisionTree, a tree wrapper, a built TreeClassification parser, or a tree dictionary."
        )

    tree_dict = tree.get("tree", tree)
    if not isinstance(tree_dict, dict):
        raise TypeError(f"{name}['tree'] must be a dictionary.")
    classes = np.asarray(tree.get("classes", inferred_classes))
    return MetaFitTreeAdapter(
        tree=tree_dict,
        classes=classes,
        name=name,
        feature_cols=feature_cols,
    )


def format_leaf_label(leaf: Leaf) -> str:
    """Format a leaf ID and path for a compact plot tick label."""
    return f"{leaf.leaf_id}\n{leaf.path}"


def format_threshold(threshold: float) -> str:
    """Use a compact, stable threshold representation in decision paths."""
    return f"{threshold:.6g}"
