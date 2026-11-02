"""Compact decision-tree diagrams matching the case-study figures."""

import textwrap
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def figure_font_settings(family, font_dir):
    """Register optional font files and keep SVG text portable."""
    if font_dir is not None:
        for path in sorted(Path(font_dir).glob("*")):
            if path.suffix.lower() in {".ttf", ".otf"}:
                font_manager.fontManager.addfont(str(path))
    try:
        font_manager.findfont(
            font_manager.FontProperties(family=family), fallback_to_default=False
        )
    except ValueError as error:
        raise ValueError(
            f"{family} is not installed. Supply font_dir containing its font files "
            "or choose an installed font_family."
        ) from error
    return {
        "font.family": family, "font.size": 9,
        "mathtext.fontset": "custom", "mathtext.rm": family,
        "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold",
        "mathtext.cal": f"{family}:italic", "mathtext.sf": family,
        "mathtext.tt": family, "mathtext.fallback": None,
        "svg.fonttype": "path", "pdf.fonttype": 42,
    }


def wrap_tree_feature(name, width=32):
    """Wrap English labels without splitting words, units or reference ranges."""
    return textwrap.fill(str(name), width=width, break_long_words=False, break_on_hyphens=False)


def draw_tree_diagram(tree, leaf_prefix="M", font_family="Times New Roman", font_dir=None):
    """Draw saved thresholds without changing the tree or its branch semantics."""
    nodes = []
    split_number = 0
    leaf_number = 0

    def shift_subtree(item, offset):
        item["x"] += offset
        if "left" in item:
            shift_subtree(item["left"], offset)
            shift_subtree(item["right"], offset)

    def arrange(node, depth=0):
        nonlocal split_number, leaf_number
        item = {"node": node, "depth": depth, "x": 0.0}
        nodes.append(item)
        if "feature" not in node:
            leaf_number += 1
            label = tree["classes"][int(np.argmax(node["value"]))]
            if isinstance(label, float) and label.is_integer():
                label = int(label)
            item["label"] = f"{leaf_prefix}{leaf_number}\n" + textwrap.fill(f"Class {label}", width=22)
            item["width"] = max(1.2, min(2.7, 0.10 * max(map(len, item["label"].splitlines())) + 0.25))
            item["height"] = max(0.40, 0.18 * len(item["label"].splitlines()) + 0.12)
            return item, [(-item["width"] / 2, item["width"] / 2)]
        split_number += 1
        item["number"] = split_number
        item["label"] = wrap_tree_feature(node["feature"])
        item["width"] = 2.7
        item["header_height"] = max(0.36, 0.18 * len(item["label"].splitlines()) + 0.12)
        item["height"] = item["header_height"] + 0.305
        item["left"], left = arrange(node["left"], depth + 1)
        item["right"], right = arrange(node["right"], depth + 1)
        # Pack contours at both node rows and connector rows to avoid crossed branches.
        separation = max(a[1] - b[0] + 0.32 for a, b in zip(left, right))
        shift_subtree(item["left"], -separation / 2)
        shift_subtree(item["right"], separation / 2)
        contours = [(-item["width"] / 2, item["width"] / 2),
                    (-separation / 2 - 0.70, separation / 2 + 0.70)]
        for level in range(max(len(left), len(right))):
            spans = []
            if level < len(left):
                spans.append((left[level][0] - separation / 2, left[level][1] - separation / 2))
            if level < len(right):
                spans.append((right[level][0] + separation / 2, right[level][1] + separation / 2))
            contours.append((min(span[0] for span in spans), max(span[1] for span in spans)))
        return item, contours

    arrange(tree["tree"])
    max_depth = max(item["depth"] for item in nodes)
    level_heights = [max(item["height"] for item in nodes if item["depth"] == depth)
                     for depth in range(max_depth + 1)]
    tops = [0.0]
    for height in level_heights[:-1]:
        tops.append(tops[-1] - height - 0.64)
    x_min = min(item["x"] - item["width"] / 2 for item in nodes) - 0.12
    x_max = max(item["x"] + item["width"] / 2 for item in nodes) + 0.12
    bottom = min(tops[item["depth"]] - item["height"] for item in nodes) - 0.12
    width, height = x_max - x_min, -bottom + 0.65
    with plt.rc_context(figure_font_settings(font_family, font_dir)):
        fig, ax = plt.subplots(figsize=(max(4.2, width), max(2.0, height)))
        ax.set(xlim=(x_min, x_max), ylim=(bottom, 0.18))
        ax.set_aspect("equal")
        ax.axis("off")

        def box(x, top, box_width, box_height, fill, border):
            ax.add_patch(FancyBboxPatch((x - box_width / 2, top - box_height), box_width,
                                       box_height, boxstyle="round,pad=0,rounding_size=0.07",
                                       facecolor=fill, edgecolor=border, linewidth=1.25, zorder=3))

        for item in nodes:
            node, x, depth = item["node"], item["x"], item["depth"]
            top = tops[depth]
            if "feature" not in node:
                box(x, top, item["width"], item["height"], "white", "#839bb0")
                ax.text(x, top - item["height"] / 2, item["label"], ha="center", va="center", fontsize=12)
                continue
            number, header = item["number"], item["header_height"]
            box(x, top, item["width"], header, "#d3e4f2" if depth == 0 else "#f5e7f3", "#839bb0")
            ax.text(x, top - header / 2, item["label"], ha="center", va="center", fontsize=10.5)
            box(x, top - header - 0.025, item["width"], 0.28, "#fbeee6", "#aab2b4")
            threshold = float(node["threshold"])
            ax.text(x, top - header - 0.165, rf"$t_{{{number}}} = {threshold:.6g}$",
                    ha="center", va="center", fontsize=12)

            bottom, child_top = top - item["height"], tops[depth + 1]
            elbow = tops[depth] - level_heights[depth] - 0.32
            ax.plot([x, x], [bottom, elbow], color="black", linewidth=1.2, zorder=1)
            for branch, word, relation in (("left", "Yes", r"\leq"), ("right", "No", ">")):
                child_x = item[branch]["x"]
                ax.plot([x, child_x], [elbow, elbow], color="black", linewidth=1.2, zorder=1)
                ax.add_patch(FancyArrowPatch((child_x, elbow), (child_x, child_top),
                                            arrowstyle="-|>", mutation_scale=11, linewidth=1.2,
                                            color="black", shrinkA=0, shrinkB=1.5, zorder=2))
                ax.text(child_x, elbow + 0.045, rf"{word} (${relation} t_{{{number}}}$)",
                        ha="center", va="bottom", fontsize=9.5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        fig.subplots_adjust(left=0.01, right=0.99, bottom=0.05, top=0.95)
    return fig



