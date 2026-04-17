# visualization.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------

def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _normalize_01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    xmin = np.nanmin(x)
    xmax = np.nanmax(x)
    if xmax - xmin < eps:
        return np.zeros_like(x)
    return (x - xmin) / (xmax - xmin + eps)


def _pick_top_gene_labels(
    gene_weight_matrix: np.ndarray,
    gene_names: List[str],
    top_k: int = 5,
) -> Dict[int, List[Tuple[str, float]]]:
    """
    gene_weight_matrix: [n_genes, n_factors]
    returns dict factor_idx -> [(gene, weight), ...]
    """
    out = {}
    n_factors = gene_weight_matrix.shape[1]
    for j in range(n_factors):
        scores = gene_weight_matrix[:, j]
        top_idx = np.argsort(scores)[::-1][:top_k]
        out[j] = [(gene_names[i], float(scores[i])) for i in top_idx]
    return out


def _default_layer_colors(n: int) -> List[str]:
    palette = [
        "#ef5350",  # red
        "#42a5f5",  # blue
        "#66bb6a",  # green
        "#ab47bc",  # purple
        "#ffa726",  # orange
        "#ffee58",  # yellow
        "#8d6e63",  # brown
        "#26c6da",  # cyan
        "#ec407a",  # pink
        "#9ccc65",  # olive
        "#7e57c2",  # violet
        "#ff7043",  # coral
    ]
    if n <= len(palette):
        return palette[:n]
    reps = math.ceil(n / len(palette))
    return (palette * reps)[:n]


# ---------------------------------------------------------------------
# Extraction utilities
# ---------------------------------------------------------------------

@torch.no_grad()
def get_cellwise_transition_scores(
    model,
    x_all: torch.Tensor,
    x_targets: torch.Tensor,
    x_tfs: torch.Tensor,
    x_receptors: torch.Tensor,
    use_means: bool = True,
    use_coactivation: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    receptor_to_tf: [n_cells, k_tf, k_receptor]
    tf_to_target:   [n_cells, k_target, k_tf]
    """
    latents = model.get_cell_enrichments(
        x_all=x_all,
        x_targets=x_targets,
        x_tfs=x_tfs,
        x_receptors=x_receptors,
        use_means=use_means,
    )

    z_receptor = latents["z_receptor"].to(model.device)
    z_tf = latents["z_tf"].to(model.device)
    z_target = latents["z_target"].to(model.device)

    transitions = model.get_transition_weights()
    W_r_tf = transitions["z_receptor_to_z_tf"].to(model.device)   # [k_tf, k_receptor]
    W_tf_t = transitions["z_tf_to_z_target"].to(model.device)     # [k_target, k_tf]

    score_r_tf = z_receptor[:, None, :] * W_r_tf[None, :, :]
    score_tf_t = z_tf[:, None, :] * W_tf_t[None, :, :]

    if use_coactivation:
        score_r_tf = score_r_tf * z_tf[:, :, None]
        score_tf_t = score_tf_t * z_target[:, :, None]

    return {
        "receptor_to_tf": score_r_tf.detach().cpu(),
        "tf_to_target": score_tf_t.detach().cpu(),
    }


@torch.no_grad()
def summarize_transition_scores(
    model,
    x_all: torch.Tensor,
    x_targets: torch.Tensor,
    x_tfs: torch.Tensor,
    x_receptors: torch.Tensor,
    use_means: bool = True,
    use_coactivation: bool = True,
    aggregate: str = "mean",
) -> Dict[str, np.ndarray]:
    """
    Aggregate cellwise transition scores to a single matrix per layer transition.
    """
    scores = get_cellwise_transition_scores(
        model=model,
        x_all=x_all,
        x_targets=x_targets,
        x_tfs=x_tfs,
        x_receptors=x_receptors,
        use_means=use_means,
        use_coactivation=use_coactivation,
    )

    out = {}
    for k, S in scores.items():
        S_np = _to_numpy(S)
        if aggregate == "mean":
            out[k] = S_np.mean(axis=0)
        elif aggregate == "sum":
            out[k] = S_np.sum(axis=0)
        elif aggregate == "max":
            out[k] = S_np.max(axis=0)
        else:
            raise ValueError("aggregate must be one of: mean, sum, max")
    return out


@torch.no_grad()
def get_top_cells_per_transition(
    model,
    x_all: torch.Tensor,
    x_targets: torch.Tensor,
    x_tfs: torch.Tensor,
    x_receptors: torch.Tensor,
    cell_names: List[str],
    top_k_cells: int = 10,
    use_means: bool = True,
    use_coactivation: bool = True,
) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    scores = get_cellwise_transition_scores(
        model=model,
        x_all=x_all,
        x_targets=x_targets,
        x_tfs=x_tfs,
        x_receptors=x_receptors,
        use_means=use_means,
        use_coactivation=use_coactivation,
    )

    result = {}
    for layer_name, S in scores.items():
        S = _to_numpy(S)
        layer_result = {}
        n_cells, target_dim, source_dim = S.shape

        for i in range(target_dim):
            for j in range(source_dim):
                edge_scores = S[:, i, j]
                top_idx = np.argsort(edge_scores)[::-1][:min(top_k_cells, n_cells)]
                layer_result[f"target_{i}__source_{j}"] = [
                    (cell_names[idx], float(edge_scores[idx]))
                    for idx in top_idx
                ]
        result[layer_name] = layer_result

    return result


@torch.no_grad()
def get_top_genes_per_factor(
    model,
    gene_names: List[str],
    top_k: int = 5,
) -> Dict[str, Dict[int, List[Tuple[str, float]]]]:
    weights = model.get_factor_gene_weights()

    result = {}
    for layer_name, W in weights.items():
        if W is None:
            continue
        W = _to_numpy(W)  # [n_genes, n_factors]
        result[layer_name] = _pick_top_gene_labels(W, gene_names=gene_names, top_k=top_k)
    return result


@torch.no_grad()
def build_transition_annotation_table(
    model,
    gene_names: List[str],
    x_all: Optional[torch.Tensor] = None,
    x_targets: Optional[torch.Tensor] = None,
    x_tfs: Optional[torch.Tensor] = None,
    x_receptors: Optional[torch.Tensor] = None,
    use_cell_aware_scores: bool = True,
    use_means: bool = True,
    use_coactivation: bool = True,
    aggregate: str = "mean",
    top_k_genes: int = 5,
) -> pd.DataFrame:
    """
    One row per edge.
    """
    transitions = model.get_transition_weights()
    top_genes = get_top_genes_per_factor(model, gene_names=gene_names, top_k=top_k_genes)

    if use_cell_aware_scores and all(v is not None for v in [x_all, x_targets, x_tfs, x_receptors]):
        edge_scores = summarize_transition_scores(
            model=model,
            x_all=x_all,
            x_targets=x_targets,
            x_tfs=x_tfs,
            x_receptors=x_receptors,
            use_means=use_means,
            use_coactivation=use_coactivation,
            aggregate=aggregate,
        )
        W_r_tf = edge_scores["receptor_to_tf"]
        W_tf_t = edge_scores["tf_to_target"]
        score_type = f"cell_{aggregate}"
    else:
        W_r_tf = _to_numpy(transitions["z_receptor_to_z_tf"])
        W_tf_t = _to_numpy(transitions["z_tf_to_z_target"])
        score_type = "global_weight"

    rows = []

    # receptor -> tf
    for tf_idx in range(W_r_tf.shape[0]):
        for r_idx in range(W_r_tf.shape[1]):
            rows.append({
                "source_layer": 2,
                "source_kind": "receptor",
                "source_factor": int(r_idx),
                "target_layer": 1,
                "target_kind": "tf",
                "target_factor": int(tf_idx),
                "edge_score": float(W_r_tf[tf_idx, r_idx]),
                "score_type": score_type,
                "source_top_genes": ", ".join(g for g, _ in top_genes["receptor"][r_idx]),
                "target_top_genes": ", ".join(g for g, _ in top_genes["tf"][tf_idx]),
            })

    # tf -> target
    for t_idx in range(W_tf_t.shape[0]):
        for tf_idx in range(W_tf_t.shape[1]):
            rows.append({
                "source_layer": 1,
                "source_kind": "tf",
                "source_factor": int(tf_idx),
                "target_layer": 0,
                "target_kind": "target",
                "target_factor": int(t_idx),
                "edge_score": float(W_tf_t[t_idx, tf_idx]),
                "score_type": score_type,
                "source_top_genes": ", ".join(g for g, _ in top_genes["tf"][tf_idx]),
                "target_top_genes": ", ".join(g for g, _ in top_genes["target"][t_idx]),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

@dataclass
class HierarchyPlotConfig:
    top_k_genes: int = 5
    top_edges_per_target: int = 2
    use_cell_aware_scores: bool = True
    use_means: bool = True
    use_coactivation: bool = True
    aggregate: str = "mean"   # mean / sum / max
    node_width: float = 0.9
    node_height: float = 0.42
    edge_alpha_background: float = 0.12
    edge_alpha_foreground: float = 0.80
    edge_width_min: float = 0.4
    edge_width_max: float = 4.0
    figsize: Tuple[float, float] = (16, 10)
    title: str = "Hierarchical gene signatures"
    show_background_edges: bool = True
    max_background_edges: int = 300
    fontsize_factor_id: int = 14
    fontsize_top_gene: int = 22
    fontsize_other_genes: int = 11


def _compute_node_positions(
    n_target: int,
    n_tf: int,
    n_receptor: int,
    x_span: Tuple[float, float] = (0.10, 0.90),
) -> Dict[Tuple[str, int], Tuple[float, float]]:
    """
    Layer 0 = target
    Layer 1 = tf
    Layer 2 = receptor
    """
    xmin, xmax = x_span

    def spaced_positions(n):
        if n == 1:
            return np.array([(xmin + xmax) / 2.0])
        return np.linspace(xmin, xmax, n)

    xs_target = spaced_positions(n_target)
    xs_tf = spaced_positions(n_tf)
    xs_receptor = spaced_positions(n_receptor)

    y_target = 0.18
    y_tf = 0.50
    y_receptor = 0.82

    pos = {}
    for i, x in enumerate(xs_target):
        pos[("target", i)] = (float(x), y_target)
    for i, x in enumerate(xs_tf):
        pos[("tf", i)] = (float(x), y_tf)
    for i, x in enumerate(xs_receptor):
        pos[("receptor", i)] = (float(x), y_receptor)

    return pos


def _factor_importance_from_latents(
    model,
    x_all: torch.Tensor,
    x_targets: torch.Tensor,
    x_tfs: torch.Tensor,
    x_receptors: torch.Tensor,
    use_means: bool = True,
) -> Dict[str, np.ndarray]:
    latents = model.get_latents(
        x_all=x_all,
        x_targets=x_targets,
        x_tfs=x_tfs,
        x_receptors=x_receptors,
        use_means=use_means,
    )

    return {
        "receptor": _to_numpy(latents["z_receptor"]).mean(axis=0),
        "tf": _to_numpy(latents["z_tf"]).mean(axis=0),
        "target": _to_numpy(latents["z_target"]).mean(axis=0),
    }


def _select_edges_top_per_target(edge_matrix: np.ndarray, top_edges_per_target: int):
    """
    edge_matrix shape:
      receptor_to_tf: [k_tf, k_receptor]
      tf_to_target:   [k_target, k_tf]

    Returns list of (target_idx, source_idx, score)
    """
    edges = []
    for target_idx in range(edge_matrix.shape[0]):
        row = edge_matrix[target_idx]
        top_src = np.argsort(row)[::-1][:min(top_edges_per_target, row.shape[0])]
        for source_idx in top_src:
            edges.append((target_idx, int(source_idx), float(row[source_idx])))
    return edges


def _all_edges(edge_matrix: np.ndarray):
    edges = []
    for i in range(edge_matrix.shape[0]):
        for j in range(edge_matrix.shape[1]):
            edges.append((i, j, float(edge_matrix[i, j])))
    return edges


def _node_label_text(
    factor_id: int,
    top_genes: List[Tuple[str, float]],
) -> Tuple[str, str, List[str]]:
    factor_label = f"h{factor_id}"
    if len(top_genes) == 0:
        return factor_label, "", []

    first_gene = top_genes[0][0]
    other_genes = [g for g, _ in top_genes[1:]]
    return factor_label, first_gene, other_genes


def plot_hierarchical_gene_signatures(
    model,
    gene_names: List[str],
    x_all: torch.Tensor,
    x_targets: torch.Tensor,
    x_tfs: torch.Tensor,
    x_receptors: torch.Tensor,
    output_path: Optional[str] = None,
    config: Optional[HierarchyPlotConfig] = None,
):
    """
    Publication-style layered hierarchy plot.

    Returns
    -------
    fig, ax, plotted_edges_df
    """
    if config is None:
        config = HierarchyPlotConfig()

    # -------------------------------------------------------------
    # Extract interpretability ingredients
    # -------------------------------------------------------------
    top_genes = get_top_genes_per_factor(
        model=model,
        gene_names=gene_names,
        top_k=config.top_k_genes,
    )

    factor_importance = _factor_importance_from_latents(
        model=model,
        x_all=x_all,
        x_targets=x_targets,
        x_tfs=x_tfs,
        x_receptors=x_receptors,
        use_means=config.use_means,
    )

    if config.use_cell_aware_scores:
        edge_scores = summarize_transition_scores(
            model=model,
            x_all=x_all,
            x_targets=x_targets,
            x_tfs=x_tfs,
            x_receptors=x_receptors,
            use_means=config.use_means,
            use_coactivation=config.use_coactivation,
            aggregate=config.aggregate,
        )
        W_r_tf = edge_scores["receptor_to_tf"]
        W_tf_t = edge_scores["tf_to_target"]
        score_type = f"cell_{config.aggregate}"
    else:
        transitions = model.get_transition_weights()
        W_r_tf = _to_numpy(transitions["z_receptor_to_z_tf"])
        W_tf_t = _to_numpy(transitions["z_tf_to_z_target"])
        score_type = "global_weight"

    n_receptor = W_r_tf.shape[1]
    n_tf = W_r_tf.shape[0]
    n_target = W_tf_t.shape[0]

    positions = _compute_node_positions(
        n_target=n_target,
        n_tf=n_tf,
        n_receptor=n_receptor,
    )

    receptor_colors = _default_layer_colors(n_receptor)
    tf_colors = _default_layer_colors(n_tf)
    target_colors = _default_layer_colors(n_target)

    # -------------------------------------------------------------
    # Edge selection
    # -------------------------------------------------------------
    fg_edges_r_tf = _select_edges_top_per_target(W_r_tf, config.top_edges_per_target)
    fg_edges_tf_t = _select_edges_top_per_target(W_tf_t, config.top_edges_per_target)

    bg_edges_r_tf = _all_edges(W_r_tf)
    bg_edges_tf_t = _all_edges(W_tf_t)

    # cap number of background edges
    bg_all = [
        ("receptor_to_tf", *e) for e in bg_edges_r_tf
    ] + [
        ("tf_to_target", *e) for e in bg_edges_tf_t
    ]
    bg_all = sorted(bg_all, key=lambda x: x[3], reverse=True)[:config.max_background_edges]

    fg_all = [
        ("receptor_to_tf", *e) for e in fg_edges_r_tf
    ] + [
        ("tf_to_target", *e) for e in fg_edges_tf_t
    ]

    fg_scores = np.array([e[3] for e in fg_all], dtype=float) if len(fg_all) else np.array([1.0])
    bg_scores = np.array([e[3] for e in bg_all], dtype=float) if len(bg_all) else np.array([1.0])

    fg_width_scale = _normalize_01(fg_scores)
    bg_width_scale = _normalize_01(bg_scores)

    # -------------------------------------------------------------
    # Start figure
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=config.figsize)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Layer bands
    ax.axhspan(0.00, 0.32, color="#f3f3f3", zorder=0)
    ax.axhspan(0.32, 0.66, color="#ebebeb", zorder=0)
    ax.axhspan(0.66, 1.00, color="#f3f3f3", zorder=0)

    ax.text(0.015, 0.83, "Layer 2", ha="left", va="center", fontsize=26, color="#333333")
    ax.text(0.015, 0.50, "Layer 1", ha="left", va="center", fontsize=26, color="#333333")
    ax.text(0.015, 0.17, "Layer 0", ha="left", va="center", fontsize=26, color="#333333")

    ax.text(0.50, 0.975, config.title, ha="center", va="top", fontsize=28, weight="bold")

    # -------------------------------------------------------------
    # Background edges
    # -------------------------------------------------------------
    if config.show_background_edges:
        for idx, (layer_name, target_idx, source_idx, score) in enumerate(bg_all):
            if layer_name == "receptor_to_tf":
                x0, y0 = positions[("receptor", source_idx)]
                x1, y1 = positions[("tf", target_idx)]
            else:
                x0, y0 = positions[("tf", source_idx)]
                x1, y1 = positions[("target", target_idx)]

            width = config.edge_width_min + (config.edge_width_max - config.edge_width_min) * bg_width_scale[idx]
            patch = FancyArrowPatch(
                (x0, y0 - 0.02),
                (x1, y1 + 0.02),
                arrowstyle="-",
                connectionstyle="arc3,rad=0.15",
                linewidth=width,
                color="#999999",
                alpha=config.edge_alpha_background,
                zorder=1,
            )
            ax.add_patch(patch)

    # -------------------------------------------------------------
    # Foreground edges
    # -------------------------------------------------------------
    plotted_rows = []
    for idx, (layer_name, target_idx, source_idx, score) in enumerate(fg_all):
        if layer_name == "receptor_to_tf":
            x0, y0 = positions[("receptor", source_idx)]
            x1, y1 = positions[("tf", target_idx)]
            color = receptor_colors[source_idx % len(receptor_colors)]
            source_kind = "receptor"
            target_kind = "tf"
            source_genes = ", ".join([g for g, _ in top_genes["receptor"][source_idx]])
            target_genes = ", ".join([g for g, _ in top_genes["tf"][target_idx]])
        else:
            x0, y0 = positions[("tf", source_idx)]
            x1, y1 = positions[("target", target_idx)]
            color = tf_colors[source_idx % len(tf_colors)]
            source_kind = "tf"
            target_kind = "target"
            source_genes = ", ".join([g for g, _ in top_genes["tf"][source_idx]])
            target_genes = ", ".join([g for g, _ in top_genes["target"][target_idx]])

        width = config.edge_width_min + (config.edge_width_max - config.edge_width_min) * fg_width_scale[idx]
        patch = FancyArrowPatch(
            (x0, y0 - 0.02),
            (x1, y1 + 0.02),
            arrowstyle="-",
            connectionstyle="arc3,rad=0.12",
            linewidth=width,
            color=color,
            alpha=config.edge_alpha_foreground,
            zorder=3,
        )
        ax.add_patch(patch)

        plotted_rows.append({
            "transition": layer_name,
            "source_kind": source_kind,
            "source_factor": source_idx,
            "target_kind": target_kind,
            "target_factor": target_idx,
            "edge_score": score,
            "score_type": score_type,
            "source_top_genes": source_genes,
            "target_top_genes": target_genes,
        })

    # -------------------------------------------------------------
    # Node drawing
    # -------------------------------------------------------------
    def draw_layer_nodes(layer_name: str, n_factors: int, colors: List[str], importance: np.ndarray):
        imp_scaled = _normalize_01(importance)
        for j in range(n_factors):
            x, y = positions[(layer_name, j)]
            color = colors[j % len(colors)]

            width = config.node_width * (0.85 + 0.35 * imp_scaled[j])
            height = config.node_height * (0.90 + 0.25 * imp_scaled[j])

            ellipse = Ellipse(
                xy=(x, y),
                width=width * 0.09,
                height=height * 0.42,
                facecolor=color,
                edgecolor="none",
                alpha=0.95,
                zorder=4,
            )
            ax.add_patch(ellipse)

            factor_label, first_gene, other_genes = _node_label_text(
                factor_id=j,
                top_genes=top_genes[layer_name][j],
            )

            ax.text(
                x, y + 0.070, factor_label,
                ha="center", va="center",
                fontsize=config.fontsize_factor_id,
                color="black", zorder=5,
            )
            ax.text(
                x, y + 0.020, first_gene,
                ha="center", va="center",
                fontsize=config.fontsize_top_gene,
                color="black", zorder=5,
            )

            for k, gene in enumerate(other_genes):
                ax.text(
                    x, y - 0.010 - 0.018 * k,
                    gene,
                    ha="center", va="center",
                    fontsize=config.fontsize_other_genes,
                    color="black",
                    zorder=5,
                )

    draw_layer_nodes("receptor", n_receptor, receptor_colors, factor_importance["receptor"])
    draw_layer_nodes("tf", n_tf, tf_colors, factor_importance["tf"])
    draw_layer_nodes("target", n_target, target_colors, factor_importance["target"])

    plotted_edges_df = pd.DataFrame(plotted_rows)

    if output_path is not None:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")

    return fig, ax, plotted_edges_df