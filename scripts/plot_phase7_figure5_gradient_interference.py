import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np


OUTPUT_PATH = r"E:\SRFM_quantum_phase7\figures\figure5_gradient_interference.png"

PROFILE_WEIGHTS = [1.00, 0.85, 0.70, 0.60, 0.60, 0.70, 0.85, 1.00]

TP_CUT = ["e1"]
TP_PROBE = ["e5", "e6"]

FP_CUT = ["e2"]
FP_PROBE = ["e5", "e6"]


def build_ring():
    G = nx.Graph()
    for i in range(8):
        G.add_edge(i, (i + 1) % 8)
    return G


def edge_to_nodes(edge_id):
    i = int(edge_id.replace("e", ""))
    return i, (i + 1) % 8


def edge_weight(edge_id):
    a, b = edge_to_nodes(edge_id)
    return (PROFILE_WEIGHTS[a] + PROFILE_WEIGHTS[b]) / 2.0


def edge_midpoint(edge_id, pos):
    a, b = edge_to_nodes(edge_id)
    return (pos[a] + pos[b]) / 2.0


def draw_gradient_arrow(ax, start, end, grad):
    color = "red" if grad > 0 else "blue"
    lw = 2.2 if grad > 0 else 1.7
    label = f"{grad:+.3f}"

    start = np.array(start)
    end = np.array(end)
    vec = end - start

    start2 = start + 0.10 * vec
    end2 = start + 0.85 * vec

    ax.annotate(
        "",
        xy=end2,
        xytext=start2,
        arrowprops=dict(
            arrowstyle="->",
            color=color,
            lw=lw,
            alpha=0.82,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=16,
        ),
    )

    mid = (start2 + end2) / 2.0
    ax.text(
        mid[0],
        mid[1],
        label,
        fontsize=9,
        fontweight="normal",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.20",
            fc="white",
            ec="none",
            alpha=0.84,
        ),
    )


def plot_case(ax, cut_edges, probe_edges, title, center_label=None, label_y=-0.08):
    G = build_ring()
    pos = nx.circular_layout(G)

    nx.draw_networkx_edges(
        G,
        pos,
        edge_color="lightgray",
        width=1.5,
        alpha=0.85,
        ax=ax,
    )

    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        node_color=PROFILE_WEIGHTS,
        cmap=plt.cm.viridis,
        vmin=min(PROFILE_WEIGHTS),
        vmax=max(PROFILE_WEIGHTS),
        node_size=850,
        edgecolors="black",
        linewidths=0.8,
        ax=ax,
    )

    nx.draw_networkx_labels(
        G,
        pos,
        labels={i: str(i) for i in range(8)},
        font_size=11,
        font_weight="normal",
        font_color="black",
        ax=ax,
    )

    for edge_id in cut_edges:
        a, b = edge_to_nodes(edge_id)
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(a, b)],
            edge_color="blue",
            width=4.0,
            alpha=0.9,
            ax=ax,
        )

    for edge_id in probe_edges:
        a, b = edge_to_nodes(edge_id)
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(a, b)],
            edge_color="red",
            width=4.0,
            alpha=0.9,
            ax=ax,
        )

    for cut_edge in cut_edges:
        cut_w = edge_weight(cut_edge)
        cut_mid = edge_midpoint(cut_edge, pos)

        for probe_edge in probe_edges:
            probe_w = edge_weight(probe_edge)
            probe_mid = edge_midpoint(probe_edge, pos)
            grad = probe_w - cut_w
            draw_gradient_arrow(ax, cut_mid, probe_mid, grad)

    if center_label:
        ax.text(
            0.0,
            label_y,
            center_label,
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.34",
                fc="white",
                ec="black",
                lw=0.8,
                alpha=0.88,
            ),
        )

    ax.set_title(title, fontsize=15, fontweight="normal", pad=14)
    ax.axis("off")

    return nodes


def main():
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    node_collection = plot_case(
        axes[0],
        TP_CUT,
        TP_PROBE,
        "Explosive Case (Gradient Interference)",
        center_label="Interference\nregion",
        label_y=-0.10,
    )

    plot_case(
        axes[1],
        FP_CUT,
        FP_PROBE,
        "Non-Explosive Case (Monotonic Gradient, No Interference)",
        center_label="No\ninterference",
        label_y=-0.08,
    )

    legend_items = [
        mpatches.Patch(color="red", label="Probe edge"),
        mpatches.Patch(color="blue", label="Cut edge"),
        mpatches.Patch(color="red", label="Positive cut→probe gradient"),
        mpatches.Patch(color="blue", label="Zero/negative cut→probe gradient"),
    ]

    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.025),
    )

    cbar = fig.colorbar(
        node_collection,
        ax=axes,
        fraction=0.035,
        pad=0.03,
    )
    cbar.set_label("Profile weight", fontsize=11)

    fig.suptitle(
        "Figure 5. Directional profile-gradient structure distinguishes explosive and non-explosive cases",
        fontsize=16,
        fontweight="normal",
        y=0.98,
    )

    fig.text(
        0.5,
        0.083,
        (
            "Nodes are arranged on an n=8 ring. Arrows indicate directional energy gradients "
            "from cut edges to probe edges; labels show Δ profile weight. "
            "Explosive response emerges when competing gradient channels create local interference."
        ),
        ha="center",
        fontsize=10,
        fontweight="normal",
    )

    plt.subplots_adjust(
        left=0.03,
        right=0.92,
        top=0.88,
        bottom=0.17,
        wspace=0.15,
    )

    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()