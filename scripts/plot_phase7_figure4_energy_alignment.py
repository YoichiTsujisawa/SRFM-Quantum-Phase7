import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np


OUTPUT_PATH = r"E:\SRFM_quantum_phase7\figures\figure4_energy_alignment.png"

PROFILE_WEIGHTS = [1.00, 0.85, 0.70, 0.60, 0.60, 0.70, 0.85, 1.00]

CUT = ["e1"]
PROBE = ["e5", "e6"]


def build_ring():
    G = nx.Graph()
    for i in range(8):
        G.add_edge(i, (i + 1) % 8)
    return G


def edge_to_nodes(edge_id):
    i = int(edge_id.replace("e", ""))
    return i, (i + 1) % 8


def draw_case(ax, shift, title, label):

    G = build_ring()
    pos = nx.circular_layout(G)

    # energy shift (rotation)
    weights = np.roll(PROFILE_WEIGHTS, shift)

    # edges
    nx.draw_networkx_edges(G, pos, edge_color="lightgray", width=1.5, ax=ax)

    # nodes
    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        node_color=weights,
        cmap=plt.cm.viridis,
        vmin=min(PROFILE_WEIGHTS),
        vmax=max(PROFILE_WEIGHTS),
        node_size=850,
        edgecolors="black",
        ax=ax,
    )

    nx.draw_networkx_labels(G, pos, ax=ax)

    # cut edges
    for e in CUT:
        a, b = edge_to_nodes(e)
        nx.draw_networkx_edges(G, pos, edgelist=[(a,b)], edge_color="blue", width=4, ax=ax)

    # probe edges
    for e in PROBE:
        a, b = edge_to_nodes(e)
        nx.draw_networkx_edges(G, pos, edgelist=[(a,b)], edge_color="red", width=4, ax=ax)

    ax.set_title(title, fontsize=14)
    ax.text(
        0,
        -1.2,
        label,
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec="black", alpha=0.85)
    )

    ax.axis("off")
    return nodes


def main():

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # aligned case (explosive)
    nodes = draw_case(
        axes[0],
        shift=0,
        title="Energy aligned (explosive)",
        label="High-energy region overlaps probe → amplification"
    )

    # misaligned case (non-explosive)
    draw_case(
        axes[1],
        shift=3,
        title="Energy misaligned (non-explosive)",
        label="High-energy region away from probe → no amplification"
    )

    # legend
    legend_items = [
        mpatches.Patch(color="red", label="Probe edge"),
        mpatches.Patch(color="blue", label="Cut edge"),
    ]

    fig.legend(handles=legend_items, loc="lower center", ncol=2, frameon=False)

    # colorbar
    cbar = fig.colorbar(nodes, ax=axes, fraction=0.035, pad=0.03)
    cbar.set_label("Profile weight")

    fig.suptitle(
        "Figure 4. Energy alignment determines whether local structure leads to amplification",
        fontsize=16,
        y=0.98
    )

    fig.text(
        0.5,
        0.06,
        (
            "Topology is identical in both cases. Only the spatial distribution of energy (profile weights) differs. "
            "Explosive response occurs when high-energy regions align with probe edges."
        ),
        ha="center",
        fontsize=10
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)

    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()