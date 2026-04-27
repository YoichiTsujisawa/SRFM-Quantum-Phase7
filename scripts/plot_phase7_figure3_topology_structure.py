import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np


OUTPUT_PATH = r"E:\SRFM_quantum_phase7\figures\figure3_topology_structure.png"

PROFILE_WEIGHTS = [1.00, 0.85, 0.70, 0.60, 0.60, 0.70, 0.85, 1.00]


def build_ring():
    G = nx.Graph()
    for i in range(8):
        G.add_edge(i, (i + 1) % 8)
    return G


def remove_edges(G, edges):
    for edge_id in edges:
        i = int(edge_id.replace("e", ""))
        a, b = i, (i + 1) % 8
        if G.has_edge(a, b):
            G.remove_edge(a, b)
    return G


def component_colors(G):
    components = sorted(
        list(nx.connected_components(G)),
        key=lambda c: len(c),
        reverse=True,
    )

    color_map = {}
    base_colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]

    for idx, comp in enumerate(components):
        color = base_colors[idx % len(base_colors)]
        for node in comp:
            color_map[node] = color

    return color_map, components


def draw_case(ax, removed_edges, title, regime_label, regime_color, note):
    G = build_ring()
    remove_edges(G, removed_edges)

    pos = nx.circular_layout(G)

    color_map, components = component_colors(G)
    sizes = sorted([len(c) for c in components], reverse=True)
    largest = max(sizes)

    node_colors = [color_map[n] for n in G.nodes()]

    nx.draw_networkx_edges(
        G,
        pos,
        edge_color="black",
        width=2.4,
        alpha=0.82,
        ax=ax,
    )

    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        node_size=830,
        edgecolors="black",
        linewidths=0.85,
        ax=ax,
    )

    nx.draw_networkx_labels(
        G,
        pos,
        labels={i: str(i) for i in G.nodes()},
        font_size=11,
        font_color="black",
        ax=ax,
    )

    # show removed edges as dashed faint arcs
    full_edges = [(i, (i + 1) % 8, f"e{i}") for i in range(8)]
    for a, b, eid in full_edges:
        if eid in removed_edges:
            nx.draw_networkx_edges(
                build_ring(),
                pos,
                edgelist=[(a, b)],
                edge_color="red",
                width=2.2,
                style="dashed",
                alpha=0.45,
                ax=ax,
            )

    ax.text(
        0.0,
        -1.20,
        (
            f"{regime_label}\n"
            f"components = {sizes}\n"
            f"largest size = {largest}"
        ),
        ha="center",
        va="center",
        fontsize=10,
        bbox=dict(
            boxstyle="round,pad=0.35",
            fc=regime_color,
            ec="black",
            lw=0.8,
            alpha=0.20,
        ),
    )

    ax.text(
        0.0,
        1.22,
        note,
        ha="center",
        va="center",
        fontsize=9.5,
        bbox=dict(
            boxstyle="round,pad=0.28",
            fc="white",
            ec="black",
            lw=0.7,
            alpha=0.88,
        ),
    )

    ax.set_title(title, fontsize=13.5, fontweight="normal", pad=14)
    ax.axis("off")


def main():
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))

    # Propagation-prone: strong fragmentation / chain-like separation
    draw_case(
        axes[0],
        removed_edges=["e0", "e4"],
        title="Propagation-prone\nstrong fragmentation",
        regime_label="Propagation regime",
        regime_color="#4C78A8",
        note="Separated paths allow response spreading",
    )

    # Explosive: intermediate fragmentation from actual explosive basin
    draw_case(
        axes[1],
        removed_edges=["e1", "e5", "e6"],
        title="Explosive regime\nintermediate fragmentation",
        regime_label="Explosive regime",
        regime_color="#E45756",
        note="Intermediate components enable instability",
    )

    # Confinement-prone: weak fragmentation / mostly ring-like
    draw_case(
        axes[2],
        removed_edges=["e1"],
        title="Confinement-prone\nweak fragmentation",
        regime_label="Confinement regime",
        regime_color="#54A24B",
        note="Large connected component confines response",
    )

    legend_items = [
        mpatches.Patch(color="#4C78A8", label="Component 1"),
        mpatches.Patch(color="#F58518", label="Component 2"),
        mpatches.Patch(color="#54A24B", label="Component 3"),
        mpatches.Patch(color="red", alpha=0.45, label="Removed edge"),
    ]

    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.02),
    )

    fig.suptitle(
        "Figure 3. Structural fragmentation determines propagation, explosive, and confinement regimes",
        fontsize=16,
        fontweight="normal",
        y=0.98,
    )

    fig.text(
        0.5,
        0.085,
        (
            "All cases use the same n=8 ring node set. Dashed red edges indicate removed links. "
            "Explosive response appears in an intermediate fragmentation regime, where local gradient "
            "interference can emerge (see Fig. 5)."
        ),
        ha="center",
        fontsize=10,
    )

    plt.subplots_adjust(
        left=0.03,
        right=0.98,
        top=0.82,
        bottom=0.18,
        wspace=0.18,
    )

    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()