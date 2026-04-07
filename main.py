import heapq
import math
import random
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
import networkx as nx

matplotlib.use("MacOSX")

#_______________________________________________________________________________

N_NODES        = 9
RANDOM_SEED    = 42
EDGE_DENSITY   = 0.55
ANIM_INTERVAL  = 820
ANIM_REPEAT    = False

#_______________________________________________________________________________

DPI         = 110
SCREEN_W    = 12.8
SCREEN_H    = 7.8

#_______________________________________________________________________________

C = {
    "bg"       : "#0F1117",
    "panel"    : "#161B27",
    "node_off" : "#2E3550",
    "node_on"  : "#3B82F6",
    "node_cur" : "#F43F5E",
    "edge_off" : "#2A3048",
    "edge_on"  : "#3B82F6",
    "edge_rej" : "#F43F5E",
    "edge_cand": "#FBBF24",
    "text"     : "#E2E8F0",
    "title"    : "#93C5FD",
    "sub"      : "#64748B",
    "lbl"      : "#94A3B8",
}

#_______________________________________________________________________________

CLASSIC_EDGES_9 = [
    (0,1,4),(0,7,8),(1,2,8),(1,7,11),(2,3,7),(2,5,4),(2,8,2),
    (3,4,9),(3,5,14),(4,5,10),(5,6,2),(6,7,1),(6,8,6),(7,8,7),
]

def generate_edges(n, seed=RANDOM_SEED, density=EDGE_DENSITY):
    if n == 9:
        return CLASSIC_EDGES_9

    rng   = random.Random(seed)
    nodes = list(range(n))
    rng.shuffle(nodes)

    edge_dict = {}
    for i in range(n - 1):
        u, v = nodes[i], nodes[i + 1]
        key  = (min(u,v), max(u,v))
        if key not in edge_dict:
            edge_dict[key] = rng.randint(1, 20)

    for u in range(n):
        for v in range(u + 1, n):
            key = (u, v)
            if key not in edge_dict and rng.random() < density:
                edge_dict[key] = rng.randint(1, 20)

    return [(u, v, w) for (u, v), w in edge_dict.items()]


def build_adj(edges, n):
    adj = {i: [] for i in range(n)}
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    return adj


def ring_positions(n):
    pos = {}
    for i in range(n):
        angle = 2 * math.pi * i / n - math.pi / 2
        pos[i] = (0.5 + 0.42 * math.cos(angle),
                  0.5 + 0.42 * math.sin(angle))
    return pos


CLASSIC_POS_9 = {
    0:(0.10,0.50),1:(0.28,0.82),2:(0.55,0.82),3:(0.82,0.55),
    4:(0.82,0.20),5:(0.55,0.20),6:(0.35,0.20),7:(0.18,0.22),8:(0.46,0.52),
}

def get_positions(n):
    return CLASSIC_POS_9 if n == 9 else ring_positions(n)


#_______________________________________________________________________________

def prim(adj, n, start=0):
    visited   = {start}
    heap      = [(w, start, v) for v, w in adj[start]]
    heapq.heapify(heap)
    mst_edges = []
    steps     = [{"mst": [], "visited": {start}, "current": None}]

    while heap and len(visited) < n:
        w, u, v = heapq.heappop(heap)
        if v in visited:
            continue
        visited.add(v)
        mst_edges.append((u, v, w))
        steps.append({
            "mst"    : list(mst_edges),
            "visited": set(visited),
            "current": (u, v, w),
        })
        for nbr, wt in adj[v]:
            if nbr not in visited:
                heapq.heappush(heap, (wt, v, nbr))

    steps.append({"mst": list(mst_edges), "visited": set(range(n)), "current": None})
    total = sum(e[2] for e in mst_edges)
    return mst_edges, total, steps


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank   = [0] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        return True


def kruskal(edges, n):
    sorted_edges = sorted(edges, key=lambda e: e[2])
    uf           = UnionFind(n)
    mst_edges    = []
    rejected     = []
    steps        = [{"mst": [], "rejected": [], "current": None}]

    for u, v, w in sorted_edges:
        if uf.union(u, v):
            mst_edges.append((u, v, w))
            steps.append({
                "mst"     : list(mst_edges),
                "rejected": list(rejected),
                "current" : (u, v, w),
                "action"  : "added",
            })
        else:
            rejected.append((u, v, w))
            steps.append({
                "mst"     : list(mst_edges),
                "rejected": list(rejected),
                "current" : (u, v, w),
                "action"  : "rejected",
            })

    steps.append({"mst": list(mst_edges), "rejected": list(rejected), "current": None})
    total = sum(e[2] for e in mst_edges)
    return mst_edges, total, steps


#_______________________________________________________________________________

def draw_state(ax, G, pos, edges_list,
               mst_set=None, rejected_set=None,
               visited=None, current=None,
               title="", subtitle="",
               node_size=500, title_fs=12, sub_fs=8):

    mst_set      = set(map(frozenset, mst_set      or []))
    rejected_set = set(map(frozenset, rejected_set or []))
    visited      = visited or set()

    ax.set_facecolor(C["panel"])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    cur_nodes = set(current[:2]) if current else set()

    node_colors = [
        C["node_cur"] if n in cur_nodes
        else C["node_on"] if n in visited
        else C["node_off"]
        for n in G.nodes()
    ]

    edge_colors, edge_widths = [], []
    for u, v in G.edges():
        fs = frozenset([u, v])
        if current and frozenset(current[:2]) == fs:
            edge_colors.append(C["edge_cand"]); edge_widths.append(3.8)
        elif fs in mst_set:
            edge_colors.append(C["edge_on"]);   edge_widths.append(3.2)
        elif fs in rejected_set:
            edge_colors.append(C["edge_rej"]);  edge_widths.append(1.4)
        else:
            edge_colors.append(C["edge_off"]);  edge_widths.append(1.2)

    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=node_colors, node_size=node_size,
                           linewidths=1.5, edgecolors="#1E293B")
    nx.draw_networkx_labels(G, pos, ax=ax,
                            font_size=9, font_weight="bold",
                            font_color="white")
    nx.draw_networkx_edges(G, pos, ax=ax,
                           edge_color=edge_colors, width=edge_widths, alpha=0.92)
    edge_labels = {(u, v): w for u, v, w in edges_list}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax,
                                 font_size=7, font_color=C["lbl"],
                                 bbox=dict(boxstyle="round,pad=0.12",
                                           fc=C["panel"], ec="none", alpha=0.85))

    ax.set_title(title, fontsize=title_fs, fontweight="bold",
                 color=C["title"], pad=7)
    ax.text(0.5, -0.03, subtitle, ha="center", va="top",
            transform=ax.transAxes, fontsize=sub_fs, color=C["sub"])


#_______________________________________________________________________________

def plot_original(G, pos, edges_list, n):
    fig, ax = plt.subplots(figsize=(SCREEN_W * 0.52, SCREEN_H * 0.80),
                           dpi=DPI, layout="constrained")
    fig.patch.set_facecolor(C["bg"])
    draw_state(ax, G, pos, edges_list,
               title=f"Original Weighted Graph  ({n} nodes · {len(edges_list)} edges)",
               subtitle="Prim & Kruskal will both find the Minimum Spanning Tree",
               node_size=560, title_fs=13, sub_fs=9)
    legend_items = [
        mpatches.Patch(color=C["node_off"], label="Node"),
        mpatches.Patch(color=C["edge_off"], label="Edge"),
    ]
    ax.legend(handles=legend_items, loc="lower right",
              fontsize=8, framealpha=0.6,
              facecolor=C["panel"], labelcolor=C["text"],
              edgecolor="#2E3550")
    fig.suptitle("Prim & Kruskal — Minimum Spanning Tree",
                 fontsize=14, fontweight="bold", color=C["title"])
    return fig


#_______________________________________________________________________________

def make_animation(G, pos, edges_list, steps, algo_name,
                   total, mst_edges, legend_items, suptitle):
    fig, ax = plt.subplots(figsize=(SCREEN_W * 0.75, SCREEN_H * 0.85),
                           dpi=DPI, layout="constrained")
    fig.patch.set_facecolor(C["bg"])
    fig.suptitle(suptitle, fontsize=15, fontweight="bold", color=C["title"])

    n_steps = len(steps)

    def draw_frame(i):
        ax.cla()
        step    = steps[i]
        current = step.get("current")
        mst     = step.get("mst", [])
        rej     = step.get("rejected", [])
        visited = step.get("visited", {nd for e in mst for nd in e[:2]})

        is_final = (i == n_steps - 1)

        if is_final:
            title    = f"✓  {algo_name} complete — MST total cost = {total}"
            subtitle = "MST edges: " + "  ".join(f"{u}–{v}" for u,v,_ in mst_edges)
        elif current is None:
            title    = f"{algo_name}  — initialising…"
            subtitle = ("Starting from node 0" if "Prim" in algo_name
                        else "Edges sorted by weight, processing in order…")
        else:
            u, v, w     = current
            cost_so_far = sum(e[2] for e in mst)
            step_num    = i
            total_steps = n_steps - 2
            if "Prim" in algo_name:
                title   = f"Add edge  {u} – {v}   (weight = {w})"
                subtitle = (f"Step {step_num} / {total_steps}  ·  "
                            f"MST cost so far: {cost_so_far}")
            else:
                action = step.get("action", "added")
                symbol = "✓ Accept" if action == "added" else "✗ Reject"
                reason = "no cycle formed" if action == "added" else "would form a cycle"
                title   = f"{symbol}  edge {u} – {v}   (weight = {w})   —   {reason}"
                subtitle = (f"Step {step_num} / {total_steps}  ·  "
                            f"MST cost so far: {cost_so_far}")

        draw_state(ax, G, pos, edges_list,
                   mst_set=mst, rejected_set=rej,
                   visited=visited,
                   current=current if not is_final else None,
                   title=title, subtitle=subtitle,
                   node_size=520, title_fs=12, sub_fs=8.5)

        ax.legend(handles=legend_items, loc="lower right",
                  fontsize=7.5, framealpha=0.7,
                  facecolor=C["panel"], labelcolor=C["text"],
                  edgecolor="#2E3550")

    anim = animation.FuncAnimation(
        fig, draw_frame,
        frames=n_steps,
        interval=ANIM_INTERVAL,
        repeat=ANIM_REPEAT,
    )
    return fig, anim


#_______________________________________________________________________________

def main():
    plt.rcParams.update({
        "figure.dpi"         : DPI,
        "savefig.dpi"        : DPI * 2,
        "font.size"          : 9,
        "axes.titlesize"     : 12,
        "axes.labelsize"     : 9,
        "legend.fontsize"    : 8,
        "figure.facecolor"   : C["bg"],
        "text.color"         : C["text"],
        "figure.constrained_layout.use"    : True,
        "figure.constrained_layout.h_pad" : 0.15,
        "figure.constrained_layout.w_pad" : 0.15,
    })

    n     = N_NODES
    edges = generate_edges(n)
    adj   = build_adj(edges, n)
    pos   = get_positions(n)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)

    p_edges, p_total, p_steps = prim(adj, n, start=0)
    k_edges, k_total, k_steps = kruskal(edges, n)

    print("=" * 50)
    print(f"  PRIM'S MST  (N={n})")
    print("=" * 50)
    for u, v, w in p_edges:
        print(f"  Edge {u} – {v}   weight = {w}")
    print(f"  Total cost: {p_total}\n")

    print("=" * 50)
    print(f"  KRUSKAL'S MST  (N={n})")
    print("=" * 50)
    for u, v, w in k_edges:
        print(f"  Edge {u} – {v}   weight = {w}")
    print(f"  Total cost: {k_total}\n")

    fig1 = plot_original(G, pos, edges, n)

    prim_legend = [
        mpatches.Patch(color=C["node_on"],   label="In MST"),
        mpatches.Patch(color=C["node_cur"],  label="Just added"),
        mpatches.Patch(color=C["edge_on"],   label="MST edge"),
        mpatches.Patch(color=C["edge_cand"], label="Candidate edge"),
        mpatches.Patch(color=C["node_off"],  label="Unvisited"),
    ]
    fig2, anim_prim = make_animation(
        G, pos, edges, p_steps,
        algo_name="Prim's Algorithm",
        total=p_total, mst_edges=p_edges,
        legend_items=prim_legend,
        suptitle="Prim's Algorithm — Animated Step-by-Step",
    )

    kruskal_legend = [
        mpatches.Patch(color=C["node_on"],   label="In MST"),
        mpatches.Patch(color=C["edge_on"],   label="MST edge"),
        mpatches.Patch(color=C["edge_cand"], label="Considering"),
        mpatches.Patch(color=C["edge_rej"],  label="Rejected (cycle)"),
        mpatches.Patch(color=C["node_off"],  label="Not yet in MST"),
    ]
    fig3, anim_kruskal = make_animation(
        G, pos, edges, k_steps,
        algo_name="Kruskal's Algorithm",
        total=k_total, mst_edges=k_edges,
        legend_items=kruskal_legend,
        suptitle="Kruskal's Algorithm — Animated Step-by-Step",
    )

    plt.show()


if __name__ == "__main__":
    main()