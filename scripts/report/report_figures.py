"""Figures of the final report, drawn from report_data.json (written by report_data.py).

Usage (repository root): python scripts/report/report_figures.py <dir with report_data.json> <figure dir>
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle   # noqa: E402

src, out = sys.argv[1], sys.argv[2]
D = json.load(open(os.path.join(src, "report_data.json"), encoding="utf-8"))
R = D["runs"]
os.makedirs(out, exist_ok=True)

COL = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}                  # one hue per group, in every figure
SHADE = {"A": {"28K": "#9cc3f0", "56K": "#2a78d6", "112K": "#12396b"},  # document length: light to dark
         "B": {"28K": "#f5b496", "56K": "#c64a17"}}
MARK = {"A": "o", "B": "s", "C": "^"}
LMARK = {"28K": "o", "56K": "s", "112K": "D"}
INK, INK2, GRID, OFF, MUTE = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d4", "#a3a29d"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 9,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.7, "axes.titlesize": 9,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def clean(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(out, name + ".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------ 1. the three reading loops
def loops():
    fig, ax = plt.subplots(figsize=(5.5, 2.75))
    ax.set_xlim(0, 118.5)
    ax.set_ylim(0, 55)
    ax.axis("off")
    n, x0, dx, w, h = 6, 41, 11.2, 7.6, 4.6

    def box(x, y, bw, bh, fc, ec, text="", color=INK, size=7.5, ls="-", lw=0.8, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.7", fc=fc, ec=ec, lw=lw, ls=ls))
        if text:
            ax.text(x + bw / 2, y + bh / 2 - 0.1, text, ha="center", va="center", fontsize=size, color=color, fontweight=weight)

    def arrow(a, b, color=INK2, lw=0.8, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=5, lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0))

    rows = [(42.5, "(a) MemAgent", "reads every chunk and\nrewrites the whole memory", [1] * 6, 1),
            (24.0, "(b) Relevance-gated reading", "skips low-scoring chunks:\nno call, memory unchanged", [1, 0, 1, 0, 0, 1], 1),
            (4.5, "(c) Multi-head memory", "rewrites one of four\nheads per chunk", [1] * 6, 4)]
    for y, name, desc, reads, heads in rows:
        ax.text(0, y + 6.6, name, fontsize=8.5, fontweight="bold", color=INK, va="center")
        ax.text(0, y + 2.0, desc, fontsize=7.5, color=INK2, va="center", linespacing=1.15)
        y_chunk, y_mem = y + 5.6, y - 2.6
        last = None
        for i in range(n):
            x = x0 + i * dx
            on = reads[i]
            box(x, y_chunk, w, h, "#e8f1fc" if on else "#f4f3f0", COL["A"] if on else MUTE, rf"$c_{i + 1}$",
                INK if on else MUTE, ls="-" if on else (0, (2, 1.5)))
            if name.startswith("(b)"):                                  # relevance score above each chunk
                s = [4.2, 1.0, 3.4, 0.6, 1.5, 3.8][i] * 0.75
                ax.add_patch(Rectangle((x + w / 2 - 1.1, y_chunk + h + 0.7), 2.2, s, fc=INK2 if on else OFF, ec="none"))
            if on:
                arrow((x + w / 2, y_chunk - 0.2), (x + w / 2, y_mem + 4.3), COL["A"], 1.0)
            if heads == 1:
                box(x, y_mem, w, 4.0, "white" if on else "#f4f3f0", INK2 if on else MUTE, rf"$m_{i + 1}$" if on else "copy",
                    INK if on else MUTE, size=7.5 if on else 6.5)
            else:
                for k in range(4):
                    hit = i % 4 == k
                    ax.add_patch(Rectangle((x + k * w / 4 + 0.12, y_mem), w / 4 - 0.24, 4.0, lw=0.6,
                                           fc=COL["A"] if hit else ("white" if i > k or i >= 4 else "#f4f3f0"), ec=INK2))
            if last is not None:
                arrow((last, y_mem + 2), (x - 0.2, y_mem + 2), INK2 if on else MUTE, 0.7)
            last = x + w + 0.2
        xa = x0 + n * dx + 0.3
        arrow((last, y_mem + 2), (xa - 0.2, y_mem + 2), INK2, 0.7)
        box(xa, y_mem - 0.2, 8.6, 4.4, INK, INK, "answer", "white", size=7.5)
    ax.text(x0 - 1.2, 24.0 + 5.6 + h + 2.0, "BM25", fontsize=7, color=INK2, ha="right", va="center")
    save(fig, "loops")


# ------------------------------------------------------------------ 2. reproduction
def reproduction():
    fig, ax = plt.subplots(figsize=(5.5, 2.45))
    cells, lens = D["reproduction"]["cells"], ["7K", "14K", "28K", "56K"]
    name = {"A": "A: MemAgent (RL)", "B": "B: same loop, no RL", "C": "C: full context"}
    for g in "ABC":
        xs = [i for i, L in enumerate(lens) if L in cells[g]]
        ys = [cells[g][lens[i]]["sub_em"] for i in xs]
        err = [196 * math.sqrt(y / 100 * (1 - y / 100) / 128) for y in ys]
        ax.plot(xs, [cells[g][lens[i]]["paper"] for i in xs], ls=(0, (4, 2)), lw=1.3, color=COL[g], marker=MARK[g], ms=5.5,
                mfc="white", mec=COL[g], mew=1.3, zorder=2)
        ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=COL[g], elinewidth=1, alpha=0.5, zorder=2)
        ax.plot(xs, ys, lw=2, color=COL[g], marker=MARK[g], ms=6, mec="white", mew=0.8, zorder=3)
        ax.annotate(g, (xs[-1], ys[-1]), xytext=(9, 0), textcoords="offset points", va="center", fontweight="bold")
    ax.set_xticks(range(4), lens)
    ax.set_xlim(-0.3, 3.35)
    ax.set_ylim(35, 92)
    ax.set_xlabel("Document length (tokens)")
    ax.set_ylabel("Accuracy (%)")
    clean(ax)
    hs = [Line2D([], [], color=COL[g], marker=MARK[g], lw=2, ms=6, mec="white") for g in "ABC"]
    hs += [Line2D([], [], color=INK2, lw=2, marker="o", ms=5, mec="white"),
           Line2D([], [], color=INK2, ls=(0, (4, 2)), lw=1.3, marker="o", ms=5, mfc="white")]
    ax.legend(hs, [name[g] for g in "ABC"] + ["Ours (95% CI)", "Paper"], loc="center left", bbox_to_anchor=(1.0, 0.5),
              frameon=False, fontsize=8, labelcolor=INK, handlelength=2.6)
    save(fig, "reproduction")


# ------------------------------------------------------------------ 3. skipping: change in accuracy
def skipping():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.35), sharey=True, gridspec_kw=dict(width_ratios=[3, 2], wspace=0.08))
    for ax, g, lens, title in ((axes[0], "A", ["28K", "56K", "112K"], "Group A (RL-trained)"),
                               (axes[1], "B", ["28K", "56K"], "Group B (no RL)")):
        ax.axhline(0, color=INK2, lw=0.9, zorder=1)
        off = {3: [-0.2, 0, 0.2], 2: [-0.12, 0.12]}[len(lens)]
        for L, o in zip(lens, off):
            for i, c in enumerate(("q30", "q50", "q70")):
                e, col = R[f"{g}-{L}-{c}"], SHADE[g][L]
                ax.plot([i + o] * 2, [e["lo"], e["hi"]], color=col, lw=1.6, zorder=2, solid_capstyle="butt")
                ax.plot(i + o, e["delta"], marker=LMARK[L], ms=6, color=col, mec="white", mew=0.8, zorder=3)
        ax.set_xticks(range(3), ["30%", "50%", "70%"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(title)
        ax.set_xlabel("Chunks skipped")
        clean(ax)
        ax.legend([Line2D([], [], color=SHADE[g][L], marker=LMARK[L], lw=1.6, ms=6, mec="white") for L in lens], lens,
                  loc="lower left", frameon=False, fontsize=8, handlelength=1.4, borderaxespad=0.2, labelcolor=INK)
    axes[0].set_ylabel("Change in accuracy (points)")
    axes[0].set_ylim(-27, 12)
    save(fig, "skipping")


# ------------------------------------------------------------------ 4. why skipping costs accuracy
def evidence():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), gridspec_kw=dict(width_ratios=[1.12, 1], wspace=0.3))
    ax = axes[0]
    ax.axhline(0, color=INK2, lw=0.9, zorder=1)
    ax.axvline(1, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for L in ("28K", "56K", "112K"):
        pts = [(R[f"A-{L}-{c}"]["reads"] / D["documents"][L]["own_chunks"], R[f"A-{L}-{c}"]["delta"], c)
               for c in ("q70", "q50", "q30")]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SHADE["A"][L], lw=1.2, alpha=0.8, zorder=2)
        for x, y, c in pts:
            ax.plot(x, y, marker=LMARK[L], ms=6, color=SHADE["A"][L], mec="white", mew=0.8, zorder=3)
    ax.text(1.03, -17.6, "budget = relevant\nchunks", fontsize=7, color=INK2, va="bottom", linespacing=1.1)
    ax.set_xlabel("Chunks read / relevant chunks")
    ax.set_ylabel("Change in accuracy (points)")
    ax.set_xlim(0.3, 1.8)
    ax.set_ylim(-18, 4)
    ax.set_title("(a) Budget against relevant chunks")
    ax.legend([Line2D([], [], color=SHADE["A"][L], marker=LMARK[L], lw=1.2, ms=6, mec="white") for L in ("28K", "56K", "112K")],
              ["28K", "56K", "112K"], loc="lower right", frameon=False, fontsize=8, handlelength=1.4, labelcolor=INK,
              bbox_to_anchor=(1.0, 0.2))
    clean(ax)
    ax = axes[1]
    s, w = D["evidence_split"], 0.34
    XB = (0, 1.2, 2.6, 3.8)                                  # bar-pair centres: A read, A skipped, B read, B skipped
    for i, (g, k) in enumerate((("A", "kept"), ("A", "missed"), ("B", "kept"), ("B", "missed"))):
        x = XB[i]
        for j, (m, fc) in enumerate((("full", OFF), ("skip", COL[g]))):
            v = s[g][f"{k}_{m}_pct"]
            ax.bar(x + (j - 0.5) * (w + 0.03), v, w, color=fc, zorder=2)
            ax.text(x + (j - 0.5) * (w + 0.03), v + 1.5, f"{math.floor(v + 0.5):.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(XB, ["evidence\nread", "evidence\nskipped"] * 2)
    ax.tick_params(axis="x", labelsize=7.5, length=0)
    for x, label in (((XB[0] + XB[1]) / 2, "A (RL-trained)"), ((XB[2] + XB[3]) / 2, "B (no RL)")):
        ax.annotate(label, xy=(x, 0), xycoords=("data", "axes fraction"), xytext=(0, -27), textcoords="offset points",
                    ha="center", va="top", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) Accuracy, evidence read or skipped")
    ax.legend([Patch(fc=OFF), (Patch(fc=COL["A"]), Patch(fc=COL["B"]))], ["full read", "with skipping"], loc="upper right",
              frameon=False, fontsize=7.5, ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0.1, labelcolor=INK,
              handler_map={tuple: matplotlib.legend_handler.HandlerTuple(ndivide=None, pad=0.2)})
    clean(ax)
    save(fig, "evidence")


# ------------------------------------------------------------------ 5. why multi-head memory does not help
def multihead():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.85), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.28))
    ax, dec = axes[0], D["multi_head"]["decomposition"]
    part = [("retention", "#12396b", "retention"), ("capture", "#8a8984", "capture"), ("final_step", "#c64a17", "final answer")]
    keys = ["A-28K", "A-56K", "A-112K", "B-28K", "B-56K"]
    ax.axhline(0, color=INK2, lw=0.9, zorder=3)
    for i, k in enumerate(keys):
        x = i + (0.3 if i > 2 else 0)
        for j, (p, c, _) in enumerate(part):
            ax.bar(x + (j - 1) * 0.26, dec[k][p], 0.23, color=c, zorder=2)
    ax.set_xticks([0, 1, 2, 3.3, 4.3], [k.replace("-", "\n") for k in keys])
    ax.set_ylabel("Contribution (points)")
    ax.set_ylim(-14, 11)
    ax.set_title("(a) Change, four heads vs. one")
    ax.legend([Patch(fc=c) for _, c, _ in part], [n for _, _, n in part], loc="upper left", frameon=False, fontsize=7.5,
              ncol=3, handlelength=1.0, columnspacing=0.9, borderaxespad=0.1, labelcolor=INK)
    clean(ax)
    ax = axes[1]
    for j, g in enumerate("AB"):
        v = D["multi_head"]["by_heads"][g]
        for k in range(1, 5):
            e = v[str(k)]
            x = k + (j - 0.5) * 0.4
            ax.bar(x, e["acc"], 0.36, color=COL[g], zorder=2)
            ax.text(x, e["acc"] + 1.5, f"{math.floor(e['acc'] + 0.5):.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(1, 5))
    ax.set_xlabel("Heads that hold the answer")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(b) Answer kept in memory")
    ax.legend([Patch(fc=COL[g]) for g in "AB"], ["A", "B"], loc="upper left", frameon=False, fontsize=8, handlelength=1.0,
              ncol=2, columnspacing=0.9, borderaxespad=0.1, labelcolor=INK)
    clean(ax)
    save(fig, "multihead")


for f in (loops, reproduction, skipping, evidence, multihead):
    f()
print("figures written to", out)
