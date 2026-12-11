"""Figures for the paper and README, from results/<version>/scores.json."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VERSION = open(os.path.join(ROOT, "bench", "data", "VERSION")).read().strip()
RES = os.path.join(ROOT, "results", VERSION)
OUT = os.path.join(RES, "figs")
os.makedirs(OUT, exist_ok=True)

# Categorical slots in fixed order (validated reference palette); text stays in text inks.
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SIGNALS = ["Self-reported (question + confidence)", "Grounded verifier", "Self-consistency", "Combined (learned)"]
LABEL = {"Self-reported (question + confidence)": "Self-reported", "Grounded verifier": "Grounded verifier",
         "Self-consistency": "Self-consistency", "Combined (learned)": "Combined"}
CONF_NAME = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5", "opus": "Opus 5.5", "haiku+blocking": "Haiku 5.5 + blocking flag",
             "sonnet+blocking": "Sonnet 5.5 + blocking flag", "opus+blocking": "Opus 5.5 + blocking flag"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False})

S = json.load(open(os.path.join(RES, "scores.json")))["models"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. Risk-coverage, one panel per model (production prompt).
models = [m for m in ("haiku", "sonnet", "opus") if m in S]
fig, axes = plt.subplots(1, len(models), figsize=(2.45 * len(models), 2.35), sharey=True)
axes = axes if len(models) > 1 else [axes]
for ax, m in zip(axes, models):
    sel = S[m]["selective"]
    for i, sig in enumerate(SIGNALS):
        if sig not in sel:
            continue
        c = sel[sig]["curve"]
        ax.plot([x for x, _ in c], [y for _, y in c], color=SLOT[i], lw=1.6, label=LABEL[sig])
    nat = sel["native_policy"]
    ax.plot([nat["coverage"]], [nat["risk"]], marker="o", ms=5.5, mfc="white", mec=INK, mew=1.1, ls="none", label="Book unless it asked (production prompt)")
    if m + "+blocking" in S:
        nb = S[m + "+blocking"]["selective"]["native_policy"]
        ax.plot([nb["coverage"]], [nb["risk"]], marker="D", ms=5.5, mfc=INK, mec="white", mew=1.0, ls="none", label="Book unless blocking (one-field change)")
    ax.axhline(0.05, color=INK2, lw=0.6, ls=(0, (3, 3)))
    ax.set_title(CONF_NAME[m], color=INK, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.62)
    ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].set_ylabel("Share of booked orders that are wrong")
fig.supxlabel("Share of all orders booked without a person", fontsize=8.5, y=-0.06, color=INK)
axes[0].text(0.99, 0.058, "5% risk", ha="right", va="bottom", color=INK2, fontsize=7, transform=axes[0].get_yaxis_transform())
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.3), fontsize=7.5, handlelength=1.6)
save(fig, "risk_coverage")

# 2. Asking: defective orders flagged vs clean orders flagged, per configuration.
confs = [c for c in ("haiku", "haiku+blocking", "sonnet", "sonnet+blocking", "opus", "opus+blocking") if c in S]
fig, ax = plt.subplots(figsize=(5.2, 2.3))
w = 0.38
for i, c in enumerate(confs):
    a = S[c]["asking"]
    for j, (v, col) in enumerate([(a["ask_recall"], SLOT[0]), (a["over_ask_clean"], SLOT[1])]):
        x = i + (j - 0.5) * (w + 0.02)
        ax.bar(x, v, width=w, color=col, label=["Defective orders flagged (want high)", "Clean orders flagged (want low)"][j] if i == 0 else None)
        ax.text(x, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(range(len(confs)))
ax.set_xticklabels([CONF_NAME[c].replace(" + ", "\n+ ") for c in confs], fontsize=7.5)
ax.set_ylim(0, 1.15)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=7.5)
save(fig, "asking")
print("figures in", OUT)
