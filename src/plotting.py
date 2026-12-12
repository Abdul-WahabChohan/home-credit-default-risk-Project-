"""One shared look for every chart in the project."""
import matplotlib.pyplot as plt
import seaborn as sns

from .data import FIGURES

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed, colour-blind-safe order. Blue = repaid, orange = default, everywhere.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REPAID, DEFAULT = PALETTE[0], PALETTE[1]
CLASS_NAMES = {0: "Repaid (0)", 1: "Default (1)"}
CLASS_COLORS = {0: REPAID, 1: DEFAULT}
DIVERGING = sns.diverging_palette(250, 25, s=85, l=50, center="light", as_cmap=True)


def set_style():
    sns.set_theme(style="white", rc={
        "figure.dpi": 90, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb", "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.titleweight": "bold",
        "axes.titlesize": 11.5, "axes.titlelocation": "left", "axes.labelsize": 10,
        "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "legend.frameon": False, "lines.linewidth": 2,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
    })


def save(fig, name: str):
    """Save to reports/figures. Names start with the phase number, e.g. 01_missing."""
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png")
    plt.show()
