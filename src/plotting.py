"""One figure style for every notebook. Colors belong to entities, not to positions."""
import matplotlib.pyplot as plt

from .config import FIGURES

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
METHOD_COLOR = {"pca": BLUE, "gaussian_rp": ORANGE, "sparse_rp": AQUA}
METHOD_NAME = {"pca": "PCA", "gaussian_rp": "Gaussian projection",
               "sparse_rp": "Sparse projection", "none": "No reduction",
               "pca+std": "StandardScaler + PCA"}
CLASSIFIER_NAME = {"logreg": "Logistic regression", "forest": "Random forest"}
CLASSIFIER_COLOR = {"logreg": BLUE, "forest": ORANGE}
ACTIVITY_COLOR = dict(zip(range(1, 7), (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN)))
ACTIVITY_MARKER = dict(zip(range(1, 7), "o^vsDP"))

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 170, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.8, "lines.markersize": 5})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")


def activity_scatter(ax, Z, y, names, size=6):
    for c, name in names.items():
        i = y == c
        ax.scatter(Z[i, 0], Z[i, 1], s=size, c=ACTIVITY_COLOR[c], marker=ACTIVITY_MARKER[c],
                   linewidths=0, alpha=0.6, label=name, rasterized=True)
    ax.grid(False)
