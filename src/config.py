"""Choices fixed BEFORE any experiment was run. Do not edit after looking at results."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"
FIGURES = RESULTS / "figures"

SEED = 42                     # sampling, random forest
SEEDS = (0, 1, 2, 3, 4)       # repeated random methods
N_SPLITS = 5                  # GroupKFold, group = volunteer
TOLERANCE = 0.02              # allowed macro-F1 drop

D_GRID = (5, 10, 20, 30, 40, 50, 60, 70, 80, 100, 150, 200, 300)
D_PROJECTION = (10, 50, 150, 300)
D_SOLVERS = (10, 50, 150)
RF_TREES = 100                # number of trees, search and final
D_SCALER_CHECK = 50           # the one setting repeated with StandardScaler

# Selection rule. The reference is the better of the two 561-feature baselines, by
# mean CV macro-F1. Candidates are every (method, d, classifier) in cv_results.csv
# from the unscaled grid. Take the smallest d within TOLERANCE of the reference.
# Ties at equal d go to the first entry in these orders (simplest first).
METHOD_ORDER = ("pca", "gaussian_rp", "sparse_rp")
CLASSIFIER_ORDER = ("logreg", "forest")
# H1 and H2 are judged per classifier, against that classifier's own baseline.
