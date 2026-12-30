"""Every cross-validation run used in Parts C and E. `python -m src.grid` resumes."""
from .config import D_GRID, D_PROJECTION, D_SCALER_CHECK, SEEDS
from .data import load_train
from .evaluate import run_grid

PART_C = ([("none", 561, c, 0) for c in ("logreg", "forest")]
          + [("pca", d, c, 0) for d in D_GRID for c in ("logreg", "forest")]
          + [("pca+std", D_SCALER_CHECK, c, 0) for c in ("logreg", "forest")])
PART_E = [(m, d, "logreg", s) for m in ("gaussian_rp", "sparse_rp")
          for d in D_PROJECTION for s in SEEDS]

if __name__ == "__main__":
    run_grid(*load_train(), PART_C + PART_E)
