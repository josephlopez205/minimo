# Compressing Human Motion

How few of 561 smartphone features are enough to recognize the activities of people the model has never seen?
Unit 7 project; the plan is in [Research_Plan.md](Research_Plan.md). The paper is submitted separately and is not kept in this repository.

**Result.** The rule fixed in advance chose PCA with 60 dimensions and logistic regression.

| | Values per window | Macro-F1, grouped CV | Macro-F1, 9 unseen people (95% interval) |
|---|---|---|---|
| PCA, d = 60 | 60 | 0.918 | 0.940 (0.904 to 0.966) |
| All features | 561 | 0.937 | 0.961 (0.930 to 0.984) |

The drop was within the 0.02 limit in cross-validation (0.019) and just over it on the test set (0.0204).

## Run it

Python 3.11. The data (about 60 MB) is downloaded on first use.

```bash
pip install -r requirements.txt
python -m pytest tests          # fold separation, PCA against Scikit-Learn, selection rule
python run_all.py               # notebooks A to H, reusing results/cv_results.csv
python run_all.py --fresh       # the same, recomputing every cross-validation run
```

Allow about 35 minutes for `--fresh` on a two-core laptop. Close other programs if you need clean timings.
The table above comes from `results/cv_results.csv` and `results/final_metrics.json`.

## The test set

It was scored once, by `python -m src.finalize test`, after `results/final_choice.json` was committed.
That command refuses to run again, and notebook H only reads the saved metrics.
Before that, the test files were opened only for the integrity checks (sizes, range, missing values, volunteers, class counts).

## Layout

| Path | Contents |
|---|---|
| `src/config.py` | Seeds, grids and the selection rule, committed before the first run |
| `src/` | `data`, `pca` (own SVD version), `evaluate`, `grid`, `autoencoder`, `finalize`, `plotting` |
| `notebooks/` | One per part, A to H, with outputs |
| `results/` | CSV and JSON results, figures |
| `models/pipeline.joblib` | Final fitted pipeline (PCA, logistic regression) |

## Handoff note for the data product

- **Chosen d:** 60, the smallest tested value within 0.02 macro-F1 of the baseline in grouped cross-validation.
- **Input:** the 561 features in the original column order, unscaled. There is no scaler in the pipeline.
- **Output:** activity codes 1 to 6 (walking, upstairs, downstairs, sitting, standing, laying).
- **Limits:** 30 volunteers aged 19 to 48, phone at the waist, scripted activities. Scores per test person run from 0.82 to 0.98.
  The projection saves storage and transmission, not computation.
- Load the model with the Scikit-Learn version in `requirements.txt`. Only load joblib files you trust.

Data: Reyes-Ortiz et al. (2013), [doi.org/10.24432/C54S4K](https://doi.org/10.24432/C54S4K), CC BY 4.0.
