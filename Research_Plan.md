# Research plan: Compressing Human Motion

**Unit:** 7, Dimensionality Reduction
**Team:** _names_  |  **Start:** _date_  |  **Length:** 4 weeks
**Companion plan:** `plan-data-product.md`, which uses the results of this one

## 1. Goal

Find the smallest number of dimensions, and the best reduction method, that still recognizes activities of people the model has never seen.

**Main question:** How far can 561 smartphone features be reduced before macro-F1 on unseen people drops by more than 0.02?

**Sub-questions**

1. Does the 95% explained variance rule pick the same number of dimensions (*d*) as cross-validation?
2. At equal *d*, how do PCA and random projection compare on macro-F1 and fitting time?
3. When are randomized and incremental PCA worth using?
4. Do LLE and other manifold methods show structure that PCA misses?
5. Does a nonlinear autoencoder beat PCA by enough to justify its cost?

## 2. Hypotheses

Write these down before running experiments. A rejected hypothesis is still a valid result.

| ID | Hypothesis | Evidence that would reject it |
|---|---|---|
| H1 | Fewer than 100 PCA dimensions stay within 0.02 macro-F1 of the 561-feature baseline | The drop is above 0.02 at every tested *d* below 100 |
| H2 | The 95% variance rule keeps more dimensions than classification needs | Cross-validation picks an equal or larger *d* |
| H3 | PCA beats random projection at small *d*, and the gap shrinks as *d* grows | No gap at *d* = 10, or a gap that does not shrink |
| H4 | A linear autoencoder reaches about the same reconstruction error as PCA | A clear gap remains after training converges |

## 3. Data

- **Source:** [Human Activity Recognition Using Smartphones, UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), CC BY 4.0, DOI 10.24432/C54S4K
- **Size:** 10,299 windows, 561 features, 30 volunteers, 6 activities
- **Training set:** 7,352 windows from 21 volunteers
- **Test set:** 2,947 windows from the other 9 volunteers

**Checks before any modeling**

- [ ] Array shapes match the sizes above
- [ ] No volunteer appears in both sets
- [ ] No missing values; feature range is [−1, 1]
- [ ] Class counts and windows per volunteer are tabulated
- [ ] Duplicate names in `features.txt` are noted; use column positions, not names

## 4. Experiment rules

1. **Split by person.** Use `GroupKFold(n_splits=5)` with the subject ID as the group.
2. **Fit inside the fold.** Put scaling, reduction and classifier in one `Pipeline`.
3. **Use the test set once,** in step 8, after the final choice is written down.
4. **Fix and record seeds.** Average random methods over at least five seeds.
5. **Selection rule, fixed in advance:** choose the smallest *d* whose mean cross-validated macro-F1 is within 0.02 of the baseline. If two methods tie, choose the simpler one.

**Metrics:** macro-F1 (main), macro-F1 per volunteer, reconstruction error, compression ratio, fitting time, prediction time.

**Baseline:** all 561 features with logistic regression and with a random forest.

## 5. Work plan

Letters match the parts of the project handout.

| Step | Week | Work | Output | Done when |
|---|---|---|---|---|
| 0 | 1 | Set up repository, loader and data checks | `src/data.py` | All checks in section 3 pass |
| 1 | 1 | **A.** Distance concentration, simulated and real | Distance plot and table | Real data compared with 561-dimension random data |
| 2 | 1 | **B.** PCA derivation and SVD implementation | `src/pca.py`, proofs | Matches Scikit-Learn up to sign for *d* = 50 |
| 3 | 2 | **C.** Baselines, choice of *d*, compression | `results/cv_results.csv` | At least six values of *d* run for both classifiers |
| 4 | 2 | **D.** Full, randomized and incremental PCA | Timing table | Five runs each; incremental PCA reads from `memmap` |
| 5 | 3 | **E.** Gaussian and sparse random projection | Distortion plot, F1 comparison | Observed distortion compared with the Johnson–Lindenstrauss bound |
| 6 | 3 | **F.** PCA, LLE and one other manifold method | 2-D maps, trustworthiness scores | Three `n_neighbors` values tried for LLE |
| 7 | 4 | **G.** Linear and nonlinear autoencoders | Error and F1 comparison | Subspace angles with PCA reported |
| 8 | 4 | **H.** Lock final choice, run test set once | `results/final_metrics.json` | Choice committed to the repository before the test run |
| 9 | 4 | Report and clean rerun | Report PDF | Everything runs from a fresh environment |

**If time runs short,** cut in this order: the nonlinear autoencoder, sparse projection, the second incremental batch size. Do not cut steps 3 or 8.

## 6. Repository

```text
compressing-human-motion/
├── plan-research.md
├── plan-data-product.md
├── README.md
├── requirements.txt
├── data/              # downloaded by code, not committed
├── src/               # data, pca, evaluate, autoencoder
├── notebooks/         # one per part, A to H
├── results/           # CSV, JSON and figures
├── models/            # final fitted pipeline
└── product/           # see plan-data-product.md
```

## 7. Risks

| Risk | Response |
|---|---|
| Leakage from overlapping windows | Grouped folds everywhere; test that fold groups never overlap |
| Few people (21 for training) | Report the spread across folds and scores per volunteer, not only the mean |
| Random forest runs are slow | Use fewer trees during the search and report the number |
| Manifold methods are slow | Use the 3,000-window sample |
| Attractive 2-D maps are over-read | Pair every map with a trustworthiness score |
| Too many comparisons | Rely on the selection rule in section 4 |

## 8. Handoff to the data product

- [ ] `models/pipeline.joblib`: fitted scaler (if used), reducer and classifier
- [ ] `results/cv_results.csv`: method, *d*, classifier, fold, macro-F1, fitting time
- [ ] `results/final_metrics.json`: test macro-F1, confusion matrix, score per volunteer
- [ ] A short note stating the chosen *d*, the reason and the known limits

## 9. Finished when

- [ ] Each hypothesis is marked supported, rejected or unclear, with evidence
- [ ] The main question is answered with a number and its uncertainty
- [ ] The test set was used once
- [ ] The report is at most 10 pages, excluding references and appendix
- [ ] A teammate can reproduce the main table from the README alone