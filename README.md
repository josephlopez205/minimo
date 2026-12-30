# Compressing Human Motion

How few of 561 smartphone features are enough to recognize the activities of people the model has never seen?
Unit 7 project, with a [web demo](#minimo-the-data-product) of the result. The plan is in [Research_Plan.md](Research_Plan.md). The paper is submitted separately and is not kept in this repository.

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
| `product/` | Minimo, the data product, described below |
| `Dockerfile`, `vercel.json` | Its container and deployment settings |

## Handoff note for the data product

- **Chosen d:** 60, the smallest tested value within 0.02 macro-F1 of the baseline in grouped cross-validation.
- **Input:** the 561 features in the original column order, unscaled. There is no scaler in the pipeline.
- **Output:** activity codes 1 to 6 (walking, upstairs, downstairs, sitting, standing, laying).
- **Limits:** 30 volunteers aged 19 to 48, phone at the waist, scripted activities. Scores per test person run from 0.82 to 0.98.
  The projection saves storage and transmission, not computation.
- Load the model with the Scikit-Learn version in `requirements.txt`. Only load joblib files you trust.

## Minimo, the data product

A web demo of the research result, following [Product_Plan.md](Product_Plan.md). The visitor's browser plays the phone:
it compresses 561 features to 60 values and sends only those to the prediction API.

**Verdict: no-go for launch today.** Three of five targets are met. The loss on unseen people was 0.0204 against a limit of 0.02,
and the net value is −$943 a month with cautious inputs. The second figure depends on a placeholder: the cost of a wrong prediction.
See [business-case.md](product/business-case.md) and [model-card.md](product/model-card.md).

```bash
pip install -r product/requirements.txt
python -m uvicorn product.api:app --port 8000     # then open http://localhost:8000
```

| Page | Contents |
|---|---|
| `/` | Animated introduction |
| `/demo` | Replay of the nine test volunteers, and upload of your own CSV |
| `/dashboard` | Accuracy and cost for each number of values, with a calculator |
| `/business-case`, `/model-card` | The two one-page documents |
| `/docs` | API reference for `POST /predict`, `POST /predict/batch` and `GET /health` |

The generated files are committed, so the server needs neither the data set nor Scikit-Learn. To rebuild and check them,
use the research environment (`requirements.txt`, plus the packages above, `pytest` and `httpx`):

```bash
python -m product.export            # encoder, classifier, replay data and site figures
python -m product.measure_latency   # 1,000 local requests; run export again afterwards
python -m pytest product/tests      # API, model parity, and every figure typed on the pages
```

One change from the plan: the pages are plain HTML served by `product/api.py`, and replace the Streamlit `dashboard.py`.
Everything then runs in one container.

### Deploy on Vercel

Vercel builds the root `Dockerfile` because `vercel.json` selects the `container` framework. This feature is in beta.
The image has not been built yet, because Docker was not available on the development machine, so treat the first deployment as a test.

1. Install the command-line tool with `npm install -g vercel` and sign in with `vercel login`.
2. From the repository root run `vercel` for a preview. Accept the detected settings.
3. Open the preview and check `/health`, `/demo` and `/dashboard`.
4. Run `vercel --prod` to publish.

The container listens on port 80, or on `PORT` if you set it in the project settings. The first visit after a quiet period may be slow.
With Docker, test it locally first: `docker build -t minimo .` and `docker run -p 8000:80 minimo`.

### Five-minute demo

| Time | Show | Say |
|---|---|---|
| 0:00 | Home, scrolling slowly | A phone describes movement with 561 numbers. We keep 60. |
| 1:00 | `/demo`, volunteer 24, Play | Compression happens in this browser. Only 60 values leave it. |
| 2:00 | `/demo`, volunteer 10, Next mistake | This is our weakest person, at 0.823. The confidence score helps show when to doubt an answer. |
| 3:00 | `/dashboard`, slider to 100 and back | More values cost more to store and make fewer mistakes. |
| 3:45 | Calculator, change the cost of a wrong window | This one number decides whether the product pays. We need customers to tell us what it is. |
| 4:30 | `/business-case` | Our own rule says no-go today, and here is what would change that. |

Open every page once beforehand so the container is awake, and keep a local copy running as a backup.

Data: Reyes-Ortiz et al. (2013), [doi.org/10.24432/C54S4K](https://doi.org/10.24432/C54S4K), CC BY 4.0.
