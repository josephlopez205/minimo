# Data product plan: Compressed Activity Recognition

**Team:** _names_  |  **Start:** after step 8 of `plan-research.md`  |  **Length:** 2 weeks
**Stage:** working demo with a business case, not a production release

## 1. Product in one sentence

A service that shrinks 561 motion features to a few values on the phone, sends only those, and returns the person's activity with a confidence score.

## 2. Customer and problem

| | |
|---|---|
| **Customer** | A company that makes a fitness or workplace-wellness app |
| **Buyer** | Head of product or engineering, who owns data costs |
| **User** | The app's developers, who call the service |
| **Problem** | Sending and storing every feature for every user is expensive |
| **Promise** | Much less data for a small, known loss in accuracy |

**Decision the product supports:** how many dimensions should the company keep, given its budget and the accuracy it needs?

**Assumption to test first:** the customer needs the compressed features on its servers, for example to retrain or build new models. If it needs only the activity label, running the whole model on the phone and sending the label is cheaper, and this product is the wrong choice.

## 3. How it works

```text
PHONE                                      SERVER
561 features -> encoder (scale, reduce) -> d values -> classifier -> activity + confidence
                                              |
                                              +-> storage for retraining
```

The research pipeline is split into two files: an **encoder** for the phone and a **classifier** for the server. In the demo, both run on one computer.

## 4. Scope

**Must have**

1. **Encoder and classifier** with a version number and the chosen *d*
2. **Prediction API**
3. **Dashboard** showing accuracy, data size and cost as *d* changes
4. **Business case,** one page
5. **Model card,** one page

**Out of scope:** a phone app, live sensor capture, user accounts, fall detection, and any medical or safety use.

## 5. Specifications

### API

`POST /predict`

```json
{"model_version": "1.0", "values": [0.12, -0.48]}
```

`values` must hold exactly *d* numbers; the example is shortened.

```json
{"activity": "WALKING", "confidence": 0.93, "model_version": "1.0"}
```

- Reject a wrong length, missing values or an unknown version with a clear error.
- `GET /health` returns the model version and *d*.

### Dashboard

| Element | Source |
|---|---|
| Slider for *d*, tested values only | `results/cv_results.csv` |
| Macro-F1 with spread across folds | `results/cv_results.csv` |
| Data per user and estimated monthly cost | Formula in section 6 |
| Replay of recorded test windows: true and predicted activity | Test set and final model |
| Final test score, including each volunteer | `results/final_metrics.json` |

The slider uses **cross-validation** results. Test results appear only for the final model, so nobody can tune on the test set.

**Suggested tools:** Scikit-Learn, FastAPI, Streamlit, pytest.

## 6. Business case

**Data volume.** A new window starts every 1.28 seconds, so a full day gives 67,500 windows. Each value takes 4 bytes.

| Per user | 561 features | *d* = 50 (example only) |
|---|---|---|
| Per window | 2,244 bytes | 200 bytes |
| Per 24-hour day | 151.5 MB | 13.5 MB |
| Per 30-day month | 4.54 GB | 0.41 GB |

These figures are an upper limit: they assume 24-hour recording, and exclude message overhead and general file compression. Replace 50 with the *d* found in the research, and 24 hours with realistic wear time.

```text
monthly saving = users x GB saved per user x (transfer price + storage price x months kept)
net value      = monthly saving - running cost - cost of extra wrong predictions
```

Prices, user numbers and error cost are inputs on the dashboard. Take prices from a current provider page and record the date. Check whether incoming data is charged at all; if not, the saving comes from storage and users' mobile data.

**Compare against three alternatives**

1. Send all 561 features.
2. Send only the activity label from the phone.
3. Send all features with ordinary file compression.

## 7. Go or no-go targets

These are starting proposals. Agree on them **before** seeing the final test results.

| Measure | Target |
|---|---|
| Macro-F1 loss against 561 features | At most 0.02 |
| Lowest macro-F1 for any test volunteer | At least 0.80 |
| Reduction in data sent | At least 80% |
| API response time, 95th percentile, local | Under 100 ms |
| Net value under cautious assumptions | Above zero |

**Go:** every target is met. **Revise:** one is missed and there is a clear fix. **No-go:** otherwise, or if the assumption in section 2 fails. A well-argued no-go is a good outcome.

## 8. Work plan

| Step | Days | Work | Done when |
|---|---|---|---|
| 1 | 1 | Confirm customer, assumption and targets | Sections 2 and 7 agreed in writing |
| 2 | 2–3 | Split and package encoder and classifier | Split version gives the same predictions as the research pipeline |
| 3 | 4–5 | Build and test the API | Valid and invalid requests behave as specified |
| 4 | 6–7 | Build the dashboard | A non-technical person can find a suitable *d* unaided |
| 5 | 8 | Write business case and model card | Every number traces to a result file or a cited price |
| 6 | 9 | Test with two or three classmates as customers | Top problems fixed |
| 7 | 10 | Rehearse and present | Five-minute demo runs from a clean start |

If the four-week class deadline is fixed, do steps 1 to 4 during weeks 3 and 4 with a placeholder model, then swap in the final one.

## 9. Files

```text
product/
├── encoder.joblib
├── classifier.joblib
├── api.py
├── dashboard.py
├── tests/
├── business-case.md
└── model-card.md
```

## 10. Risks and limits

| Risk | Response |
|---|---|
| **New phone data may not fit the model.** The dataset's features are already scaled, and new data would need the same feature code and scaling values | Demo with recorded windows only; list a new data pilot as the next step |
| **Narrow sample.** Volunteers were 19 to 48 and wore the phone at the waist | State this in the model card; make no claims about other ages or phone positions |
| **Average hides poor results for some people** | Show scores per volunteer; keep the 0.80 minimum |
| **Confidence scores may mislead** | Check calibration with cross-validated predictions |
| **Phone work is not reduced.** All 561 features are still computed there | Claim savings on transfer and storage only |
| **Motion data is personal,** even when compressed | Plan for consent, a retention limit and deletion on request; get legal review before real use |
| **Performance drifts after launch** | Track activity mix and confidence; retrain on newly labeled data |

## 11. Finished when

- [ ] API and dashboard start with the commands in the README
- [ ] Tests pass, including the match with the research pipeline
- [ ] Business case compares all three alternatives
- [ ] Model card states intended use, limits and scores per volunteer
- [ ] A clear go, revise or no-go recommendation is presented