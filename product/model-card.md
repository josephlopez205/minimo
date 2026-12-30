# Model card

**Minimo 1.0.** Principal component analysis with 60 components, then logistic regression. Trained on 7,352 windows from 21 volunteers. It returns one of six activities with a confidence score.

## Use

**Intended:** demonstrating compressed activity recognition on recorded windows from this data set.

**Not for:** medical or safety decisions, fall detection, monitoring individuals at work, or live data from a phone. New data would need the same 561 features with the same scaling, and we have not tested that.

## Results on nine people the model had never seen

| | 60 values | All 561 features |
|---|---|---|
| Macro-F1 | 0.940 | 0.961 |
| 95% interval, resampling volunteers | 0.904 to 0.966 | 0.930 to 0.984 |
| Accuracy | 0.942 | 0.961 |

{{volunteers}}

The model is weakest on volunteers 10 and 9, and compression lowers the score of all nine. In cross-validation, one training volunteer reached only 0.606. The most common mistake is sitting taken for standing. Compression mostly adds confusion between walking and stairs.

## Confidence

The model is slightly overconfident. On held-out training volunteers it states 94.4% on average and is right 92.0% of the time. Treat a score below 80% as uncertain.

## Data and limits

- **Source:** [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), Reyes-Ortiz et al., 2013, CC BY 4.0. The demo replays its test volunteers.
- **People:** 30 volunteers aged 19 to 48, in a laboratory, with a phone at the waist. We make no claim about other ages, bodies, health conditions or phone positions.
- **Evidence:** nine test volunteers give a rough picture of how much people differ.
- **Workload:** the phone still computes all 561 features. Only storage and transfer shrink.

## Privacy

Motion data is personal, even when compressed. Before real use, plan for consent, a retention limit, deletion on request and a legal review. This demo does not store the values it receives, and uploaded files stay in the visitor's browser. The hosting provider may keep ordinary access logs.

## Upkeep

Track the mix of activities and the confidence scores after launch. A shift in either suggests that new people or phones differ from the training data. Retrain on newly labeled windows and give each model a new version number. The API rejects unknown versions.
