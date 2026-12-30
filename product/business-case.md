# Business case

**Verdict: no-go for launch today.** Minimo meets three of its five targets. The accuracy miss has a clear next step. The value of the product depends on two things no customer has yet told us.

## The offer

A company that makes a fitness or workplace-wellness app stores motion features to train its models. Minimo compresses each window from 561 values to 60 on the phone. That is 240 bytes instead of 2,244, or 89.3% less, for a macro-F1 of 0.940 instead of 0.961 on people the model had never seen.

**The assumption to test first:** the customer needs the features on its servers, for example to retrain. No customer has confirmed this. If only the activity label is needed, Minimo is the wrong choice.

## What it is worth

Cautious starting inputs: 1,000 users, 8 hours of wear a day, data kept for 12 months.

| Per month, all users | 60 values |
|---|---:|
| Storage saved: 1.35 GB per user at $0.023 per GB-month, kept 12 months | $373 |
| Running cost: one small server | −$31 |
| Extra wrong predictions: 12.9 million windows at $0.0001 each | −$1,286 |
| **Net value** | **−$943** |

**The cost of a mistake is our placeholder, and it decides the answer.** Minimo breaks even when an extra wrong window costs $27 per million. Below that it pays. The number of extra mistakes is estimated from the cross-validated loss of 0.019. The [dashboard](/dashboard) lets you enter your own figures.

## Against the alternatives

| The phone sends | Per user, per month | Loss | Can retrain? |
|---|---|---|---|
| All 561 features | 1.51 GB | None | Yes |
| All features with gzip | 1.27 GB | None | Yes |
| **Minimo, 60 values** | **162 MB** | **0.020** | **Partly: discarded detail is gone** |
| Only the activity label | 675 kB | None | No |

Ordinary compression saves only 16%. Sending only the label is cheapest by far.

## Targets

| Measure | Target | Result | Met |
|---|---|---|---|
| Macro-F1 loss | At most 0.02 | 0.0204 | No |
| Lowest score for any test volunteer | At least 0.80 | 0.823 | Yes |
| Reduction in data sent | At least 80% | 89.3% | Yes |
| API response time, 95th percentile, local | Under 100 ms | {{p95}} ms | Yes |
| Net value, cautious inputs | Above zero | −$943 a month | No |

One miss with a clear fix would mean "revise". Two mean "no-go". The research results were already known when these targets were applied, so this is a check and not a blind test.

## What would change the verdict

Ask two or three possible customers whether they need stored features and what a wrong prediction costs them. In parallel, test 100 values on new volunteers. In cross-validation that setting lost 0.009 and cut data by 82%, and it would halve the cost of mistakes. With the same cautious inputs it still loses $290 a month, so accuracy alone does not rescue the case.

## Prices and limits

| Price | Source, checked 30 December 2026 |
|---|---|
| S3 Standard storage, $0.023 per GB-month, first 50 TB, US East | [AWS price list](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonS3/current/us-east-1/index.json), published 14 December 2026 |
| Data transfer into S3 from the internet, free | [Amazon S3 pricing](https://aws.amazon.com/s3/pricing/) |
| One t3.medium server, $0.0418 per hour for 730 hours | [Amazon EC2 T3](https://aws.amazon.com/ec2/instance-types/t3/) |

Because incoming data is free, the saving comes from storage. Users also save mobile data, which is not counted. Volumes use 4 bytes per value and a new window every 1.28 seconds. They leave out message overhead, request fees and backups. The phone still computes all 561 features, so its own workload does not fall.
