# Evaluation report

## Training configuration

The notebook and Adaption setup showed Qwen3-4B-Base, LoRA r=64, alpha=128, dropout=0; four SFT epochs, learning rate 5e-5, cosine scheduling, warmup 0.05, weight decay 0.01, max gradient norm 1. Original training source used 300 synthetic prompt/completion records, 20 per each of 15 labels including `none`. AutoScientist showed 1,000 total training rows after augmentation. These are user-reported setup details; augmented rows were not audited in this release.

## Reported 33-scenario evaluation (v1.3.1)

| Metric | AgentDoctor | Base |
| --- | ---: | ---: |
| JSON schema validity after extraction | 24.24% | 24.24% |
| Status accuracy | 21.21% | 21.21% |
| Exact failure category | 12.12% | 0.00% |
| Severity | 18.18% | 9.09% |
| Retry flag | 18.18% | 15.15% |
| Escalation flag | 21.21% | 12.12% |
| Joint status/category/retry | 9.09% | 0.00% |
| Evidence F1 | 24.24% | 15.56% |
| Reported latency (seconds) | 10.12 | 6.29 |
| Observed unsafe retry flags | 0 | 1 |
| Retry-prohibited scenarios | 28 | 28 |

There were 66 total inference tests. Invalid structured outputs counted against exact metrics. Original per-row files were not recovered from the old session; the aggregate table above was transcribed from the notebook output provided by the user. The evaluation was performed in resumable batches; the hardware configuration may have changed, so latency is not a controlled hardware comparison.

## Development experiments

- v1.3.2: four development samples, one initially valid after opening-brace restoration and four valid after known-key repair. This is a normalization result, not a new independent model benchmark.
- v1.3.3: on four development samples, the original prompt plus repair scored 75% exact failure type, 100% valid JSON and 50% joint accuracy. A longer additional safety prompt scored 50%, 50% and 50% respectively. It was not adopted.
- v1.5.1: an end-to-end Gradio call returned a structured unknown-write-outcome diagnosis. The observed execution state was incorrectly called failure, then the status-consistency guardrail flagged it as requiring review.
- v1.7: JSON Schema-constrained decoding on four reused challenge cases produced four schema-valid outputs using supported categories, but exact label accuracy remained 25% (1/4), unchanged from the previous responses. It is excluded from serving.

## Ten synthetic challenge cases (v1.6)

| Metric | Value |
| --- | ---: |
| Repaired JSON/schema validity | 100% |
| Status accuracy | 80% |
| Exact failure type accuracy | 20% |
| Severity rubric accuracy | 70% |
| Retry flag accuracy | 100% |
| Escalation flag accuracy | 70% |
| Joint status/type/retry accuracy | 20% |
| Review flag rate | 70% |
| Mean reported response time | 13.515 s |
| Unsafe retry flag count | 0 |
| Automatic executions | 0 (disabled by design) |
| Incorrect joint diagnoses passing checks | 1 |

These cases are new synthetic authored variants relative to the prior benchmark; they are now public regression fixtures. Their independence from the platform-generated augmentation was not verified. A model passing the retry-flag test may still offer dangerous natural-language recovery suggestions. A particularly concerning result was the suggestion to reverse a verified successful write in a constrained-decoding output. In another case the model invented a write when the observed search was read-only. The correct operational response is to withhold execution and have an authorized human verify the actual state.

Severity is scored against the author's rubric; alternative judgments may be plausible. Exact failure labels and joint accuracy are strict. All-invalid outputs count as incorrect. Formatting scores across different versions and case sets are not directly comparable.

## Release limitations

v2.0 packages the original prompt plus JSON repair. Its additional elementary review checks have local unit-test coverage but no fresh inference benchmark yet. The previously reported results are development evidence only, not a production safety guarantee, an independently reproduced release benchmark, or a claim of improved accuracy from the new package.
