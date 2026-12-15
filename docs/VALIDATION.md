# Release validation

- Recomputed all 426 paper-relevant archived prediction files.
- Matched all 136 classification mean/SD cells at the paper precision.
- Recomputed the 3 deployment latency mean/SD cells from their original timing samples.
- Executed all 36 original main-method checkpoints on their complete test sets: 19,729 task-record decisions, zero changed labels.
- Executed a fresh one-epoch Cranfield SP-FNO training run with explicitly labelled recovered L1 vectors. This is a smoke test, not a reported paper result.
- Executed the ESPset RF baseline smoke path with the locked inputs and partition.
- Generated the two numerical scientific figures from the supplied data.
- Reconstructed the three representation metrics for all 72 full/mixed L1 frozen models; all matched their retained analysis values.

These checks do not establish exact recovery of the missing embedding API arrays, nor certify full retraining of all external baselines. See the README limitations.
