# Release validation

The reporting environment was created independently with Python 3.11 and the exact dependencies in `requirements.txt`. All five distributed asset ZIPs were extracted into a new directory before checking the commands.

- The one-command reporting launcher completed with full SHA-256 checking: all 2,620 manifest-listed files passed (2,621 files including the manifest itself).
- Recomputed all 426 retained experiment prediction files; all 136 classification mean/SD table cells (272 values) matched the supplied paper reference. The three deployment mean/SD cells (6 values) matched the original timing summary.
- Executed all 36 original main checkpoints on complete test sets: 19,729 task-record decisions, zero changed labels.
- Completed one-epoch training checks for SP-FNO, the mixed-candidate objective, the FNO classifier and the semantic-auxiliary classifier. These are new smoke checks, not the paper's full training results.
- Executed RF, RAVEN, CatBoost, LightGBM, GCAEC and DeepFusion baseline checks. LightGBM used the unmodified author's 300-tree factory. Other smoke runs used their explicitly reduced settings.
- Rebuilt all 18 classification split protocols from the supplied source views; every index array matched the retained partitions exactly.
- The FNO encoder and semantic-loss modules have unchanged computational syntax trees, excluding comments and docstrings. All 54 retained definition files preserve the source bytes used by tier-hash checks. The author LightGBM source matches its locked SHA-256.
- Static undefined-name/import checks passed. The reporting command and one training check were also tested from the Git-exported source ZIP.

The preserved numerical core was previously checked by reconstructing all three representation metrics for the 72 full/mixed L1 frozen models; every value matched its retained analysis.

These checks do not establish bitwise recovery of missing embedding API arrays or full retraining of every baseline/ablation. The shared Mantis backbone and historical Names/L2/L3 numerical caches were absent from the retained archive. HydraMR needs author modules; HC2 needs aeon; InceptionTime needs its separate tsai 0.4.1 environment. Those optional complete training paths were not executed in this release validation. See `docs/BASELINES.md` for dependency setup and `README.md` for evidence boundaries.
