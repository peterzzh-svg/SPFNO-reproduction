# Baseline implementations

The source workers are retained under `src/public_baselines`. The experiment manifest includes only the methods reported in the paper:

- Cranfield: RAVEN, HC2, InceptionTime, HydraMR, MantisV2.
- ESPset: HydraMR, RF, DeepFusion, MantisV2.
- ZeMA: PEECOM, CatBoost, LightGBM, GCAEC, MantisV2.

`MantisHead` is the archival identifier for the paper's MantisV2 comparison. Model names are not silently remapped to a different algorithm.

RF, PEECOM, tree methods and the local neural architectures use the retained workers and their source data views. HC2, InceptionTime and Mantis require their public Python implementations. HydraMR additionally imports the authors' `hydra.py` and `multirocket` implementation. These dependencies are not replaced by a new implementation.

The historical Mantis downloader records the `paris-noah/MantisV2` model revision in `fetch_weights.py`. The shared pretrained backbone was absent from the retained archive. Use the recorded revision and verify the upstream artifact before rerunning. Third-party licenses remain with their respective authors; installing a package does not relicense its source.

Training paths are relocated into an isolated `baseline_runtime` under the output directory. Clean data and locked partitions are linked or copied there. Source and split hashes are checked before use. The original datasets remain available from the dataset creators cited by the manuscript.
