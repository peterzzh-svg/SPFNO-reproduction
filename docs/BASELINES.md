# Baseline setup

The manifest exposes only the paper's comparisons:

| Dataset | Methods |
|---|---|
| Cranfield | RAVEN, HC2, InceptionTime, HydraMR, MantisV2 |
| ESPset | HydraMR, RF, DeepFusion, MantisV2 |
| ZeMA | PEECOM, CatBoost, LightGBM, GCAEC, MantisV2 |

`MantisHead` is the archival identifier for the paper's frozen MantisV2 comparison. The other methods and datasets from the historical shared engineering project are excluded.

Install PyTorch for the intended CPU/CUDA hardware, then install `requirements-baselines.txt` in the model environment. Baseline training reads the fixed source data and training-only transforms through an isolated `baseline_runtime` under `--out`. Reporting alone does not need these packages.

RF, RAVEN, PEECOM, CatBoost, LightGBM, GCAEC and DeepFusion use the retained local workers. HC2 requires aeon. LightGBM calls the unmodified author factory at the hash in `AUTHOR_LOCK.json` and uses lightgbm 4.6.0.

## Cranfield InceptionTime environment

Cranfield InceptionTime uses tsai 0.4.1 and the source-validation plateau scheduler described by the manuscript. Install `requirements-inception.txt` in a separate Python 3.11 environment with a compatible PyTorch version. The [official tsai 0.4.1 package metadata](https://pypi.org/pypi/tsai/0.4.1/json) specifies `torch>=1.10,<2.8`. This environment is separate from the verified main-checkpoint runtime using PyTorch 2.11. Install the matching CPU/CUDA build from the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/); do not upgrade tsai silently to a different architecture release. The main reporting command does not install either model environment.

## HydraMR

Obtain the author implementations from https://github.com/angus924/hydra and https://github.com/ChangWeiTan/MultiRocket . Preserve their licenses. Put them under an external directory in this layout:

```text
upstream/
  angus924__hydra/code/hydra.py
  ChangWeiTan__MultiRocket/multirocket/multirocket.py
```

Pass `--upstream-dir /path/to/upstream` to `reproduce.py --mode baseline`. This changes dependency locations, not the Hydra/MultiRocket algorithms. Missing modules produce a dependency error.

## MantisV2

The shared frozen backbone was absent from the retained asset archive. Its revision and source commit are recorded in `MANTIS_UPSTREAM.json`. Retrieve the source at that commit or use a compatible installed `mantis` package. For a separate source checkout, set `SPFNO_MANTIS_SOURCE` to its `src` directory.

```shell
python src/public_baselines/five_methods_200e_p15_20261027/fetch_weights.py --destination /path/to/MantisV2
python reproduce.py --mode baseline --dataset Cranfield --method MantisHead --protocol mixed --seed 11 --device cuda --mantis-checkpoint /path/to/MantisV2 --assets-dir /path/to/SPFNO_assets --out outputs/mantis
```

The helper downloads `config.json` and `model.safetensors` from the recorded Hugging Face revision and records content hashes in `WEIGHT_LOCK.json`. It follows the official download interface: https://huggingface.co/docs/huggingface_hub/guides/download . Newly downloaded public backbone files do not establish recovery of missing historical local files. Do not describe a head-only asset archive as including the shared backbone.

All third-party licenses and attributions continue to apply. New training writes new files; it does not replace retained paper results or weights.
