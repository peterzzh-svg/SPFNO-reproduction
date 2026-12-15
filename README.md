# SP-FNO reproducibility code

Code for **SP-FNO: Semantic Prototype Alignment with a Fourier Neural Operator-based Encoder for Cross-domain Fault Diagnosis of Motor-driven Industrial Equipment**.

SP-FNO denotes the complete diagnosis framework; FNO denotes its signal encoder. This repository contains the paper's implementation, experiment configurations and reproduction instructions. Data, checkpoints and numerical outputs are distributed separately.

## Quick start

Use Python 3.11. Download all five asset ZIPs and extract each into the same parent directory, merging the `SPFNO_assets` folder. Its download location is recorded in `configs/assets.json`. A null URL means the asset upload is pending; it is not a usable download link.

```shell
python run_reproduction.py --assets-dir "/path/to/SPFNO_assets" --out outputs/paper --full-hash
```

The launcher creates `.venv-reproduce`, installs the pinned reporting dependencies and runs the numerical reproduction. Subsequent calls reuse that environment. The first installation requires access to PyPI. Once dependencies and assets are present, the reporting command runs offline on CPU without PyTorch, a GPU or an embedding API key. Output is written outside the asset directory.

This command recomputes metrics from all 426 retained prediction files, checks the 136 classification mean/SD table cells, reconstructs the three latency mean/SD cells from original timing samples, and rebuilds the numerical plots for Figures 5 and 6. It checks asset hashes with `--full-hash`. It does not train a network or remeasure the paper's hardware latency.

If the reporting dependencies are already installed:

```shell
python reproduce.py --all --assets-dir "/path/to/SPFNO_assets" --out outputs/paper --full-hash
```

## Checkpoints and new training

Install PyTorch for your hardware following https://pytorch.org/get-started/locally/ , then install `requirements-models.txt`. The verified CUDA runtime used PyTorch 2.11.0+cu128. Model calculations retain the paper's FP32/complex64 settings and disable TF32.

```shell
python -m pip install -r requirements-models.txt
python reproduce.py --mode inference --method CLIP_L1_domain_symmetric --all --device cuda --assets-dir "/path/to/SPFNO_assets" --out outputs/inference
python reproduce.py --mode train --dataset Cranfield --method CLIP_L1_domain_symmetric --protocol mixed --seed 11 --device cuda --assets-dir "/path/to/SPFNO_assets" --out outputs/new_runs
```

Inference executes all 36 main checkpoints and checks labels against their retained test predictions. Cranfield averages the five cycle probabilities before choosing a record label. `--device cpu` is supported, with a longer runtime. `--limit 8` explicitly produces a limited correctness check rather than a full test result.

Training creates new outputs, using the fixed prepared arrays and their recorded seed. Defaults are batch 32, learning rate 0.001, at most 200 epochs and patience 15. `--epochs 1 --patience 1` is a training smoke check. `--method FNO` selects the classifier ablation; `CE_L1_domain` selects its semantic auxiliary variant; `CLIP_L1_domain_mixed` selects the mixed-candidate objective. No test score selects an epoch.

## Baselines and diagnostics

See [baseline setup](docs/BASELINES.md) before installing the optional `requirements-baselines.txt`. These dependencies are not needed for the reporting command.

```shell
python reproduce.py --mode baseline --dataset ESPset --method RF --protocol mixed --seed 11 --smoke --assets-dir "/path/to/SPFNO_assets" --out outputs/rf_check
python reproduce.py --mode analyses --method CLIP_L1_domain_symmetric --device cuda --assets-dir "/path/to/SPFNO_assets" --out outputs/analyses
python reproduce.py --mode latency --method CLIP_L1_domain_symmetric --protocol strict --seed 11 --device cuda --assets-dir "/path/to/SPFNO_assets" --out outputs/new_latency
```

Remove `--smoke` to use a baseline's configured full training. Analysis mode reconstructs representation metrics from frozen checkpoints. Latency mode performs new measurements; its results depend on hardware and runtime conditions. See [reproduction modes](docs/REPRODUCTION_MODES.md) and [validation](docs/VALIDATION.md).

## Scope and provenance

Only Cranfield, ESPset and the four ZeMA diagnosis tasks, mixed/strict protocols and seeds 11/22/33 are exposed by the experiment manifest. All retained model files are referenced by these 426 experiments. Source hashes are recorded in `configs/source_provenance.json`.

The original numerical embedding API response files were not recovered. The supplied L1 vectors are explicitly labelled **forensically recovered normalized directions**, not original API responses. Class descriptions and tier metadata are in `src/new/definitions`. Checkpoint correctness does not establish bitwise recovery of the missing API arrays. Fresh training with recovered directions is executable but is not guaranteed to recreate the historical optimization trajectory.

Names/L2/L3 historical numerical text caches are unavailable; provide a verified `--cache` for new training with those descriptions. The shared frozen Mantis backbone was missing from the retained archive. Classification-head weights and original outputs are included; retrieve the recorded upstream backbone revision before fresh Mantis runs. Missing assets or dependencies raise errors; archived scores are never substituted for an attempted training run.

Dataset references: Cranfield https://doi.org/10.17862/cranfield.rd.5097649 ; ESPset v3 https://doi.org/10.17632/m268jsw339.3 ; ZeMA https://doi.org/10.24432/C5CW21 .
