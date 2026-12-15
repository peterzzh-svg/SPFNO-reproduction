# SP-FNO reproducibility code

Code for **SP-FNO: Semantic Prototype Alignment with a Fourier Neural Operator-based Encoder for Cross-domain Fault Diagnosis of Motor-driven Industrial Equipment**.

SP-FNO denotes the complete diagnosis framework. FNO denotes its signal encoder.
This code repository contains implementation, configurations and instructions.
Weights, numerical predictions and experimental outputs are distributed separately.

## Assets

The Baidu download URL and extraction code are recorded in `configs/assets.json`.
The author has not uploaded the prepared asset folder yet; a null URL means **pending upload**, not a working download link.
Download the complete `SPFNO_assets` folder without changing its directory tree.
Pass its local location with `--assets-dir`, or set `SPFNO_ASSETS_DIR`.

The asset manifest records relative paths, file sizes and SHA-256 hashes.
It covers 426 paper-relevant runs, the retained checkpoints, the fixed partitions,
prepared numerical inputs, recorded predictions and the numerical figure inputs.
Unused historical experiments are not included in the run configuration.

## Environment

Python 3.11 is recommended. Install the lightweight reporting environment first:

```bash
python -m pip install -r requirements.txt
```

For model inference and training, also install PyTorch appropriate for your hardware.
The original deployment benchmark recorded PyTorch 2.11.0+cu128, CUDA 12.8,
FP32/complex64, with TF32 disabled. Numerical reports do not require a GPU.
Baseline dependencies are listed separately in `requirements-baselines.txt`.
The retained baseline source may also require the upstream implementations listed
in `docs/BASELINES.md`; an unavailable dependency is an error, never a reason to substitute scores.

## One-command numerical reproduction

```bash
python reproduce.py --all --assets-dir /path/to/SPFNO_assets --out outputs/paper
```

This command **recomputes metrics from recorded predictions**, reconstructs the
reported deployment statistics from the original timing samples, and rebuilds
the numerical prototype/representation figures. It does not retrain a network.
It checks all 136 classification mean/SD table cells (272 numbers) against the
paper, using the sample standard deviation over seeds 11, 22 and 33.
ZeMA overall values average its four tasks within each seed before summarizing seeds.
Figure reproduction preserves the numerical inputs; the submitted artwork is not overwritten.

## Execute the original main checkpoints

```bash
python reproduce.py --mode inference --all --method CLIP_L1_domain_symmetric --device cuda --assets-dir /path/to/SPFNO_assets --out outputs/inference
```

This loads and executes all 36 main checkpoints. It checks predicted labels
against the original record-level predictions. Cranfield averages the five cycle
softmax probabilities before choosing a label. ZeMA has four independently trained tasks.
Use `--device cpu` when CUDA is unavailable; this can be slow.
For a quick correctness check, add `--protocol strict --seed 11 --limit 8`.
Limited checks are explicitly marked and must not be reported as full test scores.

## Start a new training run

```bash
python reproduce.py --mode train --dataset Cranfield --method CLIP_L1_domain_symmetric --protocol mixed --seed 11 --device cuda --assets-dir /path/to/SPFNO_assets --out outputs/new_runs
```

Defaults are batch 32, learning rate 0.001, at most 200 epochs, patience 15,
temperature 0.07 and symmetric multi-positive contrastive learning.
For a training smoke check only, use `--epochs 1 --patience 1`.
`--method FNO` trains the classification ablation; `--method CE_L1_domain`
trains its semantic-auxiliary variant; `--method CLIP_L1_domain_mixed` uses the
mixed-candidate objective alone. Names/L2/L3 training code is retained, but those
historical numerical text caches were not recovered; supply a verified `--cache`.
No test scores are used to select epochs. Fresh training writes new output directories.

### Text-vector provenance

The original numerical embedding API response files were not recovered.
The supplied L1 vectors are **forensically recovered normalized directions** from
archived validation-score equations. They are not original API responses and are
never labelled as such. The full main-checkpoint inference test reproduced all
19,729 task-record decisions across 36 runs with zero changed labels.
That inference check does not establish bitwise identity of the missing API arrays.
New training with the recovered directions is executable, but is not claimed to
recover the exact historical optimization trajectory or scores.
Class descriptions, their levels and class mappings are retained in `src/new/definitions`.

## Baselines and representation diagnostics

```bash
python reproduce.py --mode baseline --dataset ESPset --method RF --protocol mixed --seed 11 --smoke --assets-dir /path/to/SPFNO_assets
python reproduce.py --mode analyses --method CLIP_L1_domain_symmetric --device cuda --assets-dir /path/to/SPFNO_assets --out outputs/analyses
python reproduce.py --mode latency --device cuda --assets-dir /path/to/SPFNO_assets --out outputs/new_latency
```

Baseline mode calls the retained method-specific training workers in isolated processes.
Remove `--smoke` for the configured full training. It uses the locked source data
and train-only transformations rather than randomly splitting the prepared arrays.
`analyses` reconstructs the representation metrics from frozen model features.
`latency` performs new measurements, including input/output transfer and record
aggregation; the result depends on hardware, power and runtime conditions.
It never substitutes the paper's recorded timing numbers for new measurements.

## Verification and limitations

```bash
python reproduce.py --mode doctor --full-hash --assets-dir /path/to/SPFNO_assets
```

Verified locally: the 426 recorded-run metrics; all 136 classification mean/SD cells;
the three latency mean/SD cells; all 36 main-checkpoint test inferences; one-epoch
main-method training; and the ESPset RF baseline smoke path.
Full 200-epoch retraining of every baseline/ablation was not rerun for this release.
The shared frozen Mantis backbone was missing from the retained archive. Its
recorded outputs and classification-head weights are included. Retrieve the
upstream backbone at the recorded revision before attempting fresh Mantis runs.

See `docs/REPRODUCTION_MODES.md` for the evidence boundaries, and
`configs/source_provenance.json` for archived versus portable source hashes.
Source changes relocate old server paths and explicitly recognize recovered
prototype provenance; the FNO computation and experimental hyperparameters are retained.
