# Reproduction modes

| Mode | Inputs and computation | Evidence boundary |
|---|---|---|
| paper (default) | 426 retained prediction files, timing samples and numerical figure inputs | Recomputed reports; no network training or new timing claim |
| metrics | Selected retained record-level predictions | Recomputed classification metrics |
| inference | Original main checkpoints and recovered L1 directions | Actual model execution; all main labels checked against archive |
| train | Fixed prepared arrays and verified text cache | New training, new outputs; not the historical trajectory |
| baseline | Native source views, fixed partitions and method-specific dependencies | New method-specific baseline training |
| analyses | Frozen full/mixed L1 checkpoints and fixed validation/test arrays | Reconstructed representation metrics |
| latency | Main strict seed11 checkpoints and CUDA | New hardware-dependent timings |
| doctor | Manifest sizes and optional SHA-256 | File integrity, not experimental performance |
| prepare-baselines | Native views and retained partitions | Builds a relocated runtime; does not train |

Filters are dataset, target, method, protocol and seed. Invalid selections and absent required assets fail explicitly. Keep `--out` outside the read-only asset directory. Limited inference checks and baseline smoke runs are marked as such.

Sample standard deviations use three seeds, 11/22/33. ZeMA overall scores average the four task scores within each seed before calculating the mean and sample standard deviation across seeds. Cranfield averages cycle softmax probabilities within a parent record before selecting a class. Test scores never select epochs or hyperparameters.
