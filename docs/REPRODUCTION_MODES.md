# Reproduction modes

`paper`/`metrics`: exact numerical verification from retained prediction/timing records. No optimization or model execution is implied.

`inference`: execution of original SP-FNO weights with the documented recovered L1 bank, followed by a record-level label comparison. Supported for all 36 main runs.

`train`: new optimization using the retained training algorithm and fixed train/validation/test partition. L1 recovered banks are labelled as recovered. Missing Names/L2/L3 caches are required explicitly rather than fabricated.

`baseline`: method-specific retained training worker. Third-party packages and the applicable pretrained model may be needed. A passing RF smoke check does not certify every external baseline environment.

`analyses`: recompute class-balanced same-class alignment, centered label CKA and validation-to-test class-centroid gaps from frozen features. Labels are used only after models are frozen.

`latency`: new CUDA measurements with no online text API or training in the timed path. Acquisition, disk I/O and signal preprocessing are excluded. Results are hardware dependent.

Historical results and weights live only in the separately downloaded assets. An unavailable input raises an explicit error. No missing result is filled with a paper number.
