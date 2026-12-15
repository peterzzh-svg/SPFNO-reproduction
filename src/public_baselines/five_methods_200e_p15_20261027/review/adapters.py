"""Minimal interface adapters; not complete experiment trainers.

Author architectures remain in downloaded repositories. These builders address
verified hard-coded output and Keras interface issues without importing notebooks.
"""
import numpy as np






def aggregate_record_probabilities(prob, record_ids, model_classes, all_classes):
    """Align class columns before mean aggregation; never average class IDs."""
    prob, record_ids = np.asarray(prob), np.asarray(record_ids)
    model_classes, all_classes = list(model_classes), list(all_classes)
    if prob.shape != (len(record_ids), len(model_classes)):
        raise ValueError('Class/row dimensions disagree')
    if set(model_classes) != set(all_classes) or len(set(model_classes)) != len(all_classes):
        raise ValueError('Complete and unique class coverage required')
    if not np.isfinite(prob).all() or (prob < 0).any() or not np.allclose(prob.sum(1), 1):
        raise ValueError('Expected finite normalized probabilities')
    aligned = prob[:, [model_classes.index(c) for c in all_classes]]
    ids = list(dict.fromkeys(record_ids.tolist()))
    return np.asarray(ids), np.stack([aligned[record_ids == r].mean(0) for r in ids])


def aggregate_record_scores(scores, record_ids, model_classes, all_classes):
    """For multiclass Ridge decision_function; scores are NOT probabilities."""
    scores, record_ids = np.asarray(scores), np.asarray(record_ids)
    model_classes, all_classes = list(model_classes), list(all_classes)
    if scores.shape != (len(record_ids), len(model_classes)) or not np.isfinite(scores).all():
        raise ValueError('Expected finite multiclass decision scores')
    if set(model_classes) != set(all_classes) or len(set(model_classes)) != len(all_classes):
        raise ValueError('Complete and unique class coverage required')
    aligned = scores[:, [model_classes.index(c) for c in all_classes]]
    ids = list(dict.fromkeys(record_ids.tolist()))
    return np.asarray(ids), np.stack([aligned[record_ids == r].mean(0) for r in ids])






