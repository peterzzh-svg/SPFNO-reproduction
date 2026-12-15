"""Minimal interface adapters; not complete experiment trainers.

Author architectures remain in downloaded repositories. These builders address
verified hard-coded output and Keras interface issues without importing notebooks.
"""
import numpy as np


def cnnkh_input(x):
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != (1000, 14):
        raise ValueError('Expected [N,1000,14] physical-channel view')
    return np.transpose(x, (0, 2, 1))[..., None]


def endpoint_mae(pred, target):
    """NTC arrays. Reject silent single-channel broadcasting."""
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError('Reconstruction and target must have identical NTC shape')
    return np.abs(pred[:, -1] - target[:, -1]).mean(axis=-1)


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


def build_gcaec(n_classes, seed=11):
    """ZeMA author pump architecture, dynamic classes and 14-channel decoder.

    Keras GroupNormalization(-1) matches TFA InstanceNormalization on NTC:
    per-sample/per-channel moments over time, epsilon=1e-3, affine per channel.
    No BatchNorm/LayerNorm substitution. Zero-weight argmax output is omitted.
    """
    import tensorflow as tf
    k, L = tf.keras, tf.keras.layers
    k.utils.set_random_seed(seed)
    if n_classes not in (3, 4):
        raise ValueError('ZeMA component targets require 3 or 4 classes')
    inputs = k.Input((1000, 14))
    def block(x, length, channels, name):
        # Keep the author's nested block and temporal Dense projection.
        i = k.Input(tuple(x.shape[1:]))
        act = L.Conv1D(channels, 3, padding='same')(i)
        gate = L.Conv1D(channels, 3, activation='sigmoid', padding='same')(i)
        z = L.GroupNormalization(groups=-1, axis=-1, epsilon=1e-3)(L.PReLU()(act))
        z = L.Multiply()([z, gate])
        z = L.Permute((2, 1))(z)
        z = L.Dense(length)(z)
        z = L.Permute((2, 1))(z)
        return k.Model(i, z, name=name)(x)
    z = inputs
    for j, length in enumerate((100, 50, 25, 10)):
        z = block(z, length, 16, f'encoder_{j}')
    embedding = L.Dense(2, name='emb')(L.Flatten()(z))
    classification = L.Dense(n_classes, activation='softmax', name='classification')(embedding)
    for j, length in enumerate((25, 50, 100)):
        z = block(z, length, 16, f'decoder_{j}')
    reconstruction = block(z, 1000, 14, 'decoder_output')
    return k.Model(inputs, [reconstruction, classification])


def build_cnnkh(n_classes, seed=11):
    import tensorflow as tf
    k, L = tf.keras, tf.keras.layers
    if n_classes not in (3, 4):
        raise ValueError('ZeMA component targets require 3 or 4 classes')
    k.utils.set_random_seed(seed)
    i = k.Input((14, 1000, 1))
    z = i
    for f, w, s in ((64, 5, 1), (32, 5, 5), (64, 5, 5), (32, 2, 2), (32, 2, 2)):
        z = L.Conv2D(f, (1, w), strides=(1, s), padding='same')(z)
        z = L.ReLU()(L.BatchNormalization()(z))
    z = L.Dense(512, activation='relu')(L.Flatten()(z))
    z = L.Dense(n_classes, activation='relu')(z)
    return k.Model(i, L.Dense(n_classes, activation='softmax')(z))


def build_convae(seed=11):
    import tensorflow as tf
    k, L = tf.keras, tf.keras.layers
    k.utils.set_random_seed(seed)
    return k.Sequential([
        L.Input((64, 8)),
        L.Conv1D(32, 7, strides=2, padding='same', activation='relu'),
        L.Dropout(.2),
        L.Conv1D(16, 7, strides=2, padding='same', activation='relu'),
        L.Conv1DTranspose(16, 7, strides=2, padding='same', activation='relu'),
        L.Dropout(.2),
        L.Conv1DTranspose(32, 7, strides=2, padding='same', activation='relu'),
        L.Conv1DTranspose(8, 7, padding='same'),
    ])
