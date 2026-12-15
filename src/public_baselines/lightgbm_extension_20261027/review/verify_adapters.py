"""Small CPU shape/gradient checks, not model training or accuracy evaluation."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
import json
from pathlib import Path
import numpy as np
from adapters import (cnnkh_input, endpoint_mae, aggregate_record_probabilities,
                      aggregate_record_scores, build_gcaec, build_cnnkh, build_convae)

results = {'scope': 'CPU synthetic shape/gradient checks; no epochs, no accuracy claims', 'checks': {}}
c = results['checks']
rng = np.random.default_rng(11)
x = rng.normal(size=(2,1000,14)).astype('float32')
assert cnnkh_input(x).shape == (2,14,1000,1)
try:
    endpoint_mae(np.zeros((2,64,1)), np.zeros((2,64,8)))
except ValueError:
    c['broadcast_rejected'] = True
else:
    raise AssertionError('Broadcast accepted')
ids, p = aggregate_record_probabilities(np.array([[.7,.3],[.5,.5],[.1,.9]]),
                                        [7,7,8], [4,0], [0,4])
assert ids.tolist() == [7,8] and np.allclose(p, [[.4,.6],[.9,.1]])
c['record_probability_class_alignment'] = True
ids, s = aggregate_record_scores(np.array([[2.,-1.,4.],[0.,1.,2.]]), [1,1], [4,0,2], [0,2,4])
assert ids.tolist() == [1] and np.allclose(s, [[0.,3.,1.]])
c['record_ridge_score_alignment'] = True

import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
results['tensorflow_version'] = tf.__version__
# Check exact TFA InstanceNormalization formula for the NTC case.
g = tf.keras.layers.GroupNormalization(groups=-1, axis=-1, epsilon=1e-3)
z = tf.constant(rng.normal(size=(2,17,4)).astype('float32'))
mean, var = tf.nn.moments(z, axes=[1], keepdims=True)
assert np.allclose(g(z), (z-mean)/tf.sqrt(var+1e-3), atol=1e-5)
c['instance_norm_formula'] = True
for k in (3,4):
    model = build_gcaec(k)
    with tf.GradientTape() as tape:
        recon, prob = model(x, training=True)
        loss = tf.reduce_mean((recon-x)**2) + tf.reduce_mean(-tf.math.log(prob[:,0]+1e-8))
    grads = tape.gradient(loss, model.trainable_variables)
    assert recon.shape == x.shape and prob.shape == (2,k)
    assert all(v is not None and bool(tf.reduce_all(tf.math.is_finite(v))) for v in grads)
    c[f'gcaec_{k}_shape_and_gradients'] = True
    tf.keras.backend.clear_session()
    model = build_cnnkh(k)
    with tf.GradientTape() as tape:
        prob = model(cnnkh_input(x), training=True)
        loss = tf.reduce_mean(-tf.math.log(prob[:,0]+1e-8))
    grads = tape.gradient(loss, model.trainable_variables)
    assert prob.shape == (2,k) and all(v is not None for v in grads)
    assert all(bool(tf.reduce_all(tf.math.is_finite(v))) for v in grads)
    c[f'cnnkh_{k}_shape_and_gradients'] = True
    tf.keras.backend.clear_session()
model = build_convae()
target = tf.constant(rng.normal(size=(2,64,8)).astype('float32'))
with tf.GradientTape() as tape:
    pred = model(target, training=True)
    loss = tf.reduce_mean((pred-target)**2)
grads = tape.gradient(loss, model.trainable_variables)
assert pred.shape == target.shape and all(v is not None for v in grads)
c['convae_8channel_shape_and_gradients'] = True

import torch
from types import SimpleNamespace
from moment_adapter import FrozenMomentLinearHead
torch.set_num_threads(2)
class MockBackbone(torch.nn.Module):
    patch_len = 8
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8,16)
        self.drop = torch.nn.Dropout(.5)
    def embed(self, x_enc, input_mask, reduction):
        assert reduction == 'none' and not self.training
        return SimpleNamespace(embeddings=self.drop(self.proj(x_enc.unfold(-1,8,8))))
    def normalizer(self, x, mode):
        assert mode == 'denorm'
        return x*2+3
model = FrozenMomentLinearHead(MockBackbone(),16).train()
tx = torch.zeros(2,8,512)
mask = torch.zeros(2,512); mask[:,-64:] = 1
pred = model(tx,mask)
assert pred.shape == (2,64,8)
pred.square().mean().backward()
assert model.head.weight.grad is not None
assert all(v.grad is None for v in model.backbone.parameters()) and not model.backbone.training
c['moment_mock_api_freeze_mask_head_gradients'] = True
results['moment_actual_checkpoint_forward'] = 'NOT VERIFIED; test uses API mock only'
results['status'] = 'PASS'
out = Path(__file__).with_name('ADAPTER_VALIDATION.json')
out.write_text(json.dumps(results,indent=2),encoding='utf8')
print(json.dumps(results,indent=2))
