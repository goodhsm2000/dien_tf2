# import tensorflow as tf
# from tensorflow.python.ops.rnn_cell import *
# from tensorflow.python.ops.rnn_cell_impl import  _Linear
# from tensorflow import keras
# from tensorflow.python.ops import math_ops
# from tensorflow.python.ops import init_ops
# from tensorflow.python.ops import array_ops
# from tensorflow.python.ops import variable_scope as vs
# from keras import backend as K

# class QAAttGRUCell(RNNCell):
#   """Gated Recurrent Unit cell (cf. http://arxiv.org/abs/1406.1078).
#   Args:
#     num_units: int, The number of units in the GRU cell.
#     activation: Nonlinearity to use.  Default: `tanh`.
#     reuse: (optional) Python boolean describing whether to reuse variables
#      in an existing scope.  If not `True`, and the existing scope already has
#      the given variables, an error is raised.
#     kernel_initializer: (optional) The initializer to use for the weight and
#     projection matrices.
#     bias_initializer: (optional) The initializer to use for the bias.
#   """

#   def __init__(self,
#                num_units,
#                activation=None,
#                reuse=None,
#                kernel_initializer=None,
#                bias_initializer=None):
#     super(QAAttGRUCell, self).__init__(_reuse=reuse)
#     self._num_units = num_units
#     self._activation = activation or math_ops.tanh
#     self._kernel_initializer = kernel_initializer
#     self._bias_initializer = bias_initializer
#     self._gate_linear = None
#     self._candidate_linear = None

#   @property
#   def state_size(self):
#     return self._num_units

#   @property
#   def output_size(self):
#     return self._num_units

#   def __call__(self, inputs, state, att_score):
#       return self.call(inputs, state, att_score)

#   def call(self, inputs, state, att_score=None):
#     """Gated recurrent unit (GRU) with nunits cells."""
#     if self._gate_linear is None:
#       bias_ones = self._bias_initializer
#       if self._bias_initializer is None:
#         bias_ones = init_ops.constant_initializer(1.0, dtype=inputs.dtype)
#       with vs("gates"):  # Reset gate and update gate.
#         self._gate_linear = _Linear(
#             [inputs, state],
#             2 * self._num_units,
#             True,
#             bias_initializer=bias_ones,
#             kernel_initializer=self._kernel_initializer)

#     value = math_ops.sigmoid(self._gate_linear([inputs, state]))
#     r, u = array_ops.split(value=value, num_or_size_splits=2, axis=1)

#     r_state = r * state
#     if self._candidate_linear is None:
#       with vs("candidate"):
#         self._candidate_linear = _Linear(
#             [inputs, r_state],
#             self._num_units,
#             True,
#             bias_initializer=self._bias_initializer,
#             kernel_initializer=self._kernel_initializer)
#     c = self._activation(self._candidate_linear([inputs, r_state]))
#     new_h = (1. - att_score) * state + att_score * c
#     return new_h, new_h

# class VecAttGRUCell(RNNCell):
#   """Gated Recurrent Unit cell (cf. http://arxiv.org/abs/1406.1078).
#   Args:
#     num_units: int, The number of units in the GRU cell.
#     activation: Nonlinearity to use.  Default: `tanh`.
#     reuse: (optional) Python boolean describing whether to reuse variables
#      in an existing scope.  If not `True`, and the existing scope already has
#      the given variables, an error is raised.
#     kernel_initializer: (optional) The initializer to use for the weight and
#     projection matrices.
#     bias_initializer: (optional) The initializer to use for the bias.
#   """

#   def __init__(self,
#                num_units,
#                activation=None,
#                reuse=None,
#                kernel_initializer=None,
#                bias_initializer=None):
#     super(VecAttGRUCell, self).__init__(_reuse=reuse)
#     self._num_units = num_units
#     self._activation = activation or math_ops.tanh
#     self._kernel_initializer = kernel_initializer
#     self._bias_initializer = bias_initializer
#     self._gate_linear = None
#     self._candidate_linear = None

#   @property
#   def state_size(self):
#     return self._num_units

#   @property
#   def output_size(self):
#     return self._num_units
#   def __call__(self, inputs, state, att_score):
#       return self.call(inputs, state, att_score)
#   def call(self, inputs, state, att_score=None):
#     """Gated recurrent unit (GRU) with nunits cells."""
#     if self._gate_linear is None:
#       bias_ones = self._bias_initializer
#       if self._bias_initializer is None:
#         bias_ones = init_ops.constant_initializer(1.0, dtype=inputs.dtype)
#       with vs("gates"):  # Reset gate and update gate.
#         self._gate_linear = _Linear(
#             [inputs, state],
#             2 * self._num_units,
#             True,
#             bias_initializer=bias_ones,
#             kernel_initializer=self._kernel_initializer)

#     value = math_ops.sigmoid(self._gate_linear([inputs, state]))
#     r, u = array_ops.split(value=value, num_or_size_splits=2, axis=1)

#     r_state = r * state
#     if self._candidate_linear is None:
#       with vs("candidate"):
#         self._candidate_linear = _Linear(
#             [inputs, r_state],
#             self._num_units,
#             True,
#             bias_initializer=self._bias_initializer,
#             kernel_initializer=self._kernel_initializer)
#     c = self._activation(self._candidate_linear([inputs, r_state]))
#     u = (1.0 - att_score) * u
#     new_h = u * state + (1 - u) * c
#     return new_h, new_h

# def prelu(_x, scope=''):
#     """parametric ReLU activation"""
#     with tf.variable_scope(name_or_scope=scope, default_name="prelu"):
#         _alpha = tf.get_variable("prelu_"+scope, shape=_x.get_shape()[-1],
#                                  dtype=_x.dtype, initializer=tf.constant_initializer(0.1))
#         return tf.maximum(0.0, _x) + _alpha * tf.minimum(0.0, _x)

# def calc_auc(raw_arr):
#     """Summary

#     Args:
#         raw_arr (TYPE): Description

#     Returns:
#         TYPE: Description
#     """

#     arr = sorted(raw_arr, key=lambda d:d[0], reverse=True)
#     pos, neg = 0., 0.
#     for record in arr:
#         if record[1] == 1.:
#             pos += 1
#         else:
#             neg += 1

#     fp, tp = 0., 0.
#     xy_arr = []
#     for record in arr:
#         if record[1] == 1.:
#             tp += 1
#         else:
#             fp += 1
#         xy_arr.append([fp/neg, tp/pos])

#     auc = 0.
#     prev_x = 0.
#     prev_y = 0.
#     for x, y in xy_arr:
#         if x != prev_x:
#             auc += ((x - prev_x) * (y + prev_y) / 2.)
#             prev_x = x
#             prev_y = y

#     return auc

# def attention(query, facts, attention_size, mask, stag='null', mode='LIST', softmax_stag=1, time_major=False, return_alphas=False):
#     if isinstance(facts, tuple):
#         # In case of Bi-RNN, concatenate the forward and the backward RNN outputs.
#         facts = tf.concat(facts, 2)

#     if time_major:
#         # (T,B,D) => (B,T,D)
#         facts = tf.array_ops.transpose(facts, [1, 0, 2])

#     mask = tf.equal(mask, tf.ones_like(mask))
#     hidden_size = facts.get_shape().as_list()[-1]  # D value - hidden size of the RNN layer
#     input_size = query.get_shape().as_list()[-1]

#     # Trainable parameters
#     w1 = tf.Variable(tf.random_normal([hidden_size, attention_size], stddev=0.1))
#     w2 = tf.Variable(tf.random_normal([input_size, attention_size], stddev=0.1))
#     b = tf.Variable(tf.random_normal([attention_size], stddev=0.1))
#     v = tf.Variable(tf.random_normal([attention_size], stddev=0.1))

#     with tf.name_scope('v'):
#         # Applying fully connected layer with non-linear activation to each of the B*T timestamps;
#         #  the shape of `tmp` is (B,T,D)*(D,A)=(B,T,A), where A=attention_size
#         tmp1 = tf.tensordot(facts, w1, axes=1)
#         tmp2 = tf.tensordot(query, w2, axes=1)
#         tmp2 = tf.reshape(tmp2, [-1, 1, tf.shape(tmp2)[-1]])
#         tmp = tf.tanh((tmp1 + tmp2) + b)

#     # For each of the timestamps its vector of size A from `tmp` is reduced with `v` vector
#     v_dot_tmp = tf.tensordot(tmp, v, axes=1, name='v_dot_tmp')  # (B,T) shape
#     key_masks = mask # [B, 1, T]
#     # key_masks = tf.expand_dims(mask, 1) # [B, 1, T]
#     paddings = tf.ones_like(v_dot_tmp) * (-2 ** 32 + 1)
#     v_dot_tmp = tf.where(key_masks, v_dot_tmp, paddings)  # [B, 1, T]
#     alphas = tf.nn.softmax(v_dot_tmp, name='alphas')         # (B,T) shape

#     # Output of (Bi-)RNN is reduced with attention vector; the result has (B,D) shape
#     #output = tf.reduce_sum(facts * tf.expand_dims(alphas, -1), 1)
#     output = facts * tf.expand_dims(alphas, -1)
#     output = tf.reshape(output, tf.shape(facts))
#     # output = output / (facts.get_shape().as_list()[-1] ** 0.5)
#     if not return_alphas:
#         return output
#     else:
#         return output, alphas

# def din_attention(query, facts, attention_size, mask, stag='null', mode='SUM', softmax_stag=1, time_major=False, return_alphas=False):
#     if isinstance(facts, tuple):
#         # In case of Bi-RNN, concatenate the forward and the backward RNN outputs.
#         facts = tf.concat(facts, 2)
#         print ("querry_size mismatch")
#         query = tf.concat(values = [
#         query,
#         query,
#         ], axis=1)

#     if time_major:
#         # (T,B,D) => (B,T,D)
#         facts = tf.array_ops.transpose(facts, [1, 0, 2])
#     mask = tf.equal(mask, tf.ones_like(mask))
#     facts_size = facts.get_shape().as_list()[-1]  # D value - hidden size of the RNN layer
#     querry_size = query.get_shape().as_list()[-1]
#     queries = tf.tile(query, [1, tf.shape(facts)[1]])
#     queries = tf.reshape(queries, tf.shape(facts))
#     din_all = tf.concat([queries, facts, queries-facts, queries*facts], axis=-1)
#     d_layer_1_all = tf.layers.dense(din_all, 80, activation=tf.nn.sigmoid, name='f1_att' + stag)
#     d_layer_2_all = tf.layers.dense(d_layer_1_all, 40, activation=tf.nn.sigmoid, name='f2_att' + stag)
#     d_layer_3_all = tf.layers.dense(d_layer_2_all, 1, activation=None, name='f3_att' + stag)
#     d_layer_3_all = tf.reshape(d_layer_3_all, [-1, 1, tf.shape(facts)[1]])
#     scores = d_layer_3_all
#     # Mask
#     # key_masks = tf.sequence_mask(facts_length, tf.shape(facts)[1])   # [B, T]
#     key_masks = tf.expand_dims(mask, 1) # [B, 1, T]
#     paddings = tf.ones_like(scores) * (-2 ** 32 + 1)
#     scores = tf.where(key_masks, scores, paddings)  # [B, 1, T]

#     # Scale
#     # scores = scores / (facts.get_shape().as_list()[-1] ** 0.5)

#     # Activation
#     if softmax_stag:
#         scores = tf.nn.softmax(scores)  # [B, 1, T]

#     # Weighted sum
#     if mode == 'SUM':
#         output = tf.matmul(scores, facts)  # [B, 1, H]
#         # output = tf.reshape(output, [-1, tf.shape(facts)[-1]])
#     else:
#         scores = tf.reshape(scores, [-1, tf.shape(facts)[1]])
#         output = facts * tf.expand_dims(scores, -1)
#         output = tf.reshape(output, tf.shape(facts))
#     return output

# def din_fcn_attention(query, facts, attention_size, mask, stag='null', mode='SUM', softmax_stag=1, time_major=False, return_alphas=False, forCnn=False):
#     if isinstance(facts, tuple):
#         # In case of Bi-RNN, concatenate the forward and the backward RNN outputs.
#         facts = tf.concat(facts, 2)
#     if len(facts.get_shape().as_list()) == 2:
#         facts = tf.expand_dims(facts, 1)

#     if time_major:
#         # (T,B,D) => (B,T,D)
#         facts = tf.array_ops.transpose(facts, [1, 0, 2])
#     # Trainable parameters
#     mask = tf.equal(mask, tf.ones_like(mask))
#     facts_size = facts.get_shape().as_list()[-1]  # D value - hidden size of the RNN layer
#     querry_size = query.get_shape().as_list()[-1]
#     query = tf.layers.dense(query, facts_size, activation=None, name='f1' + stag)
#     query = prelu(query)
#     queries = tf.tile(query, [1, tf.shape(facts)[1]])
#     queries = tf.reshape(queries, tf.shape(facts))
#     din_all = tf.concat([queries, facts, queries-facts, queries*facts], axis=-1)
#     d_layer_1_all = tf.layers.dense(din_all, 80, activation=tf.nn.sigmoid, name='f1_att' + stag)
#     d_layer_2_all = tf.layers.dense(d_layer_1_all, 40, activation=tf.nn.sigmoid, name='f2_att' + stag)
#     d_layer_3_all = tf.layers.dense(d_layer_2_all, 1, activation=None, name='f3_att' + stag)
#     d_layer_3_all = tf.reshape(d_layer_3_all, [-1, 1, tf.shape(facts)[1]])
#     scores = d_layer_3_all
#     # Mask
#     # key_masks = tf.sequence_mask(facts_length, tf.shape(facts)[1])   # [B, T]
#     key_masks = tf.expand_dims(mask, 1) # [B, 1, T]
#     paddings = tf.ones_like(scores) * (-2 ** 32 + 1)
#     if not forCnn:
#         scores = tf.where(key_masks, scores, paddings)  # [B, 1, T]

#     # Scale
#     # scores = scores / (facts.get_shape().as_list()[-1] ** 0.5)

#     # Activation
#     if softmax_stag:
#         scores = tf.nn.softmax(scores)  # [B, 1, T]

#     # Weighted sum
#     if mode == 'SUM':
#         output = tf.matmul(scores, facts)  # [B, 1, H]
#         # output = tf.reshape(output, [-1, tf.shape(facts)[-1]])
#     else:
#         scores = tf.reshape(scores, [-1, tf.shape(facts)[1]])
#         output = facts * tf.expand_dims(scores, -1)
#         output = tf.reshape(output, tf.shape(facts))
#     if return_alphas:
#         return output, scores
#     return output

# def self_attention(facts, ATTENTION_SIZE, mask, stag='null'):
#     if len(facts.get_shape().as_list()) == 2:
#         facts = tf.expand_dims(facts, 1)

#     def cond(batch, output, i):
#         return tf.less(i, tf.shape(batch)[1])

#     def body(batch, output, i):
#         self_attention_tmp = din_fcn_attention(batch[:, i, :], batch[:, 0:i+1, :],
#                                                ATTENTION_SIZE, mask[:, 0:i+1], softmax_stag=1, stag=stag,
#                                                mode='LIST')
#         self_attention_tmp = tf.reduce_sum(self_attention_tmp, 1)
#         output = output.write(i, self_attention_tmp)
#         return batch, output, i + 1

#     output_ta = tf.TensorArray(dtype=tf.float32,
#                                size=0,
#                                dynamic_size=True,
#                                element_shape=(facts[:, 0, :].get_shape()))
#     _, output_op, _ = tf.while_loop(cond, body, [facts, output_ta, 0])
#     self_attention = output_op.stack()
#     self_attention = tf.transpose(self_attention, perm = [1, 0, 2])
#     return self_attention

# def self_all_attention(facts, ATTENTION_SIZE, mask, stag='null'):
#     if len(facts.get_shape().as_list()) == 2:
#         facts = tf.expand_dims(facts, 1)

#     def cond(batch, output, i):
#         return tf.less(i, tf.shape(batch)[1])

#     def body(batch, output, i):
#         self_attention_tmp = din_fcn_attention(batch[:, i, :], batch,
#                                                ATTENTION_SIZE, mask, softmax_stag=1, stag=stag,
#                                                mode='LIST')
#         self_attention_tmp = tf.reduce_sum(self_attention_tmp, 1)
#         output = output.write(i, self_attention_tmp)
#         return batch, output, i + 1

#     output_ta = tf.TensorArray(dtype=tf.float32,
#                                size=0,
#                                dynamic_size=True,
#                                element_shape=(facts[:, 0, :].get_shape()))
#     _, output_op, _ = tf.while_loop(cond, body, [facts, output_ta, 0])
#     self_attention = output_op.stack()
#     self_attention = tf.transpose(self_attention, perm = [1, 0, 2])
#     return self_attention

# def din_fcn_shine(query, facts, attention_size, mask, stag='null', mode='SUM', softmax_stag=1, time_major=False, return_alphas=False):
#     if isinstance(facts, tuple):
#         # In case of Bi-RNN, concatenate the forward and the backward RNN outputs.
#         facts = tf.concat(facts, 2)

#     if time_major:
#         # (T,B,D) => (B,T,D)
#         facts = tf.array_ops.transpose(facts, [1, 0, 2])
#     # Trainable parameters
#     mask = tf.equal(mask, tf.ones_like(mask))
#     facts_size = facts.get_shape().as_list()[-1]  # D value - hidden size of the RNN layer
#     querry_size = query.get_shape().as_list()[-1]
#     query = tf.layers.dense(query, facts_size, activation=None, name='f1_trans_shine' + stag)
#     query = prelu(query)
#     queries = tf.tile(query, [1, tf.shape(facts)[1]])
#     queries = tf.reshape(queries, tf.shape(facts))
#     din_all = tf.concat([queries, facts, queries-facts, queries*facts], axis=-1)
#     d_layer_1_all = tf.layers.dense(din_all, facts_size, activation=tf.nn.sigmoid, name='f1_shine_att' + stag)
#     d_layer_2_all = tf.layers.dense(d_layer_1_all, facts_size, activation=tf.nn.sigmoid, name='f2_shine_att' + stag)
#     d_layer_2_all = tf.reshape(d_layer_2_all, tf.shape(facts))
#     output = d_layer_2_all
#     return output

# -*- coding: utf-8 -*-
# TF2-compatible utilities and custom attention-GRU cells for DIEN-like models.

import tensorflow as _tf
if _tf.__version__.startswith('2'):
    import tensorflow.compat.v1 as tf
    tf.disable_eager_execution()
else:
    tf = _tf

# Public RNNCell base (TF1-compatible)
from tensorflow.compat.v1.nn.rnn_cell import RNNCell
vs = tf.variable_scope

# ---------------------------------------------------------------------
# Drop-in replacement for deprecated internal _Linear from TF1
# ---------------------------------------------------------------------
class _Linear(object):
    """
    Minimal replacement for TF1's internal rnn_cell_impl._Linear.

    Usage:
        with tf.variable_scope("gates"):
            lin = _Linear([x, h], output_size, build_bias=True,
                          bias_initializer=..., kernel_initializer=...)
            y = lin([x, h])
    """
    def __init__(self,
                 args,                 # Tensor or list/tuple of 2D Tensors [B, D_i]
                 output_size,          # int: number of out units
                 build_bias,           # bool: add bias
                 bias_initializer=None,
                 kernel_initializer=None):
        if not isinstance(args, (list, tuple)):
            args = [args]
        shapes = [a.get_shape().as_list() for a in args]
        total_arg_size = 0
        for s in shapes:
            if s is None or len(s) != 2:
                raise ValueError("Linear expects 2D args, got: %s" % str(shapes))
            if s[1] is None:
                raise ValueError("Linear expects known feature dim, got: %s" % str(shapes))
            total_arg_size += int(s[1])

        self._output_size = int(output_size)
        self._dtype = args[0].dtype
        ki = kernel_initializer or tf.glorot_uniform_initializer()
        bi = bias_initializer or tf.zeros_initializer()

        self._W = tf.get_variable(
            "kernel", shape=[total_arg_size, self._output_size],
            dtype=self._dtype, initializer=ki)
        self._b = (tf.get_variable("bias", shape=[self._output_size],
                                   dtype=self._dtype, initializer=bi)
                   if build_bias else None)

    def __call__(self, args):
        if not isinstance(args, (list, tuple)):
            args = [args]
        if len(args) == 1:
            out = tf.matmul(args[0], self._W)
        else:
            out = tf.matmul(tf.concat(args, axis=1), self._W)
        if self._b is not None:
            out = tf.nn.bias_add(out, self._b)
        return out

# ---------------------------------------------------------------------
# QAAttGRUCell & VecAttGRUCell
#  - RNNCell.call(self, inputs, state, att_score=None) 로 정의 (옵셔널)
#  - tf.compat.v1 공개 API만 사용
# ---------------------------------------------------------------------
class QAAttGRUCell(RNNCell):
    """AUGRU (QA-attention variant): new_h = (1 - a) * h + a * c"""

    def __init__(self,
                 num_units,
                 activation=None,
                 reuse=None,
                 kernel_initializer=None,
                 bias_initializer=None):
        super(QAAttGRUCell, self).__init__(_reuse=reuse)
        self._num_units = int(num_units)
        self._activation = activation or tf.tanh
        self._kernel_initializer = kernel_initializer
        self._bias_initializer = bias_initializer
        self._gate_linear = None
        self._candidate_linear = None

    @property
    def state_size(self):
        return self._num_units

    @property
    def output_size(self):
        return self._num_units

    def call(self, inputs, state, att_score=None):
        """Gated recurrent unit with query-aware attention gate."""
        # Gates: r, u
        if self._gate_linear is None:
            bias_ones = self._bias_initializer or tf.constant_initializer(1.0, dtype=inputs.dtype)
            with vs("gates"):
                self._gate_linear = _Linear(
                    [inputs, state],
                    2 * self._num_units,
                    True,
                    bias_initializer=bias_ones,
                    kernel_initializer=self._kernel_initializer)

        value = tf.sigmoid(self._gate_linear([inputs, state]))
        r, u = tf.split(value, num_or_size_splits=2, axis=1)

        r_state = r * state

        # Candidate
        if self._candidate_linear is None:
            with vs("candidate"):
                self._candidate_linear = _Linear(
                    [inputs, r_state],
                    self._num_units,
                    True,
                    bias_initializer=self._bias_initializer,
                    kernel_initializer=self._kernel_initializer)

        c = self._activation(self._candidate_linear([inputs, r_state]))

        if att_score is None:
            # Fallback to vanilla GRU update when attention not provided
            new_h = u * state + (1.0 - u) * c
        else:
            # Attention gate (scalar or vector broadcast along features)
            new_h = (1.0 - att_score) * state + att_score * c

        return new_h, new_h


class VecAttGRUCell(RNNCell):
    """Vector-attention GRU: uses attention to modulate update gate."""

    def __init__(self,
                 num_units,
                 activation=None,
                 reuse=None,
                 kernel_initializer=None,
                 bias_initializer=None):
        super(VecAttGRUCell, self).__init__(_reuse=reuse)
        self._num_units = int(num_units)
        self._activation = activation or tf.tanh
        self._kernel_initializer = kernel_initializer
        self._bias_initializer = bias_initializer
        self._gate_linear = None
        self._candidate_linear = None

    @property
    def state_size(self):
        return self._num_units

    @property
    def output_size(self):
        return self._num_units

    def call(self, inputs, state, att_score=None):
        """GRU with attention-modulated update gate."""
        if self._gate_linear is None:
            bias_ones = self._bias_initializer or tf.constant_initializer(1.0, dtype=inputs.dtype)
            with vs("gates"):
                self._gate_linear = _Linear(
                    [inputs, state],
                    2 * self._num_units,
                    True,
                    bias_initializer=bias_ones,
                    kernel_initializer=self._kernel_initializer)

        value = tf.sigmoid(self._gate_linear([inputs, state]))
        r, u = tf.split(value, num_or_size_splits=2, axis=1)

        r_state = r * state

        if self._candidate_linear is None:
            with vs("candidate"):
                self._candidate_linear = _Linear(
                    [inputs, r_state],
                    self._num_units,
                    True,
                    bias_initializer=self._bias_initializer,
                    kernel_initializer=self._kernel_initializer)

        c = self._activation(self._candidate_linear([inputs, r_state]))

        if att_score is not None:
            u = (1.0 - att_score) * u  # attenuate update
        new_h = u * state + (1.0 - u) * c
        return new_h, new_h

# ---------------------------------------------------------------------
# Activations & AUC
# ---------------------------------------------------------------------
def prelu(_x, scope=''):
    """Parametric ReLU"""
    with tf.variable_scope(name_or_scope=scope, default_name="prelu"):
        _alpha = tf.get_variable("prelu_" + scope, shape=_x.get_shape()[-1],
                                 dtype=_x.dtype, initializer=tf.constant_initializer(0.1))
        return tf.maximum(0.0, _x) + _alpha * tf.minimum(0.0, _x)


def calc_auc(raw_arr):
    """AUC of [[score, label], ...]"""
    arr = sorted(raw_arr, key=lambda d: d[0], reverse=True)
    pos = sum(1. for r in arr if r[1] == 1.)
    neg = sum(1. for r in arr if r[1] != 1.)

    fp = 0.0
    tp = 0.0
    xy_arr = []
    for score, label in arr:
        if label == 1.:
            tp += 1
        else:
            fp += 1
        xy_arr.append([fp / (neg if neg > 0 else 1.0), tp / (pos if pos > 0 else 1.0)])

    auc = 0.0
    prev_x = 0.0
    prev_y = 0.0
    for x, y in xy_arr:
        if x != prev_x:
            auc += ((x - prev_x) * (y + prev_y) / 2.0)
            prev_x = x
            prev_y = y
    return auc

# ---------------------------------------------------------------------
# Attention utilities
# ---------------------------------------------------------------------
def attention(query, facts, attention_size, mask, stag='null', mode='LIST',
              softmax_stag=1, time_major=False, return_alphas=False):
    """
    Simple additive attention producing per-time weights over 'facts' given 'query'.
    Returns per-timestep weighted features (same shape as facts) or (output, alphas).
    """
    if isinstance(facts, tuple):
        facts = tf.concat(facts, 2)

    if time_major:
        facts = tf.transpose(facts, [1, 0, 2])  # (T,B,D) -> (B,T,D)

    mask = tf.equal(mask, tf.ones_like(mask))
    hidden_size = facts.get_shape().as_list()[-1]
    input_size = query.get_shape().as_list()[-1]

    with tf.variable_scope('attention_' + str(stag), reuse=tf.AUTO_REUSE):
        w1 = tf.get_variable('w1', shape=[hidden_size, attention_size],
                             initializer=tf.random_normal_initializer(stddev=0.1))
        w2 = tf.get_variable('w2', shape=[input_size, attention_size],
                             initializer=tf.random_normal_initializer(stddev=0.1))
        b = tf.get_variable('b', shape=[attention_size],
                            initializer=tf.random_normal_initializer(stddev=0.1))
        v = tf.get_variable('v', shape=[attention_size],
                            initializer=tf.random_normal_initializer(stddev=0.1))

        # (B,T,D) * (D,A) -> (B,T,A)
        tmp1 = tf.tensordot(facts, w1, axes=1)
        tmp2 = tf.tensordot(query, w2, axes=1)
        tmp2 = tf.reshape(tmp2, [-1, 1, tf.shape(tmp2)[-1]])
        tmp = tf.tanh((tmp1 + tmp2) + b)

        # (B,T)
        v_dot_tmp = tf.tensordot(tmp, v, axes=1, name='v_dot_tmp')

        # mask
        key_masks = mask
        paddings = tf.ones_like(v_dot_tmp) * (-2 ** 32 + 1)
        v_dot_tmp = tf.where(key_masks, v_dot_tmp, paddings)
        alphas = tf.nn.softmax(v_dot_tmp, name='alphas')

        output = facts * tf.expand_dims(alphas, -1)
        output = tf.reshape(output, tf.shape(facts))

    if not return_alphas:
        return output
    else:
        return output, alphas


def din_attention(query, facts, attention_size, mask, stag='null', mode='SUM',
                  softmax_stag=1, time_major=False, return_alphas=False):
    """
    DIN attention: concatenates [q, x, q-x, q*x] -> MLP -> score per time.
    """
    if isinstance(facts, tuple):
        facts = tf.concat(facts, 2)
        # If Bi-RNN outputs, duplicate query so dims match
        query = tf.concat([query, query], axis=1)

    if time_major:
        facts = tf.transpose(facts, [1, 0, 2])

    mask = tf.equal(mask, tf.ones_like(mask))
    facts_size = facts.get_shape().as_list()[-1]

    queries = tf.tile(query, [1, tf.shape(facts)[1]])
    queries = tf.reshape(queries, tf.shape(facts))
    din_all = tf.concat([queries, facts, queries - facts, queries * facts], axis=-1)

    with tf.variable_scope('din_attention_' + str(stag), reuse=tf.AUTO_REUSE):
        d1 = tf.compat.v1.layers.dense(din_all, 80, activation=tf.nn.sigmoid, name='f1_att')
        d2 = tf.compat.v1.layers.dense(d1, 40, activation=tf.nn.sigmoid, name='f2_att')
        d3 = tf.compat.v1.layers.dense(d2, 1, activation=None, name='f3_att')
        d3 = tf.reshape(d3, [-1, 1, tf.shape(facts)[1]])
        scores = d3

        key_masks = tf.expand_dims(mask, 1)  # [B,1,T]
        paddings = tf.ones_like(scores) * (-2 ** 32 + 1)
        scores = tf.where(key_masks, scores, paddings)

        if softmax_stag:
            scores = tf.nn.softmax(scores)  # [B,1,T]

        if mode == 'SUM':
            output = tf.matmul(scores, facts)  # [B,1,H]
        else:
            scores_ = tf.reshape(scores, [-1, tf.shape(facts)[1]])
            output = facts * tf.expand_dims(scores_, -1)
            output = tf.reshape(output, tf.shape(facts))

    return output


def din_fcn_attention(query, facts, attention_size, mask, stag='null', mode='SUM',
                      softmax_stag=1, time_major=False, return_alphas=False, forCnn=False):
    """
    DIN fully-connected attention: projects query to facts dim, then MLP over [q,x,q-x,q*x].
    """
    if isinstance(facts, tuple):
        facts = tf.concat(facts, 2)
    if len(facts.get_shape().as_list()) == 2:
        facts = tf.expand_dims(facts, 1)

    if time_major:
        facts = tf.transpose(facts, [1, 0, 2])

    mask = tf.equal(mask, tf.ones_like(mask))
    facts_size = facts.get_shape().as_list()[-1]

    with tf.variable_scope('din_fcn_attention_' + str(stag), reuse=tf.AUTO_REUSE):
        q_proj = tf.compat.v1.layers.dense(query, facts_size, activation=None, name='f1')
        q_proj = prelu(q_proj)
        queries = tf.tile(q_proj, [1, tf.shape(facts)[1]])
        queries = tf.reshape(queries, tf.shape(facts))
        din_all = tf.concat([queries, facts, queries - facts, queries * facts], axis=-1)

        d1 = tf.compat.v1.layers.dense(din_all, 80, activation=tf.nn.sigmoid, name='f1_att')
        d2 = tf.compat.v1.layers.dense(d1, 40, activation=tf.nn.sigmoid, name='f2_att')
        d3 = tf.compat.v1.layers.dense(d2, 1, activation=None, name='f3_att')
        d3 = tf.reshape(d3, [-1, 1, tf.shape(facts)[1]])
        scores = d3

        key_masks = tf.expand_dims(mask, 1)  # [B,1,T]
        paddings = tf.ones_like(scores) * (-2 ** 32 + 1)
        if not forCnn:
            scores = tf.where(key_masks, scores, paddings)

        if softmax_stag:
            scores = tf.nn.softmax(scores)

        if mode == 'SUM':
            output = tf.matmul(scores, facts)  # [B,1,H]
        else:
            scores_ = tf.reshape(scores, [-1, tf.shape(facts)[1]])
            output = facts * tf.expand_dims(scores_, -1)
            output = tf.reshape(output, tf.shape(facts))

    if return_alphas:
        return output, scores
    return output


def self_attention(facts, ATTENTION_SIZE, mask, stag='null'):
    """
    Causal self-attention over prefix: for each i, attend over [0..i].
    """
    if len(facts.get_shape().as_list()) == 2:
        facts = tf.expand_dims(facts, 1)

    def cond(batch, output, i):
        return tf.less(i, tf.shape(batch)[1])

    def body(batch, output, i):
        att_tmp = din_fcn_attention(batch[:, i, :], batch[:, 0:i+1, :],
                                    ATTENTION_SIZE, mask[:, 0:i+1],
                                    softmax_stag=1, stag=stag, mode='LIST')
        att_tmp = tf.reduce_sum(att_tmp, 1)
        output = output.write(i, att_tmp)
        return batch, output, i + 1

    output_ta = tf.TensorArray(dtype=tf.float32,
                               size=0,
                               dynamic_size=True,
                               element_shape=(facts[:, 0, :].get_shape()))
    _, output_op, _ = tf.while_loop(cond, body, [facts, output_ta, 0])
    self_att = output_op.stack()
    self_att = tf.transpose(self_att, perm=[1, 0, 2])
    return self_att


def self_all_attention(facts, ATTENTION_SIZE, mask, stag='null'):
    """
    Full self-attention over all positions for each position i.
    """
    if len(facts.get_shape().as_list()) == 2:
        facts = tf.expand_dims(facts, 1)

    def cond(batch, output, i):
        return tf.less(i, tf.shape(batch)[1])

    def body(batch, output, i):
        att_tmp = din_fcn_attention(batch[:, i, :], batch,
                                    ATTENTION_SIZE, mask,
                                    softmax_stag=1, stag=stag, mode='LIST')
        att_tmp = tf.reduce_sum(att_tmp, 1)
        output = output.write(i, att_tmp)
        return batch, output, i + 1

    output_ta = tf.TensorArray(dtype=tf.float32,
                               size=0,
                               dynamic_size=True,
                               element_shape=(facts[:, 0, :].get_shape()))
    _, output_op, _ = tf.while_loop(cond, body, [facts, output_ta, 0])
    self_att = output_op.stack()
    self_att = tf.transpose(self_att, perm=[1, 0, 2])
    return self_att


def din_fcn_shine(query, facts, attention_size, mask, stag='null', mode='SUM',
                  softmax_stag=1, time_major=False, return_alphas=False):
    """
    Variant used in some DIEN forks: project query to facts dim, apply two FC layers over concat.
    """
    if isinstance(facts, tuple):
        facts = tf.concat(facts, 2)

    if time_major:
        facts = tf.transpose(facts, [1, 0, 2])

    mask = tf.equal(mask, tf.ones_like(mask))
    facts_size = facts.get_shape().as_list()[-1]

    with tf.variable_scope('din_fcn_shine_' + str(stag), reuse=tf.AUTO_REUSE):
        q_proj = tf.compat.v1.layers.dense(query, facts_size, activation=None, name='f1_trans_shine')
        q_proj = prelu(q_proj)
        queries = tf.tile(q_proj, [1, tf.shape(facts)[1]])
        queries = tf.reshape(queries, tf.shape(facts))
        din_all = tf.concat([queries, facts, queries - facts, queries * facts], axis=-1)

        d1 = tf.compat.v1.layers.dense(din_all, facts_size, activation=tf.nn.sigmoid, name='f1_shine_att')
        d2 = tf.compat.v1.layers.dense(d1, facts_size, activation=tf.nn.sigmoid, name='f2_shine_att')

        output = tf.reshape(d2, tf.shape(facts))

    return output
