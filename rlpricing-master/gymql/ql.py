import logging
import random
from collections import defaultdict

# COMPAT FIX (2026): the standalone `keras` package is superseded by the
# `tensorflow.keras` bundled with modern TensorFlow. We keep the name `keras`
# so the rest of this file (KerasQNetwork) needs no further changes.
# The unused `K` import (keras.layers.K) was removed — it isn't a real export
# of keras.layers even in the original library and was never used below;
# it would raise ImportError on any Keras version if left in.
import tensorflow.keras as keras
import numpy as np
from tensorflow.keras.layers import Dense, Input, Lambda, Add, BatchNormalization, Dropout
# NOTE: the original `from keras.losses import mean_squared_error` import was
# unused dead code (loss is passed as the string "mse" to model.compile below)
# and doesn't resolve under the current tensorflow.keras layout, so it's dropped.
from tensorflow.keras.models import Model
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
import os

# COMPAT FIX: `tflearn` (used only by TFQNetwork, the raw-TensorFlow backend
# selected via network_backend="tf") is unmaintained and TF1-only; it is not
# installed in this project's requirements.txt (only the Keras backend, used
# by gym_ql_nice.json and this project's default config, was fixed/verified).
# The import is made lazy so its absence does not break KerasQNetwork, which
# is the backend actually used. Trying to use network_backend="tf" will raise
# a clear ImportError instead of silently breaking every other backend too.
try:
    import tflearn
except ImportError:
    tflearn = None

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

logger = logging.getLogger()
logger.setLevel(logging.INFO)

GAMMA = 0.99
EPS = 1.0
MIN_EPS = 0.3
DECAY = 0.95
CHOOSE_FROM = 1

SAVE_TO = None  # os.path.dirname(os.path.realpath(__file__)) + '/q_model.weights'
LOAD_FROM = None  # os.path.dirname(os.path.realpath(__file__)) + '/q_model.weights'
SAMPLE_COUNT = 256

USE_DOUBLE = True
MAX_SMOOTHING = 4
USE_DUELING = True
BATCH_SIZE = 32
NORM_FACT = 1000

LAYER_PARAMS = {
    "activation": "relu",
    "use_bias": True,
    "kernel_initializer": "glorot_normal",
    "bias_initializer": "glorot_normal"
}

HIDDEN_STRUCTURE = [
    {
        "units": 128,
        "activation": "relu",
        "use_bias": True,
        "kernel_initializer": "glorot_normal",
        "bias_initializer": "glorot_normal"
    },
    {
        "units": 128,
        "activation": "relu",
        "use_bias": True,
        "kernel_initializer": "glorot_normal",
        "bias_initializer": "glorot_normal"
    },
    {
        "units": 128,
        "activation": "relu",
        "use_bias": True,
        "kernel_initializer": "glorot_normal",
        "bias_initializer": "glorot_normal"
    }
]
SOFTMAX_TEMP = 0.8

DUELING_HIDDEN_LAYERS = [
    {
        "units": 128,
        "activation": "relu",
        "use_bias": True,
        "kernel_initializer": "glorot_normal",
        "bias_initializer": "glorot_normal"
    }
]

regularizers = {
    "l1": keras.regularizers.l1(0.001),
    "l2": keras.regularizers.l2(0.001)
}


class KerasQNetwork(object):
    def __init__(self,
                 num_inputs, num_outputs, hidden_structure=None,
                 use_dueling=USE_DUELING, dueling_hidden_layers=None, optimizer_args=None,
                 use_batch_norm=False, use_dropout=False, reg_target=None, reg_method=None):
        hidden_structure = hidden_structure or HIDDEN_STRUCTURE
        dueling_hidden_layers = dueling_hidden_layers or DUELING_HIDDEN_LAYERS
        optimizer_args = optimizer_args or {}
        input_layer = Input(shape=(num_inputs, ))

        additional_layer_args = {}
        if reg_target:
            additional_layer_args["{}_regularizer".format(reg_target)] = regularizers.get(reg_method, None)

        append_batchnorm = BatchNormalization() if use_batch_norm else lambda l: l
        append_dropout = Dropout(0.2) if use_dropout else lambda l: l

        def build_dense(layer, args):
            layer = Dense(**args, **additional_layer_args)(layer)
            layer = append_batchnorm(layer)
            return append_dropout(layer)

        def build_output_layer(num_o, input, name=None):
            return Dense(
                num_o,
                name=name,
                activation="linear",
                use_bias=True,
                kernel_initializer="glorot_normal",
                bias_initializer="glorot_normal"
            )(input)

        layer = input_layer
        for el in hidden_structure:
            layer = build_dense(layer, el)

        if use_dueling:
            state_layer = layer
            for el in dueling_hidden_layers:
                state_layer = build_dense(state_layer, el)
            state_layer = build_output_layer(1, state_layer)

            action_layer = layer
            for el in dueling_hidden_layers:
                action_layer = build_dense(action_layer, el)
            action_layer = build_output_layer(num_outputs, action_layer)

            # COMPAT FIX: tf.reduce_mean's `keep_dims` kwarg was renamed to `keepdims`.
            norm_action = Lambda(lambda x: x - tf.reduce_mean(x, axis=1, keepdims=True))(action_layer)
            layer = Add(name="output")([state_layer, norm_action])

        if not use_dueling:
            layer = build_output_layer(num_outputs, layer, "output")

        model = Model(inputs=input_layer, outputs=layer)
        # COMPAT FIX: modern tf.keras.optimizers.Adam no longer accepts `lr`;
        # the JSON configs (e.g. gym_ql_nice.json) pass "lr", so remap it here,
        # the same trick this file already uses for TFQNetwork's TF_ADAM_PARAMS.
        keras_optimizer_args = dict(optimizer_args)
        if "lr" in keras_optimizer_args:
            keras_optimizer_args["learning_rate"] = keras_optimizer_args.pop("lr")
        model.compile(optimizer=Adam(**keras_optimizer_args), loss=["mse"])
        self.model = model

        # SPEED FIX (phase 2, 2026): a compiled (tf.function) forward pass used
        # by predict() below. Keras' model.predict() has a large fixed
        # per-call overhead (~50 ms per call measured in the sandbox, ~40-48 ms
        # inferred on Reza's laptop), and this code calls predict() once per
        # environment step for greedy action selection (get_price) and for
        # every evaluation step. The fixed input_signature (any batch size,
        # num_inputs features, float32) means the function is traced only
        # once. The compiled function reads the model's variables by
        # reference, so weight updates (train_on_batch) and copy_from()
        # (set_weights) are always reflected. Numerically it runs the same
        # forward pass as model.predict(); see tests/test_fast_predict.py.
        self._forward = tf.function(
            lambda x: self.model(x, training=False),
            input_signature=[tf.TensorSpec(shape=[None, num_inputs], dtype=tf.float32)],
        )

    def fit_to(self, inputs, target_q, weights, masks):
        return self.model.train_on_batch(inputs, target_q), np.zeros((len(inputs),))

    def predict(self, inputs):
        # PERFORMANCE FIX (2026): modern Keras prints a progress bar on every
        # single .predict() call by default. This DQN code calls predict() on
        # one sample at a time, many times per training step, so the default
        # verbosity turns into massive stdout spam and real slowdown over a
        # full training run (500,000 steps). verbose=0 restores the old,
        # silent, fast behaviour; nothing else about the call changes.
        # SPEED FIX (phase 2, 2026): was `self.model.predict(inputs, verbose=0)`.
        # Same forward pass, but through the compiled function built in
        # __init__ (~90x faster per single-sample call, measured in the
        # sandbox). Inputs are cast to float32, which is exactly what Keras'
        # predict() does internally for this float32 model.
        return self._forward(np.asarray(inputs, dtype=np.float32)).numpy()

    def predict_batch(self, inputs):
        # SPEED FIX (م۱, phase 1, 2026): used by QLModel.train() (below) instead
        # of predict() during training. Calling the Keras model directly as a
        # function -- model(x) -- instead of model.predict(x) skips Keras's
        # per-call Python-side overhead (progress bar setup, input validation,
        # tf.function retracing checks) that dominates the cost for small
        # inputs. Measured on Reza's laptop (phase 0): model.predict() ~55 ms
        # per call vs model(x) ~3.9 ms per call for one sample -- about 14x.
        # Combined with batching several samples into one call (see
        # QLModel.train()), this replaces up to 1536 single-sample .predict()
        # calls per train() invocation with ~48 batched model(x) calls.
        # training=False matches predict()'s behaviour (e.g. disables Dropout/
        # BatchNorm update statistics); .numpy() converts the returned Tensor
        # back to a plain ndarray so callers see the same type as predict().
        # SPEED FIX (phase 2, 2026): now uses the same compiled forward pass as
        # predict() (built in __init__) instead of the eager model(x) call --
        # identical math, ~7x less per-call overhead (sandbox measurement).
        return self._forward(np.asarray(inputs, dtype=np.float32)).numpy()

    def copy_from(self, network):
        self.model.set_weights(network.model.get_weights())


TFLEARN_INITIALIZER = {
    "glorot_normal": "xavier"
}

TF_ADAM_PARAMS = {
    "lr": "learning_rate",
    "beta_1": "beta1",
    "beta_2": "beta2",
}

TFLEARN_LAYER_PARAMS = {
    "use_bias": "bias",
    "units": "n_units",
    "bias_initializer": "bias_init",
    "kernel_initializer": "weights_init"
}


def read_or_return(data, key):
    return data.get(key, key)


class TFQNetwork(object):
    def __init__(self,
                 num_inputs, num_outputs, hidden_structure=None,
                 use_dueling=USE_DUELING, dueling_hidden_layers=None, optimizer_args=None,
                 *args, **kwargs):
        # COMPAT NOTE (2026): this raw-TensorFlow backend (network_backend="tf",
        # used only by gym_ql_tf.json) was intentionally left unfixed — it relies
        # on tflearn (unmaintained, TF1-only) plus raw TF1 APIs (tf.placeholder,
        # tf.get_default_session, tf.Session) that were removed in TensorFlow 2
        # outside tf.compat.v1, and porting it fully was out of scope for this
        # pass. Only KerasQNetwork (the backend actually used by gym_ql_nice.json)
        # was fixed and verified. Raising here instead of a deep, confusing
        # AttributeError from inside TF/tflearn internals.
        raise NotImplementedError(
            "network_backend='tf' (TFQNetwork) was not ported in this pass — it depends on "
            "tflearn and raw TensorFlow-1 APIs that are incompatible with TensorFlow 2. "
            "Use the default Keras backend (network_backend='keras', or omit it) instead, "
            "e.g. gym_ql_nice.json."
        )
        self.session = tf.get_default_session()
        self.copy_network = None
        self.copy_ops = None
        hidden_structure = hidden_structure or HIDDEN_STRUCTURE
        dueling_hidden_layers = dueling_hidden_layers or DUELING_HIDDEN_LAYERS
        optimizer_args = optimizer_args or {}

        var_count_at_init = len(tf.trainable_variables())
        input_layer = tf.placeholder(tf.float32, shape=[None, num_inputs])
        self.input = input_layer

        # Current tensorflow implementation was only added to ensure that
        # no mistakes with the Keras PER implementation have been made
        # Because of this, the Low-Level implementation does only support Double, Dueling and PER
        # Especially Support for Dropout and Batch-Normalization are dropped for now

        def build_dense(layer, args):
            args = {read_or_return(TFLEARN_LAYER_PARAMS, k): v for k, v in args.items()}
            args["weights_init"] = read_or_return(TFLEARN_INITIALIZER, args["weights_init"])
            args["bias_init"] = read_or_return(TFLEARN_INITIALIZER, args["bias_init"])
            return tflearn.fully_connected(layer, **args)

        def build_output_layer(num_o, input):
            return tflearn.fully_connected(
                input,
                num_o,
                activation="linear",
                bias=True,
                weights_init="xavier",
                bias_init="xavier"
            )

        layer = input_layer
        for el in hidden_structure:
            layer = build_dense(layer, el)

        if use_dueling:
            state_layer = layer
            for el in dueling_hidden_layers:
                state_layer = build_dense(state_layer, el)
            state_layer = build_output_layer(1, state_layer)

            action_layer = layer
            for el in dueling_hidden_layers:
                action_layer = build_dense(action_layer, el)
            action_layer = build_output_layer(num_outputs, action_layer)

            norm_action = action_layer - tf.reduce_mean(action_layer, axis=1, keepdims=True)  # COMPAT FIX
            layer = state_layer + norm_action
        else:
            layer = build_output_layer(num_outputs, layer)

        self.mask = tf.placeholder(tf.float32, [None, num_outputs])
        self.target = tf.placeholder(tf.float32, [None, num_outputs])
        self.loss_weights = tf.placeholder(tf.float32, [None, 1])
        self.output = layer
        self.loss_per_element = tf.reduce_mean(tf.square(self.target - layer) * self.mask, axis=1)
        self.loss = tf.reduce_mean(self.loss_weights * self.loss_per_element)

        optimizer_args = {read_or_return(TF_ADAM_PARAMS, k) : v for k, v in optimizer_args.items()}
        self.optimizer = tf.train.AdamOptimizer(**optimizer_args).minimize(self.loss)

        var_count_at_end = len(tf.trainable_variables())
        self.trainable_variables = tf.trainable_variables()[var_count_at_init:var_count_at_end]

    def fit_to(self, inputs, actual_q, weights, masks):
        ret_val = self.session.run([self.optimizer, self.loss, self.loss_per_element], feed_dict={
            self.input: inputs,
            self.target: actual_q,
            self.loss_weights: weights.reshape((-1, 1)),
            self.mask: masks
        })
        return ret_val[1:]

    def predict(self, inputs):
        return self.session.run([self.output], feed_dict={
            self.input: inputs.reshape((1, -1))
        })[0]

    def copy_from(self, network):
        ops = self.copy_ops
        if self.copy_network != network:
            ops = [tf.assign(input, output) for input, output in zip(network.trainable_variables, self.trainable_variables)]
            self.copy_network = network
            self.copy_ops = ops
        self.session.run(ops)


BACKENDS = {
    "tf": TFQNetwork,
    "keras": KerasQNetwork
}


class QLModel(object):

    def __init__(self, num_inputs, num_outputs,
                 log=None, eps=EPS, decay=DECAY, min_eps=MIN_EPS, network_params=None, use_double=USE_DOUBLE, gamma=GAMMA,
                 use_relative=False, network_backend="keras", *args, **kwargs):
        self.network_params = network_params or {}
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.use_double = use_double
        self.experience = defaultdict()

        self.iterations = 0
        self.update_ops = []
        self.network = None
        self.target = None
        self.log = log if log is not None else []
        self.network_backend = network_backend
        self.build_model()
        self.eps = eps
        self.gamma = gamma
        self.decay = decay
        self.min_eps = min_eps
        self.use_relative = use_relative

        self.losses = []

    def build_model(self):
        num_ins = self.num_inputs
        network_type = BACKENDS.get(self.network_backend, KerasQNetwork)

        self.network = network_type(num_ins, self.num_outputs, **self.network_params)
        if self.use_double:
            self.target = network_type(num_ins, self.num_outputs, **self.network_params)

        if self.network_backend == "tf":
            tf.get_default_session().run(tf.initialize_all_variables())

    def fit_to(self, *args, **kwargs):
        return self.network.fit_to(*args, **kwargs)

    def predict(self, inputs, use_target=False):
        network = self.target if use_target else self.network
        return network.predict(inputs)

    def predict_values(self, inputs, use_target=False):
        if np.any(np.isnan(inputs)):
            print("NaN in input")

        predictions = self.predict(inputs, use_target)

        predictions = predictions[0]
        if np.any(np.isnan(predictions)):
            print("NaN in output")

        return np.argmax(predictions), predictions

    def predict_values_batch(self, inputs_batch, use_target=False):
        # SPEED FIX (م۱, phase 1, 2026): batched sibling of predict_values()
        # above -- same math, but for several states at once instead of one.
        # `inputs_batch` is shape (n, num_inputs) -- already-normalized states
        # stacked into a single array. Returns (choices, predictions) where
        # choices is shape (n,) (argmax per row) and predictions is shape
        # (n, num_outputs), i.e. exactly what you'd get from calling
        # predict_values() once per row and stacking the results -- see
        # QLModel.train() below for why that equivalence holds and
        # tests/test_dqn_equivalence.py for a direct numerical check of it.
        if np.any(np.isnan(inputs_batch)):
            print("NaN in input")

        network = self.target if use_target else self.network
        predictions = network.predict_batch(inputs_batch)

        if np.any(np.isnan(predictions)):
            print("NaN in output")

        return np.argmax(predictions, axis=1), predictions

    def copy_to_target(self):
        self.target.copy_from(self.network)

    def train(self, tuples, weights):
        # SPEED FIX (م۱, phase 1, 2026): rewritten to predict in batches of
        # BATCH_SIZE instead of one sample at a time (see predict_values_batch
        # / KerasQNetwork.predict_batch above for the "why"). This is a
        # performance-only change: the per-tuple math below (predicted[pos] =
        # reward + gamma * next_predicted[next_chose], the opp_relative
        # handling, which samples go into which fit_to() call) is copied
        # unchanged from the original per-sample version -- only *how* the
        # three predictions per tuple are obtained changed (one batched call
        # per chunk of BATCH_SIZE tuples, instead of three single-sample
        # calls per tuple). This is mathematically exact, not an
        # approximation: within one train() call the network's weights only
        # change at fit_to() (once per full chunk), so all tuples in a chunk
        # see the same weights whether predicted one at a time or together.
        # tests/test_dqn_equivalence.py checks this claim numerically against
        # the original per-sample implementation.
        indexes = list(range(len(tuples)))
        random.shuffle(indexes)
        print('Training on the last ' + str(
            len(tuples)) + ' samples.')

        if self.use_double:
            self.copy_to_target()

        losses = []
        batch_x = np.zeros((BATCH_SIZE, self.num_inputs))
        batch_y = np.zeros((BATCH_SIZE, self.num_outputs))
        batch_weights = np.zeros((BATCH_SIZE,))
        batch_indexes = np.zeros((BATCH_SIZE,), dtype=np.int32)
        batch_masks = np.zeros((BATCH_SIZE, self.num_outputs))
        loss_updates = np.zeros(len(tuples))

        for chunk_start in range(0, len(indexes), BATCH_SIZE):
            chunk_idx = indexes[chunk_start:chunk_start + BATCH_SIZE]
            chunk_tuples = [tuples[idx] for idx in chunk_idx]
            chunk_size = len(chunk_tuples)

            # One batched prediction per kind, covering the whole chunk --
            # replaces 3 * chunk_size single-sample predict_values() calls.
            s_batch = np.vstack([t.s for t in chunk_tuples])
            s2_batch = np.vstack([t.s2 for t in chunk_tuples])

            _, predicted_batch = self.predict_values_batch(s_batch)
            next_chose_batch, _ = self.predict_values_batch(s2_batch)
            _, next_predicted_batch = self.predict_values_batch(s2_batch, self.use_double)

            i = 0
            for row, (idx, tup) in enumerate(zip(chunk_idx, chunk_tuples)):
                weight = weights[idx]
                # .copy() so mutating `predicted` below never touches the
                # shared prediction arrays of the other rows in this chunk.
                predicted = predicted_batch[row].copy()
                next_chose = next_chose_batch[row]
                next_predicted = next_predicted_batch[row]

                # Calculate at which output the price has actually been.
                pos = tup.a

                # Rewrite this value with the actual result value.
                predicted[pos] = self.normalize_reward(tup.r) + \
                                 (self.gamma * next_predicted[next_chose])

                batch_masks[i][pos] = 1

                # If we have a relative action in the end and it was used, update the corresponding absolute action as well
                opp_relative = int((tup.s[0][1] + 0.5) * self.num_outputs) - 2
                if self.use_relative and (pos == self.num_outputs - 1) and opp_relative >= 0:
                    predicted[opp_relative] = predicted[pos]
                    batch_masks[i][opp_relative] = 1

                batch_x[i] = tup.s[0]
                batch_y[i] = predicted
                batch_weights[i] = weight
                batch_indexes[i] = idx

                i += 1

            if chunk_size == BATCH_SIZE:
                loss, loss_per_tuple = self.fit_to(batch_x, batch_y, batch_weights, batch_masks)
                losses.append(loss)
                for j, l in enumerate(loss_per_tuple):
                    loss_updates[batch_indexes[j]] = l
            else:
                # Leftover partial chunk at the end of an epoch (only reached
                # when len(tuples) is not an exact multiple of BATCH_SIZE --
                # not the case for the project's current sample_size=512 /
                # BATCH_SIZE=32, so this branch is untested by
                # test_dqn_equivalence.py, and is NOT exercised on the
                # laptop). Reproduced exactly as the pre-existing original
                # code (including its off-by-one: it drops the very last
                # sample of the leftover instead of fitting on it, and would
                # call fit_to() with an EMPTY batch -- likely erroring inside
                # Keras -- if the leftover is exactly 1 sample). This is a
                # pre-existing quirk, not something introduced by this
                # performance fix, and is intentionally left as-is rather
                # than silently fixed outside this fix's scope. Flag for
                # phase 3: if a hyperparameter search ever samples a
                # store/sample_size that is not a multiple of BATCH_SIZE (32),
                # this needs revisiting.
                i = chunk_size - 1
                loss, loss_per_tuple = self.fit_to(batch_x[:i], batch_y[:i], batch_weights[:i], batch_masks[:i])
                losses.append(loss)
                for j, l in enumerate(loss_per_tuple):
                    loss_updates[batch_indexes[j]] = l

        self.losses.append(sum(losses)/len(losses))

        self.eps *= self.decay
        if self.eps < self.min_eps:
            self.eps = self.min_eps

        return loss_updates

    def normalize_reward(self, r):
        return r / NORM_FACT

    def get_price(self, features):
        if np.random.uniform() < self.eps:
            self.log.append(False)
            return round(np.random.uniform(high=self.num_outputs - 1))
        else:
            self.log.append(True)
            predicted = self.predict_values(features)[0]
            return predicted
