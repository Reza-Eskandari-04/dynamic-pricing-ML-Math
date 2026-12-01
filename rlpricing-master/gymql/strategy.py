import math

import numpy as np

from .store import UniformStore, PrioritizedStore

# BUG FIX (not a compat fix -- pre-existing in the original code, found by
# actually running it): this file imported the real DQN network class from
# gymql.ql as `QLModel`, then immediately redefined a *different* class also
# named `QLModel` right below. In Python, that second definition silently
# shadows the import within this module. So `self.q = QLModel(...)` inside
# this class's own __init__ was recursively calling *itself* (this adapter
# class) instead of the actual network from gymql.ql -- passing its own
# num_features/num_prices ints where `env` was expected, which crashed with
# "'int' object has no attribute 'action_space'" the moment DQN was run.
# Renaming the import on this line fixes the shadowing.
from gymql.ql import QLModel as QNetworkModel


class QLModel(object):
    def __init__(self, _, env, **kwargs):
        self.num_prices = math.floor(env.action_space.n)
        self.num_features = env.observation_space.shape[0]
        self.q = QNetworkModel(self.num_features, self.num_prices, **kwargs)
        self.periodic_profits = []
        self.last_train = 0
        self.overall_eps = 0
        self.train_eps = kwargs.get("training_eps", 128)
        self.sample_size = kwargs.get("sample_size", 256)
        self.env = env
        store_p = kwargs.get("store_params", {})
        self.store = UniformStore(**store_p)\
            if kwargs.get("store_type", "uniform") == "uniform"\
            else PrioritizedStore(**store_p)

    def predict(self, obs):
        return [self.q.predict_values(self.normalize_state(np.asarray(obs)))], None

    def normalize_state(self, state):
        return (state / self.num_prices) - 0.5

    def learn(self, total_timesteps, log_interval, callback):
        state = self.normalize_state(self.env.reset())

        for i in range(0, total_timesteps):
            price = self.learn_single(state)
            last_state = state
            state, rewards, done, info = self.env.step([[price]])
            # COMPAT FIX (2026): env.step() on a (DummyVec-wrapped) env returns
            # rewards as a length-1 numpy array, not a scalar. Older NumPy
            # silently allowed assigning that into a single array slot
            # (predicted[pos] = ... in gymql/ql.py's train()); NumPy 2.x raises
            # "ValueError: setting an array element with a sequence" for it.
            # Extracting the scalar here (once, at the source) fixes that.
            rewards = float(np.asarray(rewards).reshape(-1)[0])
            state = self.normalize_state(state)
            self.store.store(last_state, price, rewards, state)
            if done:
                break
            if i % log_interval == 0:
                callback({'step': i, 'losses': self.q.losses}, {})

    def learn_single(self, features):
        if self.last_train % self.train_eps == 0 and self.overall_eps >= self.store.size:
            self.last_train = 0
            samples, indices, weights = self.store.get_sample(self.sample_size)
            updates = self.q.train(samples, weights)
            self.store.update_weights(indices, updates)
        price = self.q.get_price(features)
        self.last_train += 1
        self.overall_eps += 1
        return price

    def get_periodic_profits(self):
        return self.periodic_profits
