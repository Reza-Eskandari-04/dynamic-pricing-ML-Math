import json
from collections import namedtuple

import numpy as np
import collections


class CustomerSimulator(object):
    def __init__(self, params, factor=80):
        self.params = np.asarray(params)
        self.num_comps = 1
        self.factor = factor

    def get_lambda(self, length, a, p, r):
        features = np.array([
            1,
            (1 + ((1 if p < a else 0) + (1 if p <= a else 0)) / 2),
            a - p,
            self.num_comps,
            (a + p) / 2,
            a - r
        ])
        return (length * np.exp(np.dot(self.params, features)) / (
                1 + np.exp(np.dot(self.params, features)))) * self.factor

    def __call__(self, length, own_price, comp_price, ref_price):
        return np.random.poisson(self.get_lambda(length, own_price, comp_price, ref_price))


DEFAULT_PARAMS = [-3.89, -0.56, -0.01, 0.07, -0.03, 0]
DEFAULT_PARAMS_REF = [-3.89, -0.56, -0.01, 0.07, -0.03, -0.01]
DEFAULT_SIM = CustomerSimulator(DEFAULT_PARAMS)

history_fields = ['prices', 'sales', 'sales_first', 'sales_second', 'profits', 'metadata']
History = namedtuple('History', history_fields)


def get_history():
    return History([], [], [], [], [], [])


def update_ref(old_ref, price, w=0.9):
    return (old_ref * w) + ((1 - w) * price)


# COMPAT FIX (2026): observation dtype is now explicitly np.float32 (see
# environments/duopoly.py, oligopoly.py -- required by the gymnasium API that
# stable_baselines3 needs), so prices/profits computed from it are numpy
# scalars (np.float32/np.int64), which the standard json module cannot
# serialize on its own ("Object of type float32 is not JSON serializable").
# This encoder converts any numpy scalar to its native Python equivalent.
class _NumpyJSONEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def store_history(path, a_profits, b_profits, history_a, history_b, losses=None):
    data = {
        "a_profits": a_profits,
        "b_profits": b_profits,
        "a": history_a._asdict(),
        "b": history_b._asdict(),
        "losses": losses
    }
    with open(path, "w") as file:
        json.dump(data, file, cls=_NumpyJSONEncoder)


def store_oligopoly_history(path, histories):
    data = [
        a._asdict() for a in histories
    ]
    with open(path, "w") as file:
        json.dump(data, file, cls=_NumpyJSONEncoder)


def update(d, u):
    for k, v in u.items():
        # NOTE (compat fix, 2026): collections.Mapping was removed in Python 3.10+;
        # the ABC now lives in collections.abc. This function is called on every
        # JSON config merge in sim_with_gym.py, so this was breaking every run.
        if isinstance(v, collections.abc.Mapping):
            d[k] = update(d.get(k, {}), v)
        else:
            d[k] = v
    return d
