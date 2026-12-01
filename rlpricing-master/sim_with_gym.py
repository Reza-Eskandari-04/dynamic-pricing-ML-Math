import collections
import csv
import datetime
import json
import os
import sys
import psutil

import numpy as np
import matplotlib.pyplot as plt

# COMPAT FIX (2026): the old `stable_baselines` (v1, TensorFlow-1-only,
# deprecated) is replaced by `stable_baselines3` (actively maintained,
# PyTorch-based). See gymql/ql.py / environments/*.py for the other
# compatibility fixes this depends on (gymnasium API, numpy dtypes).
from stable_baselines3 import SAC, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from environments.oligopoly import OligopolyEnv
from randommodel import RandomModel
from simtools import update
from environments.duopoly import MarketEnv
from gymql.strategy import QLModel

def update_dict(d, u):
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = update(d.get(k, {}), v)
        else:
            d[k] = v
    return d

if len(sys.argv) > 1:
    files = sys.argv[1:]
else:
    files = ["gym_two_bound_short.json"]

files = ["gym_default.json"] + files

spec = {}
for file in files:
    with open(file) as json_file:
        loaded = json.load(json_file)
        update_dict(spec, loaded)

start_time = datetime.datetime.now()
start_time_s = start_time.strftime("%Y-%m-%d_%H-%M-%S")
exp_name = files[-1][:-5] + "_" + format(start_time_s)
os.makedirs("./experiments/{}".format(exp_name), exist_ok=True)  # COMPAT FIX: os.mkdir -> os.makedirs(exist_ok=True) (also creates ./experiments/ itself on a fresh checkout)

pid = os.getpid()
py = psutil.Process(pid)

models = {
    "sac": SAC,
    "ddpg": DDPG,
    "ql": QLModel,
    "random": RandomModel
}

# COMPAT FIX: stable_baselines3 takes the policy as a plain string ("MlpPolicy")
# instead of a per-algorithm policy class that had to be imported separately.
policies = {
    "sac": "MlpPolicy",
    "ddpg": "MlpPolicy",
    "ql": None,
    "random": None
}

env_types = {
    'oligopoly': OligopolyEnv,
    'duopoly': MarketEnv
}
env_cls = env_types.get(spec.get("gym_type", "duopoly"))


def adapt_model_params(model_name, model_params):
    """
    COMPAT FIX: the JSON configs (gym_sac.json, gym_ddpg.json) were written for
    stable_baselines (v1) and use a couple of keyword names/args that
    stable_baselines3 doesn't have. Only applied for sac/ddpg -- QLModel and
    RandomModel take the original spec["model_params"] unchanged, since those
    are our own classes with their own (still-valid) keyword names.
    """
    if model_name not in ("sac", "ddpg"):
        return model_params

    params = dict(model_params)

    # policy_kwargs.layers (stable_baselines v1) -> policy_kwargs.net_arch (stable_baselines3)
    policy_kwargs = params.get("policy_kwargs")
    if policy_kwargs and "layers" in policy_kwargs:
        policy_kwargs = dict(policy_kwargs)
        policy_kwargs["net_arch"] = policy_kwargs.pop("layers")
        params["policy_kwargs"] = policy_kwargs

    # random_exploration (stable_baselines v1) has no stable_baselines3 equivalent;
    # SB3 already does a random-action warmup via `learning_starts` instead.
    # We drop it rather than silently mis-map it to something else.
    if "random_exploration" in params:
        print("NOTE: dropping 'random_exploration={}' from model_params -- "
              "stable_baselines3 has no equivalent parameter; its built-in "
              "learning_starts warmup serves a similar purpose but is not "
              "the same mechanism.".format(params.pop("random_exploration")))

    return params


class StrategySnapshotCallback(BaseCallback):
    """
    COMPAT REWRITE (2026): replaces the original plain-function callback
    (callback(local_vars, global_vars)) for the stable_baselines3 code path
    only (sac/ddpg). stable_baselines3's training loop exposes a different set
    of local variables than stable_baselines v1 did (no 'step' or 'losses' key),
    so reaching into self.locals the old way is not viable. This uses the
    library's public, documented API (self.num_timesteps) instead, and
    preserves the original behaviour: writing periodic strategy snapshots to
    strategies_early.csv / strategies.csv and (optionally) a PNG plot every
    1000 steps. The QLModel (DQN) and RandomModel training paths do not go
    through stable_baselines3 at all and keep using the original plain-function
    `callback` below unchanged.
    """
    def __init__(self, exp_num, orig_env, strat_writer, strat_file,
                 early_strat_writer, early_strat_file, plot_strats, exp_name):
        super().__init__(verbose=0)
        self.exp_num = exp_num
        self.orig_env = orig_env
        self.strat_writer = strat_writer
        self.strat_file = strat_file
        self.early_strat_writer = early_strat_writer
        self.early_strat_file = early_strat_file
        self.plot_strats = plot_strats
        self.exp_name = exp_name

    def _snapshot(self, ref):
        data = []
        for p in range(1, 51):
            obs = np.asarray([[ref, p]])
            data.append(self.orig_env.fix_action(self.model.predict(obs)[0][0][0], p))
        return data

    def _on_step(self) -> bool:
        step = self.num_timesteps
        if step % 100 == 0 and 0 < step <= 10000:
            strat = self._snapshot(30)
            self.early_strat_writer.writerow([self.exp_num, step] + strat)
            self.early_strat_file.flush()

        if step % 1000 == 0 and step > 0:
            print("Storing intermediate strategy for exp. {} step {}".format(self.exp_num, step))
            strat = self._snapshot(30)
            if self.plot_strats:
                plt.plot(range(1, 51), strat, label="{}".format(30))
                plt.legend()
                plt.savefig("./experiments/{}/predictions_{}_{}.png".format(self.exp_name, self.exp_num, step))
                plt.close()
            self.strat_writer.writerow([self.exp_num, step] + strat)
            self.strat_file.flush()

        return True


with open("./experiments/{}/strategies.csv".format(exp_name), "w+") as strat_file, \
        open("./experiments/{}/strategies_early.csv".format(exp_name), "w+") as early_strat_file:
    def get_strategy(m, ref):
        data = []
        for p in range(1, 51):
            obs = np.asarray([[ref, p]])
            if spec["gym_type"] != "duopoly":
                obs = np.ones((1, len(spec["gym_params"]["comp_params"]))) * ref
                obs[0] = p
            data.append(orig_env.fix_action(m.predict(obs)[0][0][0], p))
        return data

    def plot_strategy(data, ref):
        plt.plot(range(1, 51), data, label="{}".format(ref))


    strat_writer = csv.writer(strat_file, delimiter=" ")
    early_strat_writer = csv.writer(early_strat_file, delimiter=" ")
    losses = []

    # Original plain-function callback: still used as-is for "ql" (QLModel) and
    # "random" (RandomModel), which are our own code and still call
    # callback({'step': i, 'losses': [...]}, {}) exactly like before -- nothing
    # about that contract changed, so nothing here needed to change either.
    def callback(local_vars, global_vars):
        global losses
        if local_vars['step'] % 100 == 0 and 0 < local_vars['step'] <= 10000:
            strat = get_strategy(model, 30)
            early_strat_writer.writerow([exp_num, local_vars['step']] + strat)
            early_strat_file.flush()

        if local_vars['step'] % 1000 == 0 and local_vars['step'] > 0:
            print("Storing intermediate strategy for exp. {} step {}".format(exp_num, local_vars['step']))
            strat = get_strategy(model, 30)
            if spec["plot_strats"]:
                plot_strategy(strat, 30)
                plt.legend()
                plt.savefig("./experiments/{}/predictions_{}_{}.png".format(exp_name, exp_num, local_vars['step']))
                plt.close()

            strat_writer.writerow([exp_num, local_vars['step']] + strat)
            strat_file.flush()

        if 'losses' in local_vars:
            losses = local_vars['losses']
        return True


    with open("./experiments/{}/conf.json".format(exp_name), "w+") as f:
        # Specs change, our backup doesnt!
        json.dump(spec, f, indent=2)

    for exp_num in range(0, spec["num_experiments"]):
        # COMPAT FIX: the old `with tf.Session() as sess:` wrapper gave the raw-TF
        # backends (TFQNetwork / old stable_baselines) a default TF1 graph session.
        # TensorFlow 2 runs eagerly and stable_baselines3 uses PyTorch, so no
        # session object is needed or valid here any more; the block below now
        # just runs directly (indentation kept flat instead of inside `with`).
        orig_env = env_cls(**spec["gym_params"])
        env = DummyVecEnv([lambda: orig_env])

        print("Start training exp. {}".format(exp_num))

        model_name = spec["model"]
        model_params = adapt_model_params(model_name, spec["model_params"])
        model = models.get(model_name)(policies.get(model_name), env, **model_params)

        if model_name in ("sac", "ddpg"):
            train_callback = StrategySnapshotCallback(
                exp_num, orig_env, strat_writer, strat_file,
                early_strat_writer, early_strat_file, spec["plot_strats"], exp_name,
            )
        else:
            train_callback = callback

        model.learn(total_timesteps=spec["train_timesteps"], log_interval=10, callback=train_callback)

        ep = 0

        orig_env.store_history("./experiments/{}/train_history_{}.json".format(exp_name, exp_num), losses=losses)
        print("Finish training exp. {}".format(exp_num))

        obs = env.reset()
        while ep < spec["eval_timesteps"]:
            ep += 1
            action, _states = model.predict(obs)
            obs, rewards, done, info = env.step(action)
            env.render()

        orig_env.display("Final eval result exp. {}".format(exp_num) + ": {}/{}")
        orig_env.store_history("./experiments/{}/eval_history_{}.json".format(exp_name, exp_num), losses=None)

        memoryUse = py.memory_info()[0] / 2. ** 30
        print('Mem before cleanup: ', memoryUse)
        env.reset()
        del model
        del env
        del orig_env
        memoryUse = py.memory_info()[0] / 2. ** 30
        print('Mem after cleanup: ', memoryUse)

print("Done with all experiments, file handles closed.")
