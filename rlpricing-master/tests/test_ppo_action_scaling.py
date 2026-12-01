"""
PPO action-scaling test (PPO extension, decision D2)
====================================================

The duopoly's continuous action space is Box(-24.5, 24.5), price = 25.5 +
action. SB3's PPO samples unsquashed Gaussian actions (initial standard
deviation 1) and only clips them, so on the raw box it would hardly explore
prices. PPO therefore acts in [-1, 1], mapped onto the box by gymnasium's
RescaleAction (experiment_api._agent_env). This test checks:

  1. the mapping: action -1 / -0.5 / 0 / +0.5 / +1 -> price 1 / 13.25 / 25.5 /
     37.75 / 50 (exactly, with the environment's own conversion);
  2. every other model sees the environment unchanged (no wrapper);
  3. why it is needed: the prices of PPO's first rollout (2,048 steps, before
     any update) cover the whole price range with rescaling, but only a few
     price units around 25.5 without it;
  4. the policy probe (strategy maps) uses the same mapping as env.step:
     for several competitor prices, the probed price equals the price the
     environment really charges for the same observation and action;
  5. the checkpoint evaluation uses the rescaled actions (its profit equals
     a hand-made rescaled evaluation and differs from an unscaled one);
  6. run_experiment itself (the code path of every pilot, tuning and Phase 5
     run): the PPO model is built on the [-1, 1] action space, and the prices
     of its final evaluation are exactly those of the trained policy mapped
     through RescaleAction (fixed-price scenario: the prices do not depend on
     random sales, so the evaluation can be replayed step by step);
  7. option (b) and comparability with SAC/DQN: the PPO environment
     (_agent_env) gives the agent reward = profit / 100, but the profit used by
     every metric is the unscaled profit of the environment
     (overall_profits_a) -- the same policy evaluated through _agent_env and
     through a plain action rescaling without reward scaling earns exactly the
     same profit, while the rewards differ by the factor 100.

Run (from the updated_rlpricing-master folder, about a minute):
    python tests/test_ppo_action_scaling.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

import experiment_api  # noqa: E402
from experiment_api import (load_config, ENV_TYPES, _agent_env, _policy_map, _evaluate_policy,  # noqa: E402
                            _isolated_rng)
from seeding import set_all_seeds  # noqa: E402

torch.set_num_threads(1)
SPEC = load_config(["gym_default.json", "gym_ppo.json", "gym_fixed.json"])
PARAMS = {k: v for k, v in SPEC["model_params"].items()}


def make_env():
    return ENV_TYPES["duopoly"](**SPEC["gym_params"])


def first_rollout_prices(rescale, seed=3):
    """Prices of PPO's first rollout (2,048 steps, no update yet) and the trained-for-one-rollout model."""
    set_all_seeds(seed, seed_torch=True)
    env = make_env()
    env.reset(seed=seed)
    agent_env = _agent_env("ppo", env) if rescale else env
    model = PPO("MlpPolicy", DummyVecEnv([lambda: agent_env]), **PARAMS)
    model.learn(total_timesteps=2048)
    return np.asarray(env.hist_a.prices[:2048], float), model, env


def main():
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # 1. mapping
    env = make_env()
    agent_env = _agent_env("ppo", env)
    space = agent_env.action_space
    prices = [float(env.fix_action(agent_env.action(np.array([a], dtype=np.float32))[0], 20.0))
              for a in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    check("1. mapping [-1, 1] -> prices", prices == [1.0, 13.25, 25.5, 37.75, 50.0]
          and float(space.low[0]) == -1.0 and float(space.high[0]) == 1.0,
          f"agent action space [{space.low[0]}, {space.high[0]}], prices {prices}")

    # 2. other models unchanged
    others = all(_agent_env(m, env) is env for m in ("sac", "ddpg", "ql", "random"))
    check("2. no wrapper for SAC, DDPG, DQN, random", others, "environment object passed through unchanged")

    # 3. exploration of the first rollout
    raw, _, _ = first_rollout_prices(rescale=False)
    scaled, model, env_s = first_rollout_prices(rescale=True)
    q_raw, q_scaled = np.percentile(raw, [5, 95]), np.percentile(scaled, [5, 95])
    check("3. first-rollout exploration", q_scaled[0] <= 5 and q_scaled[1] >= 45 and q_raw[1] - q_raw[0] < 10,
          f"5-95 % of prices: rescaled {q_scaled[0]:.2f}-{q_scaled[1]:.2f}, "
          f"raw box {q_raw[0]:.2f}-{q_raw[1]:.2f}")

    # 4. policy probe = what env.step charges
    probe = _policy_map(model, "ppo", env_s)
    agent_s = _agent_env("ppo", env_s)
    charged = []
    for c in (5.0, 20.0, 35.0, 50.0):
        obs = np.asarray([[30.0, c]], dtype=np.float32)
        action, _ = model.predict(obs, deterministic=True)
        env_s.price_b, env_s.ref_p = c, 30.0
        agent_s.step(np.asarray(action).reshape(-1))
        charged.append(float(env_s.hist_a.prices[-1]))
    probed = [probe["agent_prices"][int(c) - 1] for c in (5, 20, 35, 50)]
    check("4. policy probe = price charged by env.step", probed == charged,
          f"competitor 5/20/35/50 -> probe {probed}, charged {charged}")

    # 5. checkpoint evaluation uses the rescaled actions
    steps, eval_seed = 500, 10003
    got = _evaluate_policy(model, "ppo", ENV_TYPES["duopoly"], SPEC["gym_params"], steps, eval_seed)["profit_a_per_step"]

    def manual(rescale):
        with _isolated_rng("ppo", eval_seed):
            e = make_env()
            e.reset(seed=eval_seed)
            venv = DummyVecEnv([lambda: _agent_env("ppo", e) if rescale else e])
            obs = venv.reset()
            for _ in range(steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, _, _ = venv.step(action)
        return float(e.overall_profits_a) / steps
    m_scaled, m_raw = manual(True), manual(False)
    check("5. checkpoint evaluation rescales the actions", got == m_scaled and got != m_raw,
          f"evaluation {got:.4f}, hand-made rescaled {m_scaled:.4f}, unscaled {m_raw:.4f}")

    # 6. the run_experiment path: model built on [-1, 1]; final-evaluation prices = rescaled policy
    captured = {}
    original_init = PPO.__init__

    def recording_init(self, policy, env, *args, **kwargs):
        captured["space"], captured["model"] = env.action_space, self
        original_init(self, policy, env, *args, **kwargs)
    PPO.__init__ = recording_init
    try:
        res = experiment_api.run_experiment(["gym_ppo.json", "gym_fixed.json"], seed=5, train_timesteps=4096,
                                            eval_timesteps=200, track_learning_curve=False, probe_policy=True)
    finally:
        PPO.__init__ = original_init
    model6 = captured["model"]

    def replay(rescale):
        e = make_env()
        venv = DummyVecEnv([lambda: _agent_env("ppo", e) if rescale else e])
        obs = venv.reset()
        for _ in range(100):
            action, _ = model6.predict(obs, deterministic=True)
            obs, _, _, _ = venv.step(action)
        return [float(p) for p in e.hist_a.prices[:100]]
    final_prices = res["eval_prices"]["trajectory_agent"]
    space = captured["space"]
    check("6. run_experiment: model on [-1, 1], final evaluation = rescaled policy",
          float(space.low[0]) == -1.0 and float(space.high[0]) == 1.0
          and final_prices == replay(True) and final_prices != replay(False),
          f"action space [{space.low[0]}, {space.high[0]}], first final-evaluation prices "
          f"{[round(p, 2) for p in final_prices[:4]]} (unscaled replay would give "
          f"{[round(p, 2) for p in replay(False)[:4]]})")

    # 7. comparability: every reported profit is the unscaled profit read from the environment
    #    (overall_profits_a); a training-reward transformation (e.g. reward / 100) changes the reward the
    #    agent sees, never the evaluated profit. Same policy, same evaluation seed, with and without it.
    from gymnasium.wrappers import RescaleAction

    def evaluate(scaled):
        with _isolated_rng("ppo", 10005):
            e = make_env()
            e.reset(seed=10005)
            wrapped = _agent_env("ppo", e) if scaled else RescaleAction(e, -1.0, 1.0)
            venv = DummyVecEnv([lambda: wrapped])
            obs, rewards = venv.reset(), 0.0
            for _ in range(500):
                action, _ = model6.predict(obs, deterministic=True)
                obs, r, _, _ = venv.step(action)
                rewards += float(r[0])
        return float(e.overall_profits_a), rewards
    plain, scaled = evaluate(False), evaluate(True)
    check("7. training reward = profit / 100, reported profit = unscaled environment profit",
          # (the profit counters must be identical; the rewards are float32 in the VecEnv, hence the tolerance)
          plain[0] == scaled[0] and abs(plain[1] - plain[0]) < 1e-5 * plain[0]
          and abs(scaled[1] * 100 - plain[1]) < 1e-5 * plain[1],
          f"overall_profits_a {plain[0]:.2f} vs {scaled[0]:.2f}; rewards seen by the agent {plain[1]:.2f} "
          f"vs {scaled[1]:.4f} (x100 = {scaled[1] * 100:.2f})")

    print("\nOverall:", "PASS" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
