# rlpricing (modernized) + PPO

Environments and toolkit to evaluate RL algorithms for dynamic pricing in a
duopoly. Based on the original code of Kastius & Schlosser (2020), *Dynamic
pricing under competition using reinforcement learning*, ported to current
libraries and extended with PPO.

- **Stack:** gymnasium + stable-baselines3 (PyTorch) for SAC / DDPG / PPO,
  TensorFlow/Keras for the custom DQN (`gymql/`).
- **Changes vs. the 2020 code:** see `CHANGES_FA.md` (Persian).

## Install

Python 3.11+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Linux, CPU-only machines:** run `pip uninstall -y triton` after installing,
otherwise torch can crash (segfault) when the SB3 model is built. Not needed
on Windows. `optuna` / `scipy` in `requirements.txt` are only used by the
hyperparameter-tuning code, which is not part of this folder.

## Run PPO

`experiment_api.run_experiment` trains one agent against one competitor
scenario and returns a result dict (no files are written). `gym_default.json`
is merged in automatically.

```bash
python -c "from experiment_api import run_experiment; r = run_experiment(['gym_ppo.json', 'gym_fixed.json'], seed=1, train_timesteps=20000, eval_timesteps=5000); print(r['profit_a_per_step'])"
```

| Argument | Meaning |
|---|---|
| `['gym_ppo.json', <scenario>]` | algorithm config + competitor scenario |
| `seed` | seeds random / numpy / torch / env |
| `train_timesteps` | training steps (default in `gym_ppo.json`: 500,000) |
| `eval_timesteps` | evaluation steps after training |

Competitor scenarios: `gym_fixed.json` (fixed price 20),
`gym_two_bound_short.json` (two-bound 25/45), `gym_random.json` (random price
10-50). Replace `gym_ppo.json` with `gym_sac.json` or `gym_ql_nice.json` to
run SAC or DQN on the same scenario.

Main result keys: `profit_a` (agent profit during evaluation), `profit_b`
(competitor), `profit_a_per_step`, `train_seconds`, `learning_curve`.

## PPO implementation notes

- SB3 `PPO`, `MlpPolicy`, network 3 x 128 (`gym_ppo.json`), other
  hyperparameters at SB3 defaults; gamma comes from `gym_default.json`.
- The agent acts in [-1, 1], mapped linearly onto the price box (-1 -> price 1,
  0 -> 25.5, +1 -> 50) with gymnasium's `RescaleAction` (`_agent_env`).
- Training reward for PPO only = profit / 100 (fixed preprocessing, not
  tuned). All reported profits are the unscaled environment profits, so PPO
  results are on the same scale as SAC / DQN.
- Evaluation is deterministic (mean action of the Gaussian policy).

## Test

```bash
python tests/test_ppo_action_scaling.py
```

Checks the action mapping, the reward scaling and that reported profits are
unscaled (about a minute on CPU; ends with `Overall: PASS`).

## Legacy scripts

`sim_with_gym.py`, `sim_double.py` and the `plot_*` / `simulate_*` scripts are
the original command-line tools, ported to the new libraries. `sim_with_gym.py`
supports SAC / DDPG / DQN only; use `experiment_api.py` for PPO.
