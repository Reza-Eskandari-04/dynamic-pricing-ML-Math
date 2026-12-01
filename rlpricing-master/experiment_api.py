"""
experiment_api.py (فاز ۱)
==========================

رابط تابعی برای اجرای یک آزمایش کامل: ساخت محیط + مدل، آموزش، ارزیابی، و
بازگرداندن یک دیکشنری نتیجه. منطق از sim_with_gym.py استخراج شده (نه
import شده -- sim_with_gym.py یک اسکریپت است، نه ماژول قابل import، پس
importش هر بار همان کاری را می‌کند که اجرای مستقیمش می‌کند: خواندن sys.argv،
ساختن پوشه، و غیره). sim_with_gym.py برای سازگاری با قبل کاملاً دست‌نخورده
باقی می‌ماند.

سه تفاوت رفتاری تأییدشده نسبت به sim_with_gym.py (هر سه، فاز ۱):
  - م۲: قبل از ساخت محیط/مدل، seed برای random/numpy/tensorflow/torch/env
    تنظیم می‌شود (seeding.set_all_seeds) اگر seed داده شده باشد.
  - م۳: در حلقه‌ی ارزیابی، برای مدل SAC از deterministic=True استفاده
    می‌شود (sim_with_gym.py هنوز پیش‌فرض SB3 یعنی deterministic=False را
    دارد -- عمداً دست‌نخورده، چون آن فایل صرفاً برای اجراهای دستی/قدیمی نگه
    داشته شده، نه برای فاز ۳ به بعد).
  - هیچ فایلی روی دیسک نوشته نمی‌شود (نه CSV استراتژی، نه PNG، نه
    conf.json) -- چون در فاز ۳/۴ این تابع صدها بار در یک study فراخوانی
    می‌شود؛ نوشتن فایل برای هرکدام هم کند است و هم غیرضروری. اگر تحلیل
    استراتژی لازم شد، sim_with_gym.py همچنان برای آن در دسترس است.

سه سناریو و دو config پایه (فاز ۱، بند ۵) از قبل به‌عنوان فایل‌های config
مستقل در ریشه‌ی پروژه وجود داشتند و تغییری نکردند؛ SCENARIOS/BASE_CONFIGS
زیر فقط این نگاشت را صریح ثبت می‌کند.

PPO extension (2026-10, docs/handoff/HANDOFF_PPO_fANOVA.md): a third
algorithm, PPO from stable-baselines3 ("ppo", base config gym_ppo.json), runs
through the same function. The seeding, callback, RNG-isolation and
evaluation branches that used to check `model_name in ("sac", "ddpg")` or
`model_name == "sac"` now use the tuples SB3_MODELS / DETERMINISTIC_EVAL
below, which contain the old models with the same meaning, so SAC, DDPG, DQN
and the random agent behave exactly as before (_adapt_model_params is left
as it was: gym_ppo.json needs no translation).
PPO-specific: deterministic evaluation (mean action), actions rescaled to
[-1, 1] (_agent_env), the last checkpoint taken at exactly train_timesteps,
and the number of steps really trained recorded (see run_experiment).
"""
import json
import random
import time
from contextlib import contextmanager

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from environments.oligopoly import OligopolyEnv
from environments.duopoly import MarketEnv
from simtools import update as merge_dicts
from seeding import set_all_seeds


def _get_model_class(model_name):
    """
    کلاس مدل را فقط وقتی که واقعاً لازم است import می‌کند (نه در ابتدای
    فایل مثل sim_with_gym.py).

    دلیل عملکردی است: چون experiment_api.py قرار است در فاز ۳/۴ صدها بار
    در یک پردازش طولانی (یک study کامل Optuna) صدا زده شود، سبک نگه‌داشتن
    importها اینجا مهم‌تر از sim_with_gym.py (که فقط یک بار در هر اجرای
    اسکریپت import می‌شود) است -- یک study که فقط با یک الگوریتم کار
    می‌کند (طبق طراحی فاز ۳: run_study.py --algo ...)، هرگز کتابخانه‌ی
    الگوریتم دیگر را بارگذاری نمی‌کند.

    نکته‌ی جانبی از تست این فایل: حین اجرای هر ۴ مدل پشت‌سرهم در یک پردازش،
    یک‌بار با segmentation fault مواجه شدیم. بررسی نشان داد این ربطی به
    هم‌زیستی TensorFlow/PyTorch یا import تنبل نداشت -- همان مشکل triton
    است که از قبل در requirements.txt این پروژه مستند شده (نصب پیش‌فرض
    torch روی Linux، triton را هم نصب می‌کند که در محیط CPU-only کرش
    می‌کند). با `pip uninstall -y triton` مشکل در sandbox این فایل کاملاً
    برطرف شد -- طبق یادداشت خودِ requirements.txt و تأیید فاز ۰ روی
    سخت‌افزار واقعی، این مشکل مخصوص Linux است و روی ویندوز (سخت‌افزار رضا)
    انتظار نمی‌رود پیش بیاید.
    """
    if model_name == "sac":
        from stable_baselines3 import SAC
        return SAC
    if model_name == "ddpg":
        from stable_baselines3 import DDPG
        return DDPG
    if model_name == "ppo":
        from stable_baselines3 import PPO
        return PPO
    if model_name == "ql":
        from gymql.strategy import QLModel
        return QLModel
    if model_name == "random":
        from randommodel import RandomModel
        return RandomModel
    raise ValueError("Unknown model: {}".format(model_name))


# COMPAT: عیناً از sim_with_gym.py -- stable_baselines3 پالیسی را با یک
# رشته‌ی ساده می‌گیرد، نه کلاس جدا مثل stable_baselines نسخه‌ی ۱.
POLICIES = {
    "sac": "MlpPolicy",
    "ddpg": "MlpPolicy",
    "ppo": "MlpPolicy",
    "ql": None,
    "random": None,
}

ENV_TYPES = {
    "oligopoly": OligopolyEnv,
    "duopoly": MarketEnv,
}

# سه سناریوی تأییدشده (نقشه‌ی راه، فاز ۱ بند ۵؛ بنچمارک/طرح BO)
SCENARIOS = {
    "fixed": "gym_fixed.json",                # رقیب با قیمت ثابت p=20
    "two_bound": "gym_two_bound_short.json",   # رقیب two-bound قابل‌استثمار 25/45
    "random": "gym_random.json",               # رقیب با قیمت تصادفی 10-50
}

# دو config پایه‌ی مدل (نقشه‌ی راه، فاز ۱ بند ۵)
BASE_CONFIGS = {
    "dqn": "gym_ql_nice.json",
    "sac": "gym_sac.json",
    "ppo": "gym_ppo.json",     # PPO extension: SB3 defaults + project-wide gamma 0.9 and net 3 x 128
}

SNAPSHOT_EVERY = 1000  # فاصله‌ی ثبت منحنی یادگیری، بر حسب گام آموزش

# PPO extension: the model families of stable-baselines3. These tuples replace
# the former checks `model_name in ("sac", "ddpg")` and `model_name == "sac"`;
# for every model that existed before, each branch is exactly the old one.
SB3_MODELS = ("sac", "ddpg", "ppo")
# deterministic evaluation = the mean action of the Gaussian policy: SAC
# (decision M3) and PPO (decision Q1 of the extension). DDPG's policy is
# deterministic anyway; it keeps the library default argument, as before.
DETERMINISTIC_EVAL = ("sac", "ppo")
# models whose agent acts in [-1, 1] instead of Box(-24.5, 24.5) (decision D2, see _agent_env)
RESCALED_ACTION = ("ppo",)
# on-policy models that collect whole rollouts of n_steps steps (see run_experiment)
ROLLOUT_MODELS = ("ppo",)
# PPO extension (option (b), decided by Reza on 2026-10-17 before any official PPO run): the TRAINING reward
# of PPO is the profit divided by 100 -- a fixed preprocessing step, never tuned. Reason: SB3's PPO clips one
# gradient norm over actor and critic together; with raw profits the critic's value loss owns that norm
# (actor share 0.014 % vs 60 % with profit / 100, results/ppo_reward_diagnostic). Only the reward the agent
# learns from changes: every evaluation reads the unscaled profit of the environment (overall_profits_a),
# so PPO results stay on exactly the scale of SAC/DQN (tests/test_ppo_action_scaling.py, check 7).
REWARD_SCALE = {"ppo": 0.01}


def _agent_env(model_name, env):
    """
    PPO extension (decision D2): the environment as the agent sees it.

    The duopoly's continuous action space is Box(-24.5, 24.5) (price = 25.5 +
    action, environments/duopoly.py, ContinuousSpaceHandler). SAC squashes its
    actions with tanh and rescales them onto this box itself, so it explores
    the whole price range. SB3's PPO uses an unsquashed Gaussian policy
    (initial standard deviation 1) and only clips its actions to the box: on
    the raw box its first actions would stay within about +-1 price unit of
    25.5. For PPO the agent therefore acts in [-1, 1], mapped linearly onto
    the box by gymnasium's RescaleAction wrapper (-1 -> price 1, 0 -> 25.5,
    +1 -> 50). This is standard preprocessing (the SB3 documentation
    recommends a normalized action space), not a tuned hyperparameter. The
    same wrapper is used for training, checkpoint evaluations, the final
    evaluation and the policy probe. Every other model gets `env` unchanged.

    Option (b) (see REWARD_SCALE): inside the action rescaling, PPO's reward is
    multiplied by REWARD_SCALE["ppo"] = 0.01. The profit counters of the
    environment (overall_profits_a/b), which every metric reads, are untouched.
    """
    if model_name in RESCALED_ACTION:
        from gymnasium.wrappers import RescaleAction, TransformReward
        inner = env
        if model_name in REWARD_SCALE:
            scale = REWARD_SCALE[model_name]
            inner = TransformReward(env, lambda r: r * scale)
        return RescaleAction(inner, -1.0, 1.0)
    return env


def _adapt_model_params(model_name, model_params):
    """
    COMPAT FIX -- عیناً از sim_with_gym.py کپی شده (توضیح کامل آنجا):
    stable_baselines3 چند نام/آرگومان کلیدواژه‌ی متفاوت از نسخه‌ی ۱ دارد.
    فقط برای sac/ddpg اعمال می‌شود؛ QLModel و RandomModel کلاس‌های خودمان
    هستند و همان model_params خام را می‌گیرند.
    """
    # PPO extension: intentionally NOT applied to "ppo" -- gym_ppo.json is
    # written in the SB3 format already (net_arch, no random_exploration).
    if model_name not in ("sac", "ddpg"):
        return model_params

    params = dict(model_params)

    policy_kwargs = params.get("policy_kwargs")
    if policy_kwargs and "layers" in policy_kwargs:
        policy_kwargs = dict(policy_kwargs)
        policy_kwargs["net_arch"] = policy_kwargs.pop("layers")
        params["policy_kwargs"] = policy_kwargs

    params.pop("random_exploration", None)

    return params


def load_config(config_files):
    """
    config_files به ترتیب merge می‌شوند (فایل آخر برنده‌ی تداخل کلید است)،
    دقیقاً مثل simtools.update که sim_with_gym.py استفاده می‌کند. این تابع
    "gym_default.json" را خودش اضافه نمی‌کند -- آن کار run_experiment را
    انجام می‌دهد؛ load_config جدا نگه داشته شده تا تست‌ها هم بتوانند مستقیم
    از آن استفاده کنند.
    """
    spec = {}
    for file in config_files:
        with open(file) as f:
            merge_dicts(spec, json.load(f))
    return spec


def _make_learning_curve_callback(model_name, orig_env, learning_curve,
                                  checkpoint_every=None, on_checkpoint=None, extra_checkpoints=None,
                                  max_step=None):
    """
    یک callback برمی‌گرداند که هر SNAPSHOT_EVERY گام، سود تجمعی عامل
    (orig_env.overall_profits_a) را در learning_curve ثبت می‌کند. دو شکل
    متفاوت لازم است چون sac/ddpg (stable_baselines3) یک BaseCallback
    می‌خواهند، و ql/random همان callback تابعی قدیمی
    (callback(local_vars, global_vars)) را می‌خواهند -- دقیقاً مثل
    sim_with_gym.py.

    Phase 2 addition: if checkpoint_every is set, on_checkpoint(steps_done)
    is also called every checkpoint_every training steps (checkpoint
    evaluation, see _evaluate_policy). learning_curve may be None when only
    checkpoints are wanted. With checkpoint_every=None the behaviour is
    exactly the phase-1 behaviour.

    Phase 5 addition: extra_checkpoints = optional set of step counts at which
    on_checkpoint is ALSO called, exactly when that many training steps are
    completed (see run_experiment, argument extra_checkpoints).

    PPO extension: PPO is a stable-baselines3 model too. SB3 calls _on_step
    after every single environment step, also while an on-policy algorithm
    collects its rollout, and num_timesteps counts environment steps, so PPO's
    checkpoints also fire at exact step counts. max_step (set for PPO only):
    steps beyond it -- the end of the last rollout, after train_timesteps --
    record nothing (no checkpoint, no learning-curve point).
    """
    extra = set(int(x) for x in (extra_checkpoints or ()))
    if model_name in SB3_MODELS:
        # Import محلی و عمدی -- به همان دلیل _get_model_class: پرهیز از
        # بارگذاری stable_baselines3/torch در پردازش‌هایی که فقط DQN/random
        # اجرا می‌کنند.
        from stable_baselines3.common.callbacks import BaseCallback

        class _Callback(BaseCallback):
            def _on_step(self):
                step = self.num_timesteps
                if max_step is not None and step > max_step:
                    return True               # PPO: overshoot of the last rollout, not recorded
                if learning_curve is not None and step % SNAPSHOT_EVERY == 0 and step > 0:
                    learning_curve.append((step, orig_env.overall_profits_a))
                # num_timesteps = number of environment steps completed so far
                if checkpoint_every and step % checkpoint_every == 0 and step > 0:
                    on_checkpoint(step)
                elif step in extra:           # (a regular checkpoint at the same step is enough)
                    on_checkpoint(step)
                return True

        return _Callback()

    def _callback(local_vars, global_vars):
        step = local_vars.get("step", 0)
        if learning_curve is not None and step % SNAPSHOT_EVERY == 0 and step > 0:
            learning_curve.append((step, orig_env.overall_profits_a))
        # QLModel.learn() calls the callback right after step index `step`
        # (0-based), i.e. when step + 1 training steps have been completed.
        if checkpoint_every and step % checkpoint_every == 0 and step > 0:
            on_checkpoint(step + 1)
        if step + 1 in extra:
            on_checkpoint(step + 1)
        return True

    return _callback


@contextmanager
def _isolated_rng(model_name, eval_seed):
    """
    Phase 2: runs the enclosed block with its own fixed random-number streams
    and restores the training streams afterwards.

    Why: the market simulation (customer arrivals, random competitor) draws
    from numpy's *global* RNG, the same one training uses. Without isolation,
    every checkpoint evaluation would consume random numbers and change the
    rest of the training run. With it, training is bit-for-bit identical
    with or without checkpoint evaluations (verified by
    tests/test_checkpoint_isolation.py), and every checkpoint of a run is
    evaluated on the same random customer/competitor sequence (common random
    numbers), which lowers the noise when comparing checkpoints.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = None
    if model_name in SB3_MODELS:
        import torch
        torch_state = torch.get_rng_state()
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        if torch_state is not None:
            import torch
            torch.set_rng_state(torch_state)


def _evaluate_policy(model, model_name, env_cls, gym_params, num_steps, eval_seed):
    """
    Phase 2: evaluates the current policy on a *fresh, separate* copy of the
    market (the training environment is not touched), for num_steps steps.

    - DQN: greedy action (no exploration) -- same as the final evaluation.
    - SAC: deterministic=True (decision م3) -- same as the final evaluation.
    - PPO: deterministic=True (mean action), actions rescaled exactly as in
      training (_agent_env) -- same as the final evaluation.
    The environment is built inside _isolated_rng because building a
    competitor strategy itself draws a random number (strategies/strategy.py).

    Returns profit per step of the agent (a) and the competitor (b).
    """
    if model_name == "random":
        raise ValueError("Checkpoint evaluation is not supported for the random model "
                         "(it does not learn, and it samples from the training env's action space).")
    start = time.time()
    with _isolated_rng(model_name, eval_seed):
        eval_env = env_cls(**gym_params)
        eval_env.reset(seed=eval_seed)
        agent_env = _agent_env(model_name, eval_env)     # = eval_env itself for every model but PPO
        vec_env = DummyVecEnv([lambda: agent_env])
        obs = vec_env.reset()
        for _ in range(num_steps):
            if model_name in SB3_MODELS:
                action, _ = model.predict(obs, deterministic=(model_name in DETERMINISTIC_EVAL))
            else:
                action, _ = model.predict(obs)
            obs, _, _, _ = vec_env.step(action)
    return {
        "profit_a_per_step": float(eval_env.overall_profits_a) / num_steps,
        "profit_b_per_step": float(eval_env.overall_profits_b) / num_steps,
        "seconds": time.time() - start,
    }


def _policy_map(model, model_name, env, ref_price=30.0, competitor_prices=None):
    """
    Phase 5: the learned strategy as a function of the competitor price.

    For every competitor price c (default 1, 2, ..., 50) the policy is asked
    for its action in the state [reference price, c] -- the same greedy /
    deterministic action as in the evaluations -- and the action is turned
    into a price with the environment's own conversion (env.fix_action).
    Nothing is stepped: the environment and its profit counters are untouched.
    PPO: the policy's action in [-1, 1] is first mapped onto the environment's
    action box by the same RescaleAction mapping that env.step uses in
    training and evaluation (_agent_env).
    """
    if competitor_prices is None:
        competitor_prices = [float(c) for c in range(1, 51)]
    agent_env = _agent_env(model_name, env)              # = env itself for every model but PPO
    agent_prices = []
    for c in competitor_prices:
        obs = np.asarray([[ref_price, c]], dtype=np.float32)
        if model_name in SB3_MODELS:
            action, _ = model.predict(obs, deterministic=(model_name in DETERMINISTIC_EVAL))
            action = np.asarray(action).reshape(-1)       # shape (1, 1) -> (1,)
            if agent_env is not env:                       # PPO: [-1, 1] -> the environment's box
                action = agent_env.action(action)
            a = action[0]
        else:
            action, _ = model.predict(obs)
            a = action[0][0]    # QLModel: [(greedy action index, Q-values)], as env.step receives it
        agent_prices.append(float(env.fix_action(a, c)))
    return {"ref_price": float(ref_price), "competitor_prices": [float(c) for c in competitor_prices],
            "agent_prices": agent_prices}


def _price_summary(agent_prices, competitor_prices, trajectory_steps=100):
    """
    Phase 5: compact description of the prices of one evaluation period.

    agent_prices[t] is the agent's price in step t and competitor_prices[t]
    the competitor's reaction to it (both from the environment's history).
    Stored: summary statistics, histograms with bins of width 1 on [1, 51),
    the joint distribution of (competitor price seen, agent price) on the
    same integer bins -- sparse, as {"c|a": count} -- and the first
    trajectory_steps prices for trajectory plots. The full 20,000-step
    history is not stored (it would make every result file ~100x larger).
    """
    a = np.asarray(agent_prices, dtype=float)
    b = np.asarray(competitor_prices, dtype=float)
    if len(a) == 0:
        return None
    edges = np.arange(1.0, 52.0, 1.0)
    # competitor price SEEN by the agent in step t = the reaction of step t-1
    # (the start state of the evaluation is 30, see MarketEnv.reset)
    seen = np.concatenate([[30.0], b[:-1]])
    joint = {}
    for c, p in zip(np.clip(np.floor(seen), 1, 50).astype(int), np.clip(np.floor(a), 1, 50).astype(int)):
        key = f"{c}|{p}"
        joint[key] = joint.get(key, 0) + 1
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {
        "steps": int(len(a)),
        "agent_mean": float(a.mean()), "agent_std": float(a.std()),
        "agent_quantiles_5_25_50_75_95": [float(x) for x in q],
        "competitor_mean": float(b.mean()),
        "share_agent_at_least_45": float(np.mean(a >= 45.0)),
        "share_agent_below_competitor_seen": float(np.mean(a < seen)),
        "hist_edges": [float(e) for e in edges],
        "agent_hist": [int(x) for x in np.histogram(a, bins=edges)[0]],
        "competitor_hist": [int(x) for x in np.histogram(b, bins=edges)[0]],
        "joint_seen_competitor_agent": joint,
        "trajectory_agent": [float(x) for x in a[:trajectory_steps]],
        "trajectory_competitor": [float(x) for x in b[:trajectory_steps]],
    }


def run_experiment(config_files, seed=None, train_timesteps=None, eval_timesteps=None,
                    track_learning_curve=True, checkpoint_every=None,
                    checkpoint_eval_steps=5000, eval_seed=None, probe_policy=False,
                    extra_checkpoints=None):
    """
    یک آزمایش کامل (یک اجرا) را انجام می‌دهد و یک دیکشنری نتیجه برمی‌گرداند.

    Args:
        config_files: لیستی از مسیر فایل‌های json (به ترتیب merge). این
            تابع خودش "gym_default.json" را در ابتدای لیست اضافه می‌کند --
            لازم نیست دستی اضافه شود. مثال:
            run_experiment(["gym_sac.json", "gym_fixed.json"], seed=1)
        seed: عدد صحیح یا None. اگر داده شود، پیش از ساخت محیط/مدل، تمام
            منبع‌های تصادفی‌بودن (م۲) با آن seed تنظیم می‌شوند و
            env.reset(seed=seed) هم صدا زده می‌شود.
        train_timesteps / eval_timesteps: اگر داده شوند، مقدار هم‌نام را در
            config نهایی override می‌کنند (برای فاز ۳ که train_steps را
            صریح به run_experiment می‌دهد نه از فایل config).
        track_learning_curve: اگر True (پیش‌فرض)، سود تجمعی عامل طی آموزش
            را هر SNAPSHOT_EVERY گام ثبت می‌کند. برای اجراهای پرتعداد فاز
            ۴/۵ (که فقط عدد نهایی لازم است) False کردنش سریع‌تر است.
            برای مدل "random"، همیشه خالی می‌ماند (RandomModel.learn هیچ
            callback‌ای صدا نمی‌زند).

    Returns (dict):
        model_name, seed, train_timesteps, eval_timesteps: بازتاب ورودی‌ها.
        profit_a, profit_b: سود کل عامل/رقیب طی *فقط* دوره‌ی ارزیابی (نه
            آموزش) -- env.reset() قبل از ارزیابی این شمارنده‌ها را صفر
            می‌کند، دقیقاً مثل sim_with_gym.py.
        profit_a_per_step: profit_a / eval_timesteps -- معیار هدف BO (فاز ۳).
        train_seconds, eval_seconds: زمان واقعی صرف‌شده (ثانیه).
        learning_curve: لیست (step, profit_a_تجمعی) یا None.

    Phase 2 additions (all optional; with the defaults the behaviour and the
    result are exactly the phase-1 ones):
        checkpoint_every: if set (e.g. 10000), the policy is evaluated every
            checkpoint_every training steps and once more at the end of
            training, on a separate copy of the market, for
            checkpoint_eval_steps steps (see _evaluate_policy). Training
            itself is not affected (see _isolated_rng).
        eval_seed: random seed of the checkpoint evaluations. Default:
            10000 + seed, so that DQN and SAC runs with the same seed are
            evaluated on the same random customer/competitor sequence.
        Extra result keys: "checkpoints" (list of dicts with step,
            profit_a_per_step, profit_b_per_step, seconds, or None),
            "checkpoint_eval_steps", "checkpoint_seconds" (total time spent
            in checkpoint evaluations, included in train_seconds).

    Phase 5 additions (optional; with the defaults nothing changes):
        extra_checkpoints: list of step counts at which an additional
            checkpoint evaluation is made EXACTLY when that many steps are
            completed. Needed for DQN: its regular checkpoints are recorded
            one step after the round number (e.g. 40,001), while a run that
            ENDS at 40,000 steps is evaluated at exactly 40,000. With
            extra_checkpoints=[40000] a 150,000-step run also contains the
            evaluation of the policy after exactly 40,000 steps, i.e. the
            last checkpoint of a Phase 4 trial. For SAC the regular
            checkpoints are already exact (no extra evaluation is added).
            Like all checkpoint evaluations, this does not change training.
        probe_policy: if True, two descriptions of the learned pricing
            strategy are added, both computed AFTER the final evaluation, so
            the final evaluation and every number above stay exactly the same
            (verified by tests/test_phase5_equivalence.py):
            "policy_map": the agent's price for every competitor price
                1, 2, ..., 50 at reference price 30 (the strategy plots of
                the paper, see sim_with_gym.py);
            "eval_prices": what the agent actually did during the final
                evaluation (see _price_summary).

    PPO extension (only for model "ppo"; nothing changes for the other models):
        PPO is on-policy: learn() collects whole rollouts of n_steps steps and
        updates the policy after each rollout, so it trains up to n_steps - 1
        steps beyond train_timesteps (e.g. 151,552 steps for 150,000 with
        n_steps = 2048) and makes one more update at the end. The
        checkpoints are not affected: they fire at exact step counts, and the
        last one is always taken at exactly train_timesteps (it is added as an
        extra checkpoint), i.e. it evaluates the policy after the last update
        completed by then; nothing (no checkpoint, no learning-curve point)
        is recorded after train_timesteps. The final evaluation uses the
        policy after the end-of-rollout update. Extra result key "train_timesteps_collected" =
        environment steps really collected in training.
    """
    all_files = ["gym_default.json"] + list(config_files)
    spec = load_config(all_files)

    if train_timesteps is not None:
        spec["train_timesteps"] = train_timesteps
    if eval_timesteps is not None:
        spec["eval_timesteps"] = eval_timesteps

    model_name = spec["model"]

    # فقط چارچوبی که این مدل واقعاً استفاده می‌کند seed می‌شود (م۲) -- نه هر
    # دو بی‌قیدوشرط. دلیل در seeding.set_all_seeds مستند شده: seed کردن
    # TensorFlow برای یک اجرای خالص SAC/DDPG آن را در همان پردازش بارگذاری
    # می‌کند، که با ساخت مدل torch تداخل نشان داد (بخش تست همین فایل).
    set_all_seeds(seed, seed_tensorflow=(model_name == "ql"),
                  seed_torch=(model_name in SB3_MODELS))

    env_cls = ENV_TYPES.get(spec.get("gym_type", "duopoly"))
    orig_env = env_cls(**spec["gym_params"])
    if seed is not None:
        orig_env.reset(seed=seed)
        # env.reset(seed=...) فقط RNG داخلی خودِ env را seed می‌کند --
        # action_space RNG جدای خودش را دارد که MarketEnv.reset() آن را
        # seed نمی‌کند (یافته‌ی جدید، کشف‌شده حین تست این فایل). این برای
        # مدل "random" مهم است چون RandomModel صرفاً از
        # env.action_space.sample() استفاده می‌کند -- بدون این خط، seed
        # دادن به run_experiment برای مدل random عملاً بی‌اثر بود.
        orig_env.action_space.seed(seed)
    agent_env = _agent_env(model_name, orig_env)     # = orig_env itself for every model but PPO
    env = DummyVecEnv([lambda: agent_env])

    model_params = _adapt_model_params(model_name, spec["model_params"])
    model_cls = _get_model_class(model_name)
    model = model_cls(POLICIES[model_name], env, **model_params)

    learning_curve = [] if track_learning_curve else None

    # Phase 2: checkpoint evaluation (optional)
    checkpoints = [] if checkpoint_every else None
    if checkpoint_every:
        if eval_seed is None:
            eval_seed = 10000 + (seed if seed is not None else 0)

        def on_checkpoint(steps_done):
            result = _evaluate_policy(model, model_name, env_cls, spec["gym_params"],
                                      checkpoint_eval_steps, eval_seed)
            result["step"] = int(steps_done)
            checkpoints.append(result)

    # PPO: the last checkpoint must evaluate the policy after EXACTLY
    # train_timesteps steps, not after the overshooting end of the last rollout
    # (see the docstring); with train_timesteps a multiple of checkpoint_every
    # it coincides with the regular checkpoint and nothing is added.
    # Nothing is recorded during that overshoot (max_step).
    callback_extra = extra_checkpoints
    if model_name in ROLLOUT_MODELS and checkpoint_every:
        callback_extra = list(extra_checkpoints or []) + [spec["train_timesteps"]]
    max_step = spec["train_timesteps"] if model_name in ROLLOUT_MODELS else None

    if track_learning_curve or checkpoint_every:
        train_callback = _make_learning_curve_callback(
            model_name, orig_env, learning_curve,
            checkpoint_every=checkpoint_every,
            on_checkpoint=on_checkpoint if checkpoint_every else None,
            extra_checkpoints=callback_extra if checkpoint_every else None,
            max_step=max_step)
    else:
        train_callback = None if model_name in SB3_MODELS else (lambda lv, gv: True)

    train_start = time.time()
    # QLModel (DQN) calls the callback only every log_interval steps; an extra
    # checkpoint (Phase 5) can fall between them, so the callback is then
    # called every step (it only reads counters, training is unchanged).
    # stable_baselines3 calls it every step anyway (log_interval = logging only).
    log_interval = 1 if (extra_checkpoints and checkpoint_every
                         and model_name not in SB3_MODELS) else 10
    model.learn(total_timesteps=spec["train_timesteps"], log_interval=log_interval, callback=train_callback)
    rollout_info = {}
    if model_name in ROLLOUT_MODELS:      # PPO: steps really trained (>= train_timesteps, see docstring)
        rollout_info["train_timesteps_collected"] = int(model.num_timesteps)
    # Phase 2: always evaluate once more at the very end of training (the
    # DQN callback never fires on the last step, see _make_learning_curve_callback)
    if checkpoint_every and (not checkpoints or checkpoints[-1]["step"] != spec["train_timesteps"]):
        on_checkpoint(spec["train_timesteps"])
    train_seconds = time.time() - train_start
    checkpoint_seconds = sum(c["seconds"] for c in checkpoints) if checkpoints else 0.0

    # م۳ (تأییدشده، فاز ۱): ارزیابی SAC قطعی است. DDPG سیاست ذاتاً قطعی
    # دارد (Deep Deterministic Policy Gradient)؛ QLModel/RandomModel
    # آرگومان deterministic را نمی‌شناسند، پس فقط برای sac/ddpg (که هر دو
    # از stable_baselines3 هستند و predict(obs, deterministic=...) را
    # پشتیبانی می‌کنند) صدا زده می‌شود.
    # PPO extension: PPO is evaluated deterministically too (mean action).
    deterministic_eval = (model_name in DETERMINISTIC_EVAL)

    # env.reset() هم observation را ریست می‌کند و هم overall_profits_a/b
    # محیط را صفر می‌کند (environments/duopoly.py) -- یعنی از این نقطه به
    # بعد، این شمارنده‌ها فقط سود دوره‌ی ارزیابی را نشان می‌دهند، نه سود
    # تجمعی از ابتدای آموزش. دقیقاً همان رفتار sim_with_gym.py.
    obs = env.reset()

    eval_start = time.time()
    for _ in range(spec["eval_timesteps"]):
        if model_name in SB3_MODELS:
            action, _ = model.predict(obs, deterministic=deterministic_eval)
        else:
            action, _ = model.predict(obs)
        obs, rewards, done, info = env.step(action)
    eval_seconds = time.time() - eval_start

    profit_a = float(orig_env.overall_profits_a)
    profit_b = float(orig_env.overall_profits_b)

    extra = {}
    if probe_policy:
        # Phase 5: read the price history of the final evaluation first (the
        # probe below does not step the environment, so it cannot change it)
        extra["eval_prices"] = _price_summary(orig_env.hist_a.prices, orig_env.hist_b.prices)
        extra["policy_map"] = _policy_map(model, model_name, orig_env)

    return {
        "model_name": model_name,
        "seed": seed,
        "train_timesteps": spec["train_timesteps"],
        "eval_timesteps": spec["eval_timesteps"],
        "profit_a": profit_a,
        "profit_b": profit_b,
        "profit_a_per_step": profit_a / spec["eval_timesteps"],
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "learning_curve": learning_curve,
        "checkpoints": checkpoints,
        "checkpoint_eval_steps": checkpoint_eval_steps if checkpoint_every else None,
        "checkpoint_seconds": checkpoint_seconds,
        **rollout_info,
        **extra,
    }
