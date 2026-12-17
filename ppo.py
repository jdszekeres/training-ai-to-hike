"""
PPO training with Stable-Baselines3 (the previous pure-JAX version is in
legacy/ppo_jax.py).

All environments are simulated together on a CUDA GPU with MuJoCo Warp
(gpu_env.GpuTerrainVecEnv). With preview=True, a MuJoCo viewer shows the first
robot train live with the current policy. Closing the viewer window does not
stop training.
"""
import os
import pickle
import re

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

import gpu_env


def find_latest_checkpoint(save_path=None):
  """
  Returns (model_zip, vecnormalize_pkl) for the most recent save under save_path,
  or None if there is none. Considers both the final save written at the end of
  train() (<save_path>.zip) and the periodic CheckpointCallback saves
  (<save_path>_<N>_steps.zip), so a run that crashed without reaching the final
  save still resumes from its last periodic checkpoint.
  """
  if save_path is None:
    save_path = os.path.join("checkpoints", "ppo_hike")
  folder = os.path.dirname(save_path) or "."
  prefix = os.path.basename(save_path)
  candidates = []
  final_zip = save_path + ".zip"
  if os.path.exists(final_zip):
    candidates.append((final_zip, save_path + "_vecnormalize.pkl"))
  if os.path.isdir(folder):
    for name in os.listdir(folder):
      m = re.fullmatch(re.escape(prefix) + r"_(\d+)_steps\.zip", name)
      if m:
        candidates.append((os.path.join(folder, name),
                           os.path.join(folder, f"{prefix}_vecnormalize_{m.group(1)}_steps.pkl")))
  candidates = [c for c in candidates if os.path.exists(c[1])]  # the policy is useless without its obs statistics
  if not candidates:
    return None
  return max(candidates, key=lambda c: os.path.getmtime(c[0]))


def train(total_timesteps=5_000_000, n_envs=4096, episode_length=1000,
          preview=False, save_path=None, checkpoint_every=5_000_000 // 10,
          n_steps=1024, batch_size=1024, n_epochs=4, learning_rate=3e-4, ent_coef=0.01,
          gamma=0.99, gae_lambda=0.95, clip_range=0.2, max_grad_norm=1.0, callbacks=None,
          hidden_sizes=(256, 256, 128), seed=0, device="cuda", resume=False,
          tensorboard_log=None, **env_kwargs):
  """
  Trains PPO on GpuTerrainVecEnv and returns (ppo_model, vec_normalize).

  Each update collects n_envs * n_steps transitions, then runs n_epochs passes
  over them in minibatches of batch_size. Observations and rewards are
  normalized by VecNormalize; its statistics are saved next to the model as
  <save_path>_vecnormalize.pkl and are needed to run the policy later.

  resume: False starts a new policy. True continues from the newest checkpoint
  under save_path (see find_latest_checkpoint); a path to a .zip continues from
  that file (its VecNormalize .pkl is looked up next to it). When resuming,
  total_timesteps is the overall target, counting the steps already trained, and
  the TensorBoard curve continues in the same run. The network shape
  (hidden_sizes) and gamma come from the checkpoint; the rollout and optimizer
  settings passed here (n_steps, batch_size, n_epochs, learning_rate, ent_coef,
  clip_range, ...) replace the saved ones, so they can be changed between stages.
  """

  if save_path is None:
    save_path = os.path.join("checkpoints", "ppo_hike")

  if tensorboard_log is None:
    tensorboard_log = os.path.join("checkpoints", "ppo_hike_tensorboard")

  callbacks = list(callbacks or [])

  checkpoint = None
  if resume:
    checkpoint = (find_latest_checkpoint(save_path) if resume is True
                  else _checkpoint_pair(resume))
    if checkpoint is None:
      raise FileNotFoundError(f"resume requested but no checkpoint (with its VecNormalize .pkl) was found for {save_path!r}")

  venv = VecMonitor(gpu_env.GpuTerrainVecEnv(n_envs, episode_length, preview, seed, **env_kwargs))

  if checkpoint is None:
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=gamma)
    agent = PPO(
        "MlpPolicy", venv,
        n_steps=n_steps, batch_size=batch_size, n_epochs=n_epochs,
        learning_rate=learning_rate, ent_coef=ent_coef, vf_coef=0.5,
        gamma=gamma, gae_lambda=gae_lambda, clip_range=clip_range, max_grad_norm=max_grad_norm,
        policy_kwargs={ "net_arch": { "pi": list(hidden_sizes), "vf": list(hidden_sizes) },
                           "activation_fn": torch.nn.SiLU, "log_std_init": -0.5 },
        device=device,
        seed=seed, verbose=1,
        tensorboard_log=tensorboard_log,
    )
  else:
    model_zip, vecnorm_pkl = checkpoint
    print(f"Resuming from {model_zip} (observation statistics: {vecnorm_pkl})")
    try:
      # Keep the saved running mean/std: the policy was trained on observations scaled by them.
      venv = VecNormalize.load(vecnorm_pkl, venv)
      venv.training = True  # keep updating the statistics while training
      agent = PPO.load(
          model_zip, env=venv, device=device, print_system_info=False,
          custom_objects=
              { "n_steps": n_steps, "batch_size": batch_size, "n_epochs": n_epochs,
                "learning_rate": learning_rate, "ent_coef": ent_coef, "clip_range": clip_range,
                "gae_lambda": gae_lambda, "max_grad_norm": max_grad_norm,
                "tensorboard_log": tensorboard_log,
              }
          )
    except (ValueError, AssertionError) as e:
      venv.close()
      raise ValueError(
          f"Can't resume from {model_zip}: it doesn't match the current environment "
          f"(usually the observation or action size changed since it was saved). "
          f"Start a new run without resume. Details: {e}") from e
    print(f"Resumed at {agent.num_timesteps:,} timesteps")

  os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
  checkpoints = CheckpointCallback(
      save_freq=max(1, checkpoint_every // n_envs),  # counted in vec-env steps
      save_path=os.path.dirname(save_path) or ".", name_prefix=os.path.basename(save_path),
      save_vecnormalize=True, save_replay_buffer=False)

  callbacks.append(checkpoints)

  # When resuming, total_timesteps is the overall target, so only train the remainder.
  remaining = max(0, total_timesteps - agent.num_timesteps) if checkpoint else total_timesteps
  try:
    agent.learn(total_timesteps=remaining, callback=CallbackList(callbacks), progress_bar=False,
                reset_num_timesteps=checkpoint is None)
  except KeyboardInterrupt:
    print("Training interrupted; saving the current policy.")
  agent.save(save_path)
  venv.save(save_path + "_vecnormalize.pkl")
  venv.close()
  return agent, venv


def _checkpoint_pair(model_zip):
  """(model_zip, vecnormalize_pkl) for an explicitly given checkpoint, or None if either file is missing."""
  if not model_zip.endswith(".zip"):
    model_zip += ".zip"
  folder, name = os.path.split(model_zip)
  m = re.fullmatch(r"(.+)_(\d+)_steps\.zip", name)
  if m:  # periodic checkpoint: <prefix>_vecnormalize_<N>_steps.pkl
    vecnorm_pkl = os.path.join(folder, f"{m.group(1)}_vecnormalize_{m.group(2)}_steps.pkl")
  else:  # final save: <path>_vecnormalize.pkl
    vecnorm_pkl = model_zip[:-len(".zip")] + "_vecnormalize.pkl"
  if not (os.path.exists(model_zip) and os.path.exists(vecnorm_pkl)):
    return None
  return model_zip, vecnorm_pkl


def load_policy(save_path=None):
  """
  Loads a trained agent and returns policy(obs) -> action in [-1, 1]
  (deterministic, with the training-time observation normalization applied).
  """
  if save_path is None:
    save_path = os.path.join("checkpoints", "ppo_hike")

  agent = PPO.load(save_path, device="cpu")
  vec_norm = None
  if os.path.exists(save_path + "_vecnormalize.pkl"):
    # Only the running statistics are needed, not a venv, so unpickle directly.
    with open(save_path + "_vecnormalize.pkl", "rb") as f:
      vec_norm = pickle.load(f)

  def policy(obs):
    obs = np.asarray(obs, dtype=np.float32)
    if vec_norm is not None:
      obs = vec_norm.normalize_obs(obs)
    action, _ = agent.predict(obs, deterministic=True)
    return action
  return policy
