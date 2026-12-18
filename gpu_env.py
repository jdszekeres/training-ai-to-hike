"""
The hiking environment: thousands of G1 humanoids simulated at once on a CUDA
GPU with MuJoCo Warp, exposed to Stable-Baselines3 as a VecEnv. Training and
--preview playback both run here, so the policy always sees the same MDP.

MuJoCo Warp shares one heightfield between all worlds, so instead of rebuilding
the terrain on every reset, the curriculum terrain is generated once as a grid
of tiles: one row per level (flat, HILL_LEVELS hills, then real-DEM crops along
the trail) with N_VARIANTS tiles each. Every robot spawns at the centre of a
random tile of its level. Robots in different worlds never touch each other.
"""
from functools import lru_cache
import math
import os
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import orjson
import rasterio
import torch
import warp as wp
from gymnasium import spaces
from perlin_numpy import generate_fractal_noise_2d
from rasterio.windows import Window
from scipy import ndimage
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

import terrain
import trail
from utils import CoordinateSystem

# Joint angles of the "home" keyframe in robot/scene_mjx.xml (qpos[7:], which
# also equals ctrl since every actuator is a position servo on one joint).
# Attaching g1_mjx.xml to the terrain spec doesn't carry keyframes over.
G1_HOME_JOINTS = np.array([
    -0.1, 0, 0, 0.3, -0.2, 0,          # left leg
    -0.1, 0, 0, 0.3, -0.2, 0,          # right leg
    0, 0, 0,                           # waist
    0.2, 0.2, 0, 1.28, 0, 0, 0,        # left arm
    0.2, -0.2, 0, 1.28, 0, 0, 0,       # right arm
], dtype=np.float64)

# Height scan: a HEIGHT_SCAN_SIZE x HEIGHT_SCAN_SIZE grid of terrain samples
# centred on the pelvis and rotated with its heading (yaw), HEIGHT_SCAN_SPACING
# metres apart. Each value is pelvis z minus ground z at that point.
HEIGHT_SCAN_SIZE = 11
HEIGHT_SCAN_SPACING = 0.4

# Curriculum terrain (see build_terrain_grid). Levels 0-1 are flat; these
# levels are random hills given as (relief in metres, smoothing sigma in 2 m
# noise samples); MAX_TERRAIN_LEVEL uses the real DEM.
HILL_LEVELS = {
    2: (15.0, 2.0),  # gentle rolling hills: median slope ~5%
    3: (25.0, 1.0),  # steep hills: median ~17%, steepest 1% ~40% (the real DEM's median is ~45%)
}
MAX_TERRAIN_LEVEL = 4

TILE_M = 64.0     # tile edge length in metres
CELL_M = 0.25     # heightfield spacing in metres
N_VARIANTS = 8    # tiles per curriculum level
TILE = int(TILE_M / CELL_M)  # heightfield samples per tile edge
# whole_dem mode resamples the entire DEM to at most this many heightfield
PREVIEW_MAX_CELLS = 15_000_000
SENSORS = ("imu-torso-angular-velocity", "imu-torso-linear-acceleration",
           "imu-pelvis-angular-velocity", "imu-pelvis-linear-acceleration")

@lru_cache(maxsize=1)
def _hill_row(relief, sigma):
  """A row of hill tiles: fractal noise (512 x 512 samples 2 m apart), cropped and resampled."""
  noise = generate_fractal_noise_2d((512, 512), (4, 4), octaves=6, persistence=0.5, lacunarity=2)
  hills = ndimage.gaussian_filter((noise - noise.min()) / (noise.max() - noise.min()), sigma=sigma) * relief
  strip = hills[:int(TILE_M / 2), :int(N_VARIANTS * TILE_M / 2)]
  return ndimage.zoom(strip, 2.0 / CELL_M, order=1)

def _trail_points(dem_file):
  """(lat, lon) points of the Mount Whitney Trail, from the trails file cached by terrain.buildWorldModel."""
  trails_file = os.path.join("data", os.path.splitext(os.path.basename(dem_file))[0] + "_trails.json")
  with open(trails_file, "rb") as f:
    points = trail._getTrailGeometry(trail.findTrail(orjson.loads(f.read())))
  if not points:
    raise ValueError(f"{trail.TARGET!r} not found in {trails_file}")
  return points

@lru_cache(maxsize=1)
def _whole_dem(dem_file):
  """The whole DEM as heights in metres (row 0 = south) on a square grid, and that grid's cell size."""
  _, nrow, ncol, dx_m, dy_m = CoordinateSystem._world_grid(dem_file)
  w, h = (ncol - 1) * dx_m, (nrow - 1) * dy_m
  cell = max(CELL_M, math.sqrt(w * h / PREVIEW_MAX_CELLS))
  with rasterio.open(dem_file) as ds:
    a = ds.read(1).astype(np.float32)
    if ds.nodata is not None:
      a[a == ds.nodata] = np.nan
  a = np.where(np.isfinite(a), a, np.nanmin(a))
  a = ndimage.zoom(a, ((round(h / cell) + 1) / nrow, (round(w / cell) + 1) / ncol), order=1, mode="nearest")
  return np.flipud(a - a.min()).astype(np.float32), cell # type: ignore

@lru_cache(maxsize=1)
def _dem_row(dem_file):
  """A row of real-terrain tiles, each a TILE_M square of the DEM centred on a point of the Mount Whitney Trail."""
  points = _trail_points(dem_file)
  _, _, _, dx_m, dy_m = CoordinateSystem._world_grid(dem_file)
  w, h = math.ceil(TILE_M / dx_m), math.ceil(TILE_M / dy_m)
  tiles = []
  with rasterio.open(dem_file) as ds:
    for i in np.linspace(0, len(points) - 1, N_VARIANTS).astype(int):
      lat, lon = points[i]
      col, row = ~ds.transform * (lon, lat)
      a = ds.read(1, window=Window(int(col) - w // 2, int(row) - h // 2, w, h), # type: ignore
                  boundless=True, fill_value=np.nan).astype(np.float32)
      if ds.nodata is not None:
        a[a == ds.nodata] = np.nan
      a = np.where(np.isfinite(a), a, np.nanmin(a))
      a = ndimage.zoom(a, (TILE / a.shape[0], TILE / a.shape[1]), order=1)
      tiles.append(np.flipud(a - a.min()))  # type: ignore
      # GeoTIFF row 0 is north; heightfield row 0 is south
  return np.concatenate(tiles, axis=1)

@lru_cache(maxsize=1)
def build_terrain_grid(dem_file):
  """Heights in metres, shape (levels * TILE, N_VARIANTS * TILE); row block k holds curriculum level k."""
  rows = []
  
  for level in range(MAX_TERRAIN_LEVEL + 1):
    if level in HILL_LEVELS:
      rows.append(_hill_row(*HILL_LEVELS[level]))
    elif level < MAX_TERRAIN_LEVEL:
      rows.append(np.zeros((TILE, N_VARIANTS * TILE), np.float32))
    else:
      if not dem_file:
        raise ValueError("dem_file is needed for the real-terrain curriculum level.")
      rows.append(_dem_row(dem_file))
  return np.concatenate(rows, axis=0).astype(np.float32)


class GpuTerrainVecEnv(VecEnv):
  def __init__(self, n_envs, episode_length=1000, preview=False, seed=0, dem_file=None,
               step_dt=0.02, action_scale=0.5, reset_noise=0.05, device="cuda:0", whole_dem=False):
    """whole_dem: use the entire DEM instead of the curriculum grid and spawn every robot at the trailhead."""
    if not torch.cuda.is_available():
      raise RuntimeError("GpuTerrainVecEnv needs a CUDA GPU (MuJoCo Warp); there is no CPU fallback.")
    self.device = torch.device(device)
    self.episode_length = episode_length
    self.action_scale, self.reset_noise = action_scale, reset_noise
    self.preview, self._viewer, self._viewer_closed, self._last_sync = preview, None, False, 0.0
    self.render_mode = None
    self.gen = torch.Generator(device=self.device).manual_seed(seed)
    np.random.seed(seed)  # perlin_numpy draws from numpy's global RNG

    # --- Terrain grid and model ---------------------------------------------------
    self.whole_dem = whole_dem
    heights, self.cell = _whole_dem(dem_file) if whole_dem else (build_terrain_grid(dem_file), CELL_M)
    relief = max(float(heights.max()), 0.1)
    nrow, ncol = heights.shape
    self.half_x, self.half_y = (ncol - 1) * self.cell / 2, (nrow - 1) * self.cell / 2
    self.mjm = terrain.build_flat_world("terrain_grid", heights / relief, self.half_x, self.half_y, relief)
    self.heights = torch.as_tensor(heights, device=self.device)
    if whole_dem:  # trailhead = the lower end of the trail (Whitney Portal, not the summit)
      pts = _trail_points(dem_file)
      if dem_file:
        # Find the lower elevation of the trail's endpoints and use that as the trailhead.
        ends = torch.tensor([CoordinateSystem(*p).to_world(dem_file) for p in (pts[0], pts[-1])],
                            dtype=torch.float32, device=self.device)
        self.trailhead = ends[self.ground(ends[:, 0], ends[:, 1]).argmin()]

    mjm = self.mjm
    self.n_frames = max(1, round(step_dt / mjm.opt.timestep))
    self.dt = self.n_frames * mjm.opt.timestep
    self.pelvis_id = mjm.body("pelvis").id
    self.sensor_cols = torch.as_tensor(np.concatenate([
        np.arange(mjm.sensor_adr[s], mjm.sensor_adr[s] + mjm.sensor_dim[s])
        for s in (mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SENSOR, n) for n in SENSORS)]), device=self.device)

    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device)
    self.home = t(G1_HOME_JOINTS)
    self.init_qpos = t(mjm.qpos0).clone()
    self.init_qpos[7:] = self.home
    self.default_ctrl = self.init_qpos[7:7 + mjm.nu]
    self.ctrl_lo, self.ctrl_hi = t(mjm.actuator_ctrlrange[:, 0]), t(mjm.actuator_ctrlrange[:, 1])
    self.gravity = t(mjm.opt.gravity)
    g = (torch.arange(HEIGHT_SCAN_SIZE, device=self.device) - (HEIGHT_SCAN_SIZE - 1) / 2) * HEIGHT_SCAN_SPACING
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    self.scan_x, self.scan_y = gx.reshape(-1), gy.reshape(-1)

    # --- MuJoCo Warp: all worlds step together inside one CUDA graph --------------
    d = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, d)
    self.m = mjw.put_model(mjm)
    self.m.opt.warn_overflow = 0  # "solver iterations limit reached" is expected with iterations=5
    self.d = mjw.put_data(mjm, d, nworld=n_envs, nconmax=128, njmax=512)
    self._reset_mask = wp.zeros(n_envs, dtype=bool)
    mjw.step(self.m, self.d)  # compile the kernels before capturing them (state is reset below)
    mjw.forward(self.m, self.d)
    with wp.ScopedCapture() as cap:
      for _ in range(self.n_frames):
        mjw.step(self.m, self.d)
    self._step_graph = cap.graph
    with wp.ScopedCapture() as cap:
      mjw.forward(self.m, self.d)
    self._forward_graph = cap.graph
    # Zero-copy torch views of the simulation state.
    self.qpos, self.qvel, self.ctrl, self.xmat, self.sensordata, self.act_force, self.act_vel = (
        wp.to_torch(getattr(self.d, f)) for f in
        ("qpos", "qvel", "ctrl", "xmat", "sensordata", "actuator_force", "actuator_velocity"))

    # --- Per-world episode state --------------------------------------------------
    z = lambda *s: torch.zeros(*s, device=self.device)
    self.start, self.prev_position, self.goal = z(n_envs, 2), z(n_envs, 2), z(n_envs, 3)
    self.prev_action, self.clock = z(n_envs, mjm.nu), z(n_envs)
    self.steps = torch.zeros(n_envs, dtype=torch.long, device=self.device)
    self.level = np.zeros(n_envs, dtype=np.int64)  # set by the Curriculum callback

    self._reset_worlds(torch.arange(n_envs, device=self.device))
    obs_size = self._observe().shape[1]
    super().__init__(n_envs, spaces.Box(-np.inf, np.inf, (obs_size,), np.float64),
                     spaces.Box(-1.0, 1.0, (mjm.nu,), np.float64))

  # --- Terrain ------------------------------------------------------------------------
  def ground(self, x, y):
    """World-frame ground z at world (x, y) tensors; bilinear, clamped to the grid's edge."""
    nrow, ncol = self.heights.shape
    # nan_to_num: a diverged world must not index out of bounds before step_wait resets it.
    c = ((x + self.half_x) / self.cell).nan_to_num(0.0).clamp(0, ncol - 1)
    r = ((y + self.half_y) / self.cell).nan_to_num(0.0).clamp(0, nrow - 1)
    c0, r0 = c.long().clamp(max=ncol - 2), r.long().clamp(max=nrow - 2)
    fc, fr = c - c0, r - r0
    h = self.heights
    return (h[r0, c0] * (1 - fc) * (1 - fr) + h[r0, c0 + 1] * fc * (1 - fr)
            + h[r0 + 1, c0] * (1 - fc) * fr + h[r0 + 1, c0 + 1] * fc * fr)

  def set_level(self, level, indices=None):
    if level > MAX_TERRAIN_LEVEL:
      # we do full world for preview, so the curriculum level is irrelevant
      self.level[indices if indices is not None else slice(None)] = MAX_TERRAIN_LEVEL
      

    self.level[indices if indices is not None else slice(None)] = np.clip(level, 0, MAX_TERRAIN_LEVEL)

  # --- MDP ----------------------------------------------------------------------------
  def _rand(self, *shape):
    return torch.rand(*shape, generator=self.gen, device=self.device)

  def _reset_worlds(self, idx):
    k = len(idx)
    lvl = torch.as_tensor(self.level, device=self.device)[idx]
    lower = self._rand(k) < 0.2  # occasionally replay an easier level
    lvl = torch.where(lower, (self._rand(k) * (lvl + 1)).long().clamp(max=MAX_TERRAIN_LEVEL), lvl)
    col = (self._rand(k) * N_VARIANTS).long().clamp(max=N_VARIANTS - 1)
    origin = (self.trailhead.expand(k, 2) if self.whole_dem else
              torch.stack([-self.half_x + (col * TILE + TILE // 2) * CELL_M,
                           -self.half_y + (lvl * TILE + TILE // 2) * CELL_M], dim=1))
    goal_range = torch.where(lvl <= 1, 5.0, 10.0)[:, None]
    goal_xy = origin + (self._rand(k, 2) * 2 - 1) * goal_range

    qpos = self.init_qpos.repeat(k, 1)
    qpos[:, 7:] += (self._rand(k, qpos.shape[1] - 7) * 2 - 1) * self.reset_noise
    yaw = (self._rand(k) * 2 - 1) * math.pi
    qpos[:, 3:7] = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], dim=1)
    qpos[:, :2] = origin
    qpos[:, 2] = self.ground(origin[:, 0], origin[:, 1]) + 0.8

    mask = wp.to_torch(self._reset_mask)
    mask.zero_()
    mask[idx] = True
    torch.cuda.synchronize()  # warp runs on its own stream: finish torch's writes first
    mjw.reset_data(self.m, self.d, reset=self._reset_mask)
    wp.synchronize_device()
    self.qpos[idx], self.qvel[idx], self.ctrl[idx] = qpos, 0.0, self.default_ctrl
    torch.cuda.synchronize()
    if self._forward_graph is not None:
      wp.capture_launch(self._forward_graph)  # refresh body poses and sensors for the new state
      wp.synchronize_device()

    self.start[idx], self.prev_position[idx] = origin, origin
    self.goal[idx] = torch.cat([goal_xy, self.ground(goal_xy[:, 0], goal_xy[:, 1])[:, None]], dim=1)
    self.prev_action[idx], self.clock[idx], self.steps[idx] = 0.0, 0.0, 0

  def _observe(self):
    q, v = self.qpos, self.qvel
    R = self.xmat[:, self.pelvis_id]  # body -> world
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    w, qx, qy, qz = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    yaw = torch.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    to_body = lambda vec: torch.einsum("nji,nj->ni", R, vec)  # R^T @ vec
    dp = torch.cat([self.prev_position - q[:, :2], torch.zeros_like(x)[:, None]], dim=1)
    bearing = torch.atan2(self.goal[:, 1] - y, self.goal[:, 0] - x) - yaw
    phase = 2 * math.pi * self.clock
    px = x[:, None] + cos[:, None] * self.scan_x - sin[:, None] * self.scan_y
    py = y[:, None] + sin[:, None] * self.scan_x + cos[:, None] * self.scan_y
    return torch.cat([
        self.prev_action,
        to_body(self.gravity.expand(len(q), 3)),
        to_body(v[:, :3]),
        v[:, 6:],
        q[:, 7:36] - self.home,
        torch.stack([torch.sin(phase), torch.cos(phase)], dim=1),
        to_body(dp)[:, :2],
        torch.stack([torch.sin(bearing), torch.cos(bearing)], dim=1),
        (self.ground(x, y) - z)[:, None],
        self.goal - q[:, :3],
        self.sensordata[:, self.sensor_cols],
        z[:, None] - self.ground(px, py),
    ], dim=1)

  def _reward(self, action):
    self.clock += self.dt / 0.6
    q, v = self.qpos, self.qvel
    xy = q[:, :2]
    rbf = lambda sq_dist, sigma: torch.exp(-sq_dist / (2 * sigma ** 2))
    sqrt2 = math.sqrt(2)

    up_z = self.xmat[:, self.pelvis_id, 2, 2]
    h = q[:, 2] - self.ground(q[:, 0], q[:, 1])
    fallen = (h < 0.3) | (up_z < 0.5)
    alive = (~fallen).float()
    downright = 1.0 + 2.0 * fallen.float()

    delta = 0.5
    dh_dx = (self.ground(q[:, 0] + delta, q[:, 1]) - self.ground(q[:, 0] - delta, q[:, 1])) / (2 * delta)
    dh_dy = (self.ground(q[:, 0], q[:, 1] + delta) - self.ground(q[:, 0], q[:, 1] - delta)) / (2 * delta)
    expected_speed = 1000 / 3600 * 6 * torch.exp(-3.5 * (torch.hypot(dh_dx, dh_dy) + 0.05).abs())  # Tobler's hiking function
    to_goal = self.goal[:, :2] - xy
    goal_dir = to_goal / (to_goal.norm(dim=1, keepdim=True) + 1e-8)
    speed = v[:, :2].norm(dim=1, keepdim=True)
    dist_to_goal = to_goal.norm(dim=1)
    progress = ((self.prev_position - self.goal[:, :2]).norm(dim=1) - dist_to_goal) / self.dt
    at_goal = dist_to_goal < 1.0

    reward = (
        1.0 * alive * progress # forward progress along the trail
        + 0.5 * rbf((up_z - 1) ** 2, 0.5 / sqrt2) # upright torso
        + 0.2 * rbf((h - 0.75) ** 2, 0.25 / sqrt2) # pelvis height above ground
        + 0.1 * rbf(((q[:, 7:19] - self.home[:12]) ** 2).sum(1), 0.5 / sqrt2) # leg joints near home
        + 0.5 * alive * rbf(((speed * goal_dir - expected_speed[:, None]) ** 2).sum(1), 1.5 / sqrt2) # speed along the trail matches Tobler's hiking function
        + 0.5 * alive # points for just being alive
        - 0.01 * (v[:, 3:5] ** 2).sum(1) # penalize yaw and pitch angular velocity
        - 0.1 * v[:, 2] ** 2 # penalize vertical velocity
        - 0.01 * (action ** 2).sum(1) # penalize large actions
        - 0.0002 * downright * (self.act_force * self.act_vel).abs().sum(1) # penalize power usage, P=F·v
        - 0.000001 * downright * (self.act_force ** 2).sum(1) # penalize large actuator forces
        - 0.05 * ((q[:, 22:36] - self.home[15:29]) ** 2).sum(1) # penalize arm joints far from home
        - 0.002 * ((action - self.prev_action) ** 2).sum(1) # penalize large changes in action (jerk) 
        + 100.0 * at_goal # points for reaching the goal
    )
    self.prev_position = xy.clone()
    info = {"is_fallen": fallen, "dist_traveled": (xy - self.start).norm(dim=1),
                "target_distance": (self.goal[:, :2] - self.start).norm(dim=1)}
    return reward, at_goal | fallen, info

  # --- VecEnv -------------------------------------------------------------------------
  def reset(self):
    self._reset_worlds(torch.arange(self.num_envs, device=self.device))
    return self._observe().cpu().numpy()

  def step_async(self, actions):
    self._actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)

  def step_wait(self):
    action = self._actions
    self.ctrl[:] = torch.clamp(self.default_ctrl + self.action_scale * action, self.ctrl_lo, self.ctrl_hi)
    torch.cuda.synchronize()
    if self._step_graph is not None:
      wp.capture_launch(self._step_graph)
      wp.synchronize_device()

    obs = self._observe()
    reward, terminated, info = self._reward(action)
    self.prev_action = action
    self.steps += 1
    # A diverged simulation can't be recovered; end the episode instead of feeding NaNs to PPO.
    # float32 + 5 solver iterations blows up through huge-but-finite values first; those poison VecNormalize's
    # running variance and the advantages, so catch them too (a real G1 never exceeds ~30 rad/s or m/s).
    bad = ~torch.isfinite(obs).all(dim=1) | ~torch.isfinite(reward) | (self.qvel.abs() > 100).any(dim=1)
    obs[bad], reward[bad] = 0.0, 0.0
    terminated |= bad
    truncated = (self.steps >= self.episode_length) & ~terminated
    done = terminated | truncated

    infos = [{} for _ in range(self.num_envs)]
    done_idx = done.nonzero().squeeze(1)
    if len(done_idx):
      final_obs = obs[done_idx].cpu().numpy()
      fields = {k: v[done_idx].cpu().numpy() for k, v in info.items()}
      trunc = truncated[done_idx].cpu().numpy()
      for j, i in enumerate(done_idx.tolist()):
        infos[i] = {k: v[j].item() for k, v in fields.items()}
        infos[i]["terminal_observation"] = final_obs[j]
        infos[i]["TimeLimit.truncated"] = bool(trunc[j])
      self._reset_worlds(done_idx)
      obs[done_idx] = self._observe()[done_idx]

    if self.preview:
      self._draw()
    return obs.cpu().numpy(), reward.cpu().numpy(), done.cpu().numpy(), infos

  def _draw(self):
    """Shows world 0 in a passive MuJoCo viewer, at most 30 times per second."""
    import mujoco
    now = time.perf_counter()
    if self._viewer_closed or now - self._last_sync < 1 / 30:
      return
    self._last_sync = now
    if self._viewer is None:
      import mujoco.viewer  # lazily, so headless machines never need a display
      self._viewer_data = mujoco.MjData(self.mjm)
      self._viewer = mujoco.viewer.launch_passive(self.mjm, self._viewer_data,
                                                  show_left_ui=False, show_right_ui=False)
      self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
      self._viewer.cam.trackbodyid = self.pelvis_id
      self._viewer.cam.distance = 4
      self._viewer.cam.elevation = -20
    if not self._viewer.is_running():  # window closed: keep training, stop drawing
      self._viewer_closed, self._viewer = True, None
      return
    # copy only the pose: after switch_to_terrain_model the viewer model differs from the sim's (extra cameras etc.)
    self._viewer_data.qpos[:] = self.d.qpos.numpy()[0]
    mujoco.mj_forward(self.mjm, self._viewer_data)
    self._viewer.sync()

  def switch_to_terrain_model(self):
    """Switches to the terrain model."""
    if not self.whole_dem:
      raise RuntimeError("heightfield_add_texture only works in whole dem mode.")
    from config import BOUNDING_BOX, NAME, start_coordinates
    self.mjm = terrain.buildWorldModel(BOUNDING_BOX[1], BOUNDING_BOX[0], BOUNDING_BOX[3], BOUNDING_BOX[2], NAME, player_pos=start_coordinates)[0]
  def close(self):
    if self._viewer is not None:
      self._viewer.close()
      self._viewer = None

  def _indices(self, indices):
    return range(self.num_envs) if indices is None else [indices] if isinstance(indices, int) else indices

  def get_attr(self, attr_name, indices=None):
    return [getattr(self, attr_name)] * len(self._indices(indices)) # type: ignore

  def set_attr(self, attr_name, value, indices=None):
    setattr(self, attr_name, value) # type: ignore

  def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
    getattr(self, method_name)(*method_args, indices=indices, **method_kwargs)
    return [None] * len(self._indices(indices)) # type: ignore

  def env_is_wrapped(self, wrapper_class, indices=None):
    return [False] * len(self._indices(indices)) # type: ignore