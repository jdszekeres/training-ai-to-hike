import time
import os

from config import SAVE_PATH, data_dir, NAME
import gpu_env
import ppo



episode_length = 16 * 3600 * 100  # 16 hours of simulation time. Slower end of the amount of time it takes to climb whitney

dem_file = os.path.join(data_dir, f"{NAME}.tif")

policy = ppo.load_policy(SAVE_PATH)
env = gpu_env.GpuTerrainVecEnv(1, episode_length=episode_length, preview=True, dem_file=dem_file, whole_dem=True)
env.set_level(gpu_env.MAX_TERRAIN_LEVEL)
env.switch_to_terrain_model()
obs = env.reset()
while not env._viewer_closed:
    t0 = time.perf_counter()
    obs, _, _, _ = env.step(policy(obs))  # finished episodes reset themselves
    time.sleep(max(0.0, env.dt - (time.perf_counter() - t0)))  # real time
env.close()