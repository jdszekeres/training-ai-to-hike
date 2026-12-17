import os
import sys
import time

import dotenv

import curriculum
import gpu_env
import ppo
import terrain
import utils

dotenv.load_dotenv()
if not os.path.exists("data"):
    os.makedirs("data")


OPENTOPO_API_KEY = os.getenv("OPENTOPO_API_KEY")


if __name__ == "__main__":
    # This is the WGS84 bounding box format: (lon1, lat1, lon2, lat2)
    BOUNDING_BOX = (-118.392068, 36.534354, -118.228898, 36.616395) # Mount Whitney area

    NAME="WHITNEY"
    SAVE_PATH = os.path.join("checkpoints", "ppo_hike")


    start_coordinates = utils.CoordinateSystem.from_lat_lon(36.586889, -118.240045) # Whitney Portal

    # Downloads and caches the DEM and trail data; the hardest curriculum level crops its tiles from them.
    (_, dem_file) = terrain.buildWorldModel(BOUNDING_BOX[1], BOUNDING_BOX[0], BOUNDING_BOX[3], BOUNDING_BOX[2], NAME, player_pos=start_coordinates)

    # --resume continues from the newest checkpoint under SAVE_PATH;
    # --resume=<path to .zip> continues from that file.
    resume = False
    for arg in sys.argv[1:]:
        if arg == "--resume":
            resume = True
        elif arg.startswith("--resume="):
            resume = arg.split("=", 1)[1]

    resume = bool(resume)  # convert to bool if it's a string
    # Thousands of robots step together on the GPU (MuJoCo Warp), so each needs only a short rollout.
    n_envs, n_steps = 4096, 32
    print(f"Using {n_envs} parallel environments on the GPU")
    callback = curriculum.Curriculum(n_envs=n_envs)

    # Stable-Baselines3 PPO. preview=True opens a viewer on the first robot
    # so you can watch it while it trains (Ctrl+C stops training early and
    # still saves the policy).

    ppo.train(
        total_timesteps=500_000_000,
        episode_length=1000,  # 16 hours at 100 Hz
        preview="--preview" in sys.argv,
        save_path=SAVE_PATH,
        learning_rate=3e-4,
        ent_coef=0.01,
        gamma=0.99,
        checkpoint_every=50_000_000,
        n_steps=n_steps,
        batch_size=n_envs * n_steps // 4,  # 4 minibatches per epoch
        n_envs = n_envs,
        callbacks=[callback],
        resume=resume,
        dem_file=dem_file,  # forwarded to GpuTerrainVecEnv
    )

    if "--preview" in sys.argv:
        # Watch the trained policy on one robot, in real time, on the hardest terrain level.
        policy = ppo.load_policy(SAVE_PATH)
        env = gpu_env.GpuTerrainVecEnv(1, episode_length=1000, preview=True, dem_file=dem_file)
        env.set_level(gpu_env.MAX_TERRAIN_LEVEL)
        obs = env.reset()
        while not env._viewer_closed:
            t0 = time.perf_counter()
            obs, _, _, _ = env.step(policy(obs))  # finished episodes reset themselves
            time.sleep(max(0.0, env.dt - (time.perf_counter() - t0)))  # real time
        env.close()
