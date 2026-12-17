import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from gpu_env import MAX_TERRAIN_LEVEL


class Curriculum(BaseCallback):
    def __init__(self, n_envs):
        super().__init__()
        self.levels = np.zeros(n_envs, dtype=int)  # Track the current level for each environment


    def _target_distance(self, level, info):
        """
        Returns the target distance for a given terrain level.
        """
        if level < 0:
            return 1
        elif level == 0:
            return 10.0  # Level 0: flat terrain, target distance is 10 meters
        elif level == 1:
            return 20.0  # Level 1: flat terrain, target distance is 20 meters
        elif level == 2:
            return 30.0  # Level 2: moderate hills, target distance is 30 meters
        elif level == 3:
            return 40.0  # Level 3: steep hills, target distance is 40 meters
        else:
            return 0.5 * info.get('target_distance', 1.0)  # For levels 3 and above, use half the target distance from the environment info

    def _on_step(self) -> bool:
        for i, (done, info) in enumerate(zip(self.locals['dones'], self.locals['infos'])):
            if not done:
                continue
            ok = not info.get('is_fallen', True) and info.get('dist_traveled', 0) > self._target_distance(self.levels[i], info)
            bad = info.get('is_fallen', False)
            self.levels[i] = np.clip(self.levels[i] + (1 if ok else -1 if bad else 0), 0, MAX_TERRAIN_LEVEL)

            self.training_env.env_method('set_level', self.levels[i], indices=[i])
        self.logger.record('curriculum/levels', self.levels.mean())
        return True