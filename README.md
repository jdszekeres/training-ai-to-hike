# Training an AI to hike
## Building a reinforcement learning model to let AI climb Mt. Whitney

**BEST SUMMIT TIME: not yet completed**

### How it works
#### Design
- A heightmap consisting of:
    - 1m resolution DEM imagery around Mt. Whitney
    - All hiking trails in the Whitney area
    - Height based imagery
- Model trained to operated a Unitree g1 robot
- Trained on flat ground, rolling hills, and sections of the Whitney trail
- Uses Proximal Policy Optimization (PPO) as the RL model 

### How to run (Quickstart)
***Note! Running this project requires a CUDA GPU***
1. Clone the repo
``` git clone https://github.com/jdszekeres/training-ai-to-hike```
2. Download `data.zip` and `checkpoints.zip` from releases to the `training-ai-to-hike/` folder and unzip them
3. Install requiremnets ```pip install -r requirements.txt```
4. Run `python preview.py`

### Training yourself
1. Clone the repo
2. Download `data.zip`. This has the terrain files included, as well as stable versions of trail and other data
3. Run `python main.py` to train. 
    - The `--resume` flag can pick up on previous checkpoints
    - The `--preview` flag shows one of the models training in a preview window

### Credit
- UniTree Robot at robot/ from [https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1)
- AI was used for learning and porting the environment to the GPU