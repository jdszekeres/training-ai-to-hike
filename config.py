import os

import utils
# This is the WGS84 bounding box format: (lon1, lat1, lon2, lat2)
BOUNDING_BOX = (-118.392068, 36.534354, -118.228898, 36.616395) # Mount Whitney area
NAME = f"WHITNEY"
start_coordinates = utils.CoordinateSystem.from_lat_lon(36.586889, -118.240045) # Whitney Portal

SAVE_PATH = os.path.join("checkpoints", "ppo_hike")

data_dir = os.path.join("data")