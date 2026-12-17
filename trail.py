import os
from functools import lru_cache

import orjson as json

import utils

TARGET = "Mount Whitney Trail"

@lru_cache(maxsize=2)
def getTrails(lat1, lon1, lat2, lon2, cache_file=None):
    """
    Fetches trail data from OpenStreetMap for the specified bounding box.

    Parameters:
    lat1, lon1: Coordinates of the southwest corner of the bounding box.
    lat2, lon2: Coordinates of the northeast corner of the bounding box.
    cache_file: Optional path to cache the response in, so Overpass is only queried once.

    Returns:
    The JSON response from the OpenStreetMap API.
    """
    if cache_file and os.path.exists(cache_file):
        print(f"Loading cached trails from {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.loads(f.read())

    query = f"""
    [out:json];
    (
      way["highway"="path"]({lat1},{lon1},{lat2},{lon2});
      way["highway"="footway"]({lat1},{lon1},{lat2},{lon2});
      way["highway"="track"]({lat1},{lon1},{lat2},{lon2});
    );
    out geom;
    """
    json_response = utils.overpass_query(query)

    if cache_file:
        with open(cache_file, "wb", encoding="utf-8") as f:
            f.write(json.dumps(json_response))
    return json_response


def findTrail(trails_json, target_name=TARGET):
    """
    Searches for a trail with the specified name in the provided trails JSON.

    Parameters:
    trails_json: The JSON data containing trail information.
    target_name: The name of the trail to search for.

    Returns:
    The trail data if found, otherwise None.
    """
    for element in trails_json.get("elements", []):
        if element.get("tags", {}).get("name") == target_name:
            return element
    return None

def _getTrailGeometry(trail):
    """
    Extracts the geometry of the specified trail.

    Parameters:
    trail: The trail data containing geometry information.

    Returns:
    A list of (latitude, longitude) tuples representing the trail's geometry.
    """
    if not trail or "geometry" not in trail:
        return None
    return [(point["lat"], point["lon"]) for point in trail["geometry"]]

def coordAtDistance(trail, distance):
    """
    Returns the coordinate at a specified distance along the trail.

    Parameters:
    trail: The trail data containing geometry information.
    distance: The distance along the trail to find the coordinate.

    Returns:
    A (latitude, longitude) tuple representing the coordinate at the specified distance.
    """
    geometry = _getTrailGeometry(trail)
    if not geometry:
        return None

    total_distance = 0.0
    for i in range(len(geometry) - 1):
        lat1, lon1 = geometry[i]
        lat2, lon2 = geometry[i + 1]
        segment_distance = utils.haversine(lat1, lon1, lat2, lon2)
        total_distance += segment_distance
        if total_distance >= distance:
            return (lat2, lon2)
    return None
def coordAtProgress(trail, progress):
    """
    Returns the coordinate at a specified progress along the trail.

    Parameters:
    trail: The trail data containing geometry information.
    progress: A float between 0.0 and 1.0 representing the progress along the trail.

    Returns:
    A (latitude, longitude) tuple representing the coordinate at the specified progress.
    """
    if not (0.0 <= progress <= 1.0):
        raise ValueError("Progress must be between 0.0 and 1.0")

    geometry = _getTrailGeometry(trail)
    if not geometry:
        return [0,0]

    total_length = sum(
        utils.haversine(geometry[i][0], geometry[i][1], geometry[i + 1][0], geometry[i + 1][1])
        for i in range(len(geometry) - 1)
    )
    target_distance = total_length * progress
    return coordAtDistance(trail, target_distance)


if __name__ == "__main__":
    # Example usage
    BOUNDING_BOX = (-118.392068, 36.534354, -118.228898, 36.616395)  # Mount Whitney area
    trails_json = getTrails(*BOUNDING_BOX, cache_file="data/WHITNEY_trails.json")
    trail = findTrail(trails_json)
    if trail:
        print(f"Found trail: {trail['tags']['name']}")
        print(f"Trail geometry: {trail['geometry']}")
    else:
        print("Trail not found.")