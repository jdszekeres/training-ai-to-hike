import math
import os
import re

import mujoco
import numpy as np
import rasterio
import rasterio.merge
import rasterio.transform
import rasterio.warp
from PIL import Image, ImageDraw
from scipy import ndimage

import utils
from trail import getTrails

# Approximate metres per degree of latitude/longitude (WGS84); shared with
# utils.CoordinateSystem so world coordinates line up with the heightfield.
M_PER_DEG_LAT = utils.M_PER_DEG_LAT
M_PER_DEG_LON_EQUATOR = utils.M_PER_DEG_LON_EQUATOR

# Longest side (in pixels) of the generated terrain texture. The DEM itself is
# coarse (~90 m/pixel for SRTMGL3), so the texture is upsampled so trails can be
# drawn as thin, continuous lines instead of blocky single pixels.
TEXTURE_MAX_SIZE = 4096

HFIELD_TARGET_CELL_M = 1.0      # desired heightfield spacing (metres)
# Cap on nrow*ncol; large areas get coarser cells. Rendering cost scales with
# this (~0.6 s/frame at 1M on Intel UHD), physics barely notices it.
HFIELD_MAX_CELLS = 150_000_000
TRAIL_WIDTH_M = 2.0             # trails get much less roughness than open ground
TRAIL_ROUGHNESS_FACTOR = 0.2

# Hypsometric colour ramp: (normalized height, RGB)
TERRAIN_COLORS = [
    (0.00, (40, 95, 45)),     # low valleys / forest
    (0.25, (85, 135, 60)),    # meadows
    (0.45, (165, 160, 95)),   # dry grass / scrub
    (0.65, (140, 110, 80)),   # bare earth
    (0.85, (130, 125, 120)),  # rock
    (1.00, (245, 245, 250)),  # snow
]
TRAIL_COLOR = (230, 30, 30)



def fetch_usgs(folder, lat1, lon1, lat2, lon2, name):
    """Takes a folder with tiles of GEOTIFF downloaded from USGS, and stitches them into a high resolution heightmap"""
    files = os.listdir(folder)
    pattern = r"[n|s](\d*)[w|e](\d*)\_"

    tiles = []

    for file in files:
        match = re.search(pattern, file)
        if match:
            tiles.append(rasterio.open(os.path.join(folder, file)))
    if not tiles:
        raise FileNotFoundError(f"No USGS tiles found in {folder}")

    # USGS 1 m tiles are in a projected CRS (NAD83 / Conus Albers, metres), but
    # buildWorldModel expects a lon/lat GeoTIFF. Crop in the tiles' own CRS,
    # then reproject the crop to EPSG:4326 exactly on the requested bbox.
    src_crs = tiles[0].crs
    src_res = tiles[0].res[0]
    nodata = tiles[0].nodata if tiles[0].nodata is not None else -999999.0

    left, bottom, right, top = rasterio.warp.transform_bounds(
        "EPSG:4326", src_crs, lon1, lat1, lon2, lat2, densify_pts=21)
    pad = 4 * src_res  # margin so resampling at the bbox edges has neighbours
    mosaic, src_transform = rasterio.merge.merge(
        tiles, bounds=(left - pad, bottom - pad, right + pad, top + pad), nodata=nodata)
    for tile in tiles:
        tile.close()
    if mosaic.shape[1] == 0 or mosaic.shape[2] == 0 or np.all(mosaic[0] == nodata):
        raise ValueError(f"Bounding box ({lat1}, {lon1}) - ({lat2}, {lon2}) does not overlap the tiles in {folder}")

    # Output resolution: the tiles' native resolution, but no finer than the
    # heightfield will use (HFIELD_MAX_CELLS), otherwise a 1 m DEM of a ~15 km
    # area is >100M pixels and the texture/trail processing runs out of memory.
    lat_mid = (lat1 + lat2) / 2
    width_m = (lon2 - lon1) * M_PER_DEG_LON_EQUATOR * math.cos(math.radians(lat_mid))
    height_m = (lat2 - lat1) * M_PER_DEG_LAT
    out_res_m = max(src_res, math.sqrt(width_m * height_m / HFIELD_MAX_CELLS))
    out_width = max(1,  round(width_m / out_res_m))
    out_height = max(1, round(height_m / out_res_m))
    dst_transform = rasterio.transform.from_bounds(lon1, lat1, lon2, lat2, out_width, out_height)

    elevation = np.full((out_height, out_width), nodata, dtype=np.float32)
    rasterio.warp.reproject(
        source=mosaic[0], destination=elevation,
        src_transform=src_transform, src_crs=src_crs, src_nodata=nodata,
        dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=nodata,
        # average when downsampling (anti-aliases the 1 m data), bilinear otherwise
        resampling=(rasterio.warp.Resampling.average if out_res_m > src_res
                    else rasterio.warp.Resampling.bilinear))
    print(f"USGS DEM: {out_width}x{out_height} px at ~{out_res_m:.1f} m/px")

    out_meta = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "height": out_height,
        "width": out_width,
        "crs": "EPSG:4326",
        "transform": dst_transform,
        "nodata": nodata,
    }
    with rasterio.open(os.path.join(folder, name + ".tif"), "w", **out_meta) as dst:
        dst.write(elevation, 1)

    return os.path.join(folder, name + ".tif")



def fetchOpenTopography(key, lat1, lon1, lat2, lon2, name):
    """
    Fetches elevation data from OpenTopography for the specified bounding box and saves it to a file.

    Parameters:
    lat1, lon1: Coordinates of the southwest corner of the bounding box.
    lat2, lon2: Coordinates of the northeast corner of the bounding box.
    name: Name of the area (used for the output file name).
    """
    if os.path.exists(os.path.join("data", name+".tif")):
        print(f"File {name}.tif already exists. Skipping download.")
        return os.path.join("data", name+".tif")

    if not key:
        raise ValueError("API key is required")
    url = f"https://portal.opentopography.org/API/globaldem?demtype=SRTMGL3&south={lat1}&north={lat2}&west={lon1}&east={lon2}&outputFormat=GTiff&API_Key={key}"

    # Use utils to download the data
    utils.download_file(url, name+".tif")

    return os.path.join("data", name+".tif")



    

def _trailPolylines(trails_data, inv_transform):
    """Converts OSM ways into lists of fractional (col, row) DEM pixel-centre coordinates."""
    lines = []
    for element in trails_data.get('elements', []):
        if element.get('type') != 'way' or 'geometry' not in element:
            continue
        pts = []
        for point in element['geometry']:
            # ~transform maps (lon, lat) -> (col, row) of pixel *corners*;
            # subtract 0.5 so integer values land on pixel centres.

            col, row = inv_transform * (point['lon'], point['lat'])
            pts.append((col - 0.5, row - 0.5))
        if len(pts) >= 2:
            lines.append(pts)
    return lines


def _colorize(height01):
    """Maps a normalized [0, 1] height array to RGB using TERRAIN_COLORS."""
    stops = np.array([s for s, _ in TERRAIN_COLORS])
    colors = np.array([c for _, c in TERRAIN_COLORS], dtype=np.float32)
    rgb = np.empty(height01.shape + (3,), dtype=np.float32)
    for ch in range(3):
        rgb[..., ch] = np.interp(height01, stops, colors[:, ch])
    return rgb


def _hillshade(elev_m, dx_m, dy_m, azimuth_deg=315.0, altitude_deg=45.0):
    """Classic hillshade in [0, 1]. Rows run north->south, columns west->east."""
    dz_drow, dz_dcol = np.gradient(elev_m, dy_m, dx_m)
    dz_dx = dz_dcol     # east is +x
    dz_dy = -dz_drow    # rows increase southwards, so flip for north = +y
    az = math.radians(azimuth_deg)
    alt = math.radians(altitude_deg)
    # Light direction (pointing towards the sun)
    lx, ly, lz = math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)
    nz = 1.0 / np.sqrt(1.0 + dz_dx ** 2 + dz_dy ** 2)
    shade = (-dz_dx * lx - dz_dy * ly + lz) * nz
    return np.clip(shade, 0.0, 1.0)


def _hfieldHeight(hfield01, relief, half_x, half_y, x, y):
    """Bilinearly samples a MuJoCo hfield (row 0 = -y, normalized 0..1) at world (x, y)."""
    nrow, ncol = hfield01.shape
    c = np.clip((x + half_x) / (2 * half_x) * (ncol - 1), 0, ncol - 1)
    r = np.clip((y + half_y) / (2 * half_y) * (nrow - 1), 0, nrow - 1)
    c0, r0 = int(c), int(r)
    c1, r1 = min(c0 + 1, ncol - 1), min(r0 + 1, nrow - 1)
    fc, fr = c - c0, r - r0
    h = (hfield01[r0, c0] * (1 - fc) * (1 - fr) + hfield01[r0, c1] * fc * (1 - fr)
         + hfield01[r1, c0] * (1 - fc) * fr + hfield01[r1, c1] * fc * fr)
    return float(h) * relief



def buildWorldModel(lat1, lon1, lat2, lon2, name, add_person=True, player_pos: utils.CoordinateSystem | None = None):
    """
    Builds a world representation from the elevation data file.

    Parameters:
    lat1, lon1: Coordinates of the southwest corner of the bounding box.
    lat2, lon2: Coordinates of the northeast corner of the bounding box.
    name: Name of the area.

    Returns:
    A compiled MuJoCo model of the terrain.
    """
    # OPENTOPO_API_KEY = os.environ.get("OPENTOPO_API_KEY")
    # dem_path = fetchOpenTopography(OPENTOPO_API_KEY, lat1, lon1, lat2, lon2, name)

    # Assume USGS data for area is already downloaded from TNIM
    dem_path = fetch_usgs(os.path.join("data", "usgs"), lat1, lon1, lat2, lon2, name)

    trails_data = getTrails(lat1, lon1, lat2, lon2,
                            cache_file=os.path.join("data", name + "_trails.json"))

    with rasterio.open(dem_path) as dataset:
        elevation_data = dataset.read(1).astype(np.float32)
        nodata = dataset.nodata
        transform = dataset.transform

    nrow, ncol = elevation_data.shape

    # Handle missing data
    if nodata is not None:
        elevation_data[elevation_data == nodata] = np.nan
    valid = np.isfinite(elevation_data)

    minimum = float(elevation_data[valid].min())
    maximum = float(elevation_data[valid].max())
    print(f"Elevation data range: min={minimum}, max={maximum}")

    # Fill missing data with the minimum so the heightfield has no holes/spikes.
    elevation_m = np.where(valid, elevation_data, minimum).astype(np.float32)

    # Real-world pixel size in metres (the GeoTIFF is in degrees).
    lat_mid = transform.f + transform.e * nrow / 2
    dx_m = abs(transform.a) * M_PER_DEG_LON_EQUATOR * math.cos(math.radians(lat_mid))
    dy_m = abs(transform.e) * M_PER_DEG_LAT
    # Heightfield vertices sit on pixel centres, so the span is (n - 1) pixels.
    half_x = (ncol - 1) * dx_m / 2
    half_y = (nrow - 1) * dy_m / 2
    relief = maximum - minimum if maximum > minimum else 1.0
    print(f"Terrain extent: {2*half_x:.0f} m x {2*half_y:.0f} m, relief {relief:.0f} m")

    # --- Trails --------------------------------------------------------------
    trail_lines = _trailPolylines(trails_data, ~transform)

    # Rasterize trails at DEM resolution and smooth the terrain under them.
    trail_mask_img = Image.new("L", (ncol, nrow), 0)
    mask_draw = ImageDraw.Draw(trail_mask_img)
    for pts in trail_lines:
        mask_draw.line(list(pts), fill=255, width=1)
    trail_mask = np.array(trail_mask_img) > 0

    padded = np.pad(elevation_m, 1, mode="edge")
    blurred = sum(padded[1 + dy:1 + dy + nrow, 1 + dx:1 + dx + ncol]
                  for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
    elevation_m[trail_mask] = blurred[trail_mask] #type: ignore


    
    
    hf_cell_m = max(HFIELD_TARGET_CELL_M, math.sqrt(4 * half_x * half_y / HFIELD_MAX_CELLS))
    hf_ncol = round(2 * half_x / hf_cell_m) + 1
    hf_nrow = round(2 * half_y / hf_cell_m) + 1

    fine_m = ndimage.zoom(elevation_m - minimum, (hf_nrow / nrow, hf_ncol / ncol),
                              order=3, mode="nearest", grid_mode=False).astype(np.float32) #type: ignore
    hf_nrow, hf_ncol = fine_m.shape #type: ignore


    # Trails at their real width, feathered, so they stay smoother than open ground.
    fine_trail_img = Image.new("L", (hf_ncol, hf_nrow), 0)
    fine_draw = ImageDraw.Draw(fine_trail_img)
    sx, sy = (hf_ncol - 1) / (ncol - 1), (hf_nrow - 1) / (nrow - 1)
    trail_px = max(1, round(TRAIL_WIDTH_M / hf_cell_m))
    for pts in trail_lines:
        fine_draw.line([(c * sx, r * sy) for c, r in pts], fill=255, width=trail_px)
    fine_trail = ndimage.gaussian_filter(np.asarray(fine_trail_img, np.float32) / 255.0, sigma=1.0)
    fine_trail = np.clip(fine_trail / max(fine_trail.max(), 1e-6), 0.0, 1.0)

    del fine_trail_img, fine_draw, trail_mask_img, mask_draw, padded, blurred

    

    # MuJoCo stores heights normalized to 0..1 and scales them by size[2]; the
    # geom is offset by hf_lo so z stays "metres above the DEM minimum".
    hf_lo, hf_hi = float(fine_m.min()), float(fine_m.max())
    hf_relief = hf_hi - hf_lo
    # MuJoCo's hfield row 0 is at -y (south), GeoTIFF row 0 is north.
    hfield01 = np.flipud((fine_m - hf_lo) / hf_relief).astype(np.float32)
    hfield_name = name + "_hfield.bin"
    with open(os.path.join("data", hfield_name), "wb") as f:
        np.array([hf_nrow, hf_ncol], dtype=np.int32).tofile(f)
        hfield01.tofile(f)

    # --- Texture -------------------------------------------------------------
    scale = max(1, TEXTURE_MAX_SIZE // max(ncol, nrow))
    tex_w, tex_h = (ncol - 1) * scale + 1, (nrow - 1) * scale + 1

    hi_elev = np.array(Image.fromarray(elevation_m, mode="F").resize((tex_w, tex_h), Image.BICUBIC)) # type: ignore
    hi_valid = np.array(Image.fromarray(valid.astype(np.uint8) * 255).resize((tex_w, tex_h), Image.NEAREST)) > 0 # type: ignore

    rgb = _colorize(np.clip((hi_elev - minimum) / relief, 0.0, 1.0))
    shade = _hillshade(hi_elev, dx_m / scale, dy_m / scale)
    rgb *= (0.45 + 0.75 * shade)[..., None]
    rgb[~hi_valid] = 0  # Black for missing data
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")

    draw = ImageDraw.Draw(img)
    trail_width = max(2, scale // 2)
    for pts in trail_lines:
        draw.line([(c * scale, r * scale) for c, r in pts],
                  fill=TRAIL_COLOR, width=trail_width, joint="curve")

    texture_name = name + "_terrain.png"
    img.save(os.path.join("data", texture_name))

    # Create mujoco world model
    spec = mujoco.MjSpec()
    spec.modelname = "terrain_model"
    # Resolve asset paths relative to the data folder, so the same relative
    # file name works both when compiling now and when loading data/<name>.xml.
    spec.modelfiledir = os.path.abspath("data")

    spec.worldbody.add_light(
        name="sun",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, 0, relief * 2], # At least twice as high as our terrain
        dir=[0.3, 0.3, -1],
        diffuse=[0.8, 0.8, 0.8],
        ambient=[0.35, 0.35, 0.35],
        specular=[0, 0, 0],
        castshadow=False,
    )

    # Top-down camera high enough that the entire heightfield fits in view.
    fovy = 45.0
    cam_height = relief + 1.1 * max(half_x, half_y) / math.tan(math.radians(fovy / 2))
    spec.worldbody.add_camera(
        name="main_camera",
        pos=[0, 0, cam_height],
        xyaxes=[1, 0, 0, 0, 1, 0],
        fovy=fovy,
    )

    spec.add_hfield(
        name="terrain",
        file=hfield_name,  # binary: int32 nrow, int32 ncol, float32[nrow*ncol]
        size=[half_x, half_y, hf_relief, max(hf_relief * 0.05, 1.0)],
    )

    spec.add_texture(
        name="terrain_texture",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=texture_name,
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
    )
    spec.add_material(
        name="terrain_material",
        textures=["", "terrain_texture"],  # slot 1 = mjTEXROLE_RGB
        texuniform=False,   # stretch the texture once over the whole hfield
        texrepeat=[1, 1],
        specular=0.0,
        shininess=0.0,
    )

    terrain_geom = spec.worldbody.add_geom()
    terrain_geom.name = "terrain_geom"
    terrain_geom.type = mujoco.mjtGeom.mjGEOM_HFIELD
    terrain_geom.hfieldname = "terrain"
    terrain_geom.material = "terrain_material"
    terrain_geom.pos = np.array([0, 0, hf_lo], dtype=np.float64)

    # Rendering settings for a scene that is kilometres across.
    spec.stat.center = np.array([0, 0, relief / 2], dtype=np.float64)
    spec.stat.extent = math.hypot(half_x, half_y)
    spec.visual.global_.elevation = -60
    spec.visual.global_.azimuth = 90
    # znear/zfar are in units of stat.extent (kilometres here), not metres.
    # Keep the near plane at ~5 cm so a 1.3 m robot isn't clipped when zoomed in.
    spec.visual.map.znear = 0.05 / spec.stat.extent
    spec.visual.map.zfar = 3.0

    if add_person:
        # g1_mjx.xml uses only sphere/capsule/box colliders. MJX can't collide a
        # heightfield with cylinders (g1.xml's shoulders), and mesh colliders are slow.
        xml = ""
        with open(os.path.join("robot", "g1_mjx.xml"), "r", encoding="utf-8") as xml_file:
            xml = xml_file.read()
        
        xml = xml.replace('<compiler angle="radian" meshdir="assets"/>', '<compiler angle="radian" meshdir="./robot/assets"/>') # Make sure assts are
        utils.import_mujoco_xml_to_spec(spec, xml, frame_name="person_frame")

        # Solver settings matching g1_mjx.xml (attaching a body doesn't copy <option>).
        spec.option.timestep = 0.004
        spec.option.iterations = 5
        spec.option.ls_iterations = 8
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP

        # g1_mjx.xml disables all automatic contacts (contype=conaffinity=0), so
        # every contact must be an explicit pair, as in robot/scene_mjx.xml.
        for side in ("left", "right"):
            for i in (1, 2, 3):
                spec.add_pair(name=f"{side}_foot{i}_terrain", geomname1=f"{side}_foot{i}_collision",
                              geomname2="terrain_geom", condim=3, solref=[0.008, 1],
                              friction=[1, 1, 0.005, 0.0001, 0.0001])
            for part in ("hand", "shoulder_yaw", "elbow_yaw", "wrist", "hip", "thigh", "shin"):
                spec.add_pair(name=f"{side}_{part}_terrain", geomname1=f"{side}_{part}_collision",
                              geomname2="terrain_geom", condim=3)
        for part in ("pelvis", "torso", "head"):
            spec.add_pair(name=f"{part}_terrain", geomname1=f"{part}_collision",
                          geomname2="terrain_geom", condim=3)

        # Self-collision pairs from robot/scene_mjx.xml.
        self_pairs = [
            ("left_foot_box", "right_foot_box"),
            ("left_foot_box", "right_shin"), ("right_foot_box", "left_shin"),
            ("left_foot_box", "right_linkage_brace"), ("right_foot_box", "left_linkage_brace"),
            ("left_hand", "left_hip"), ("right_hand", "right_hip"),
            ("left_hand", "left_thigh"), ("right_hand", "right_thigh"),
            ("left_shin", "right_shin"),
            ("torso", "left_shoulder_yaw"), ("torso", "right_shoulder_yaw"),
            ("torso", "left_elbow_yaw"), ("torso", "right_elbow_yaw"),
            ("torso", "left_wrist"), ("torso", "right_wrist"),
            ("torso", "left_hand"), ("torso", "right_hand"),
            ("left_thigh", "right_thigh"),
            ("left_shin", "right_thigh"), ("right_shin", "left_thigh"),
            ("left_shin", "right_hip"), ("right_shin", "left_hip"),
            ("left_hip", "right_thigh"), ("right_hip", "left_thigh"),
            ("left_hand", "right_hand"),
        ]
        for a, b in self_pairs:
            spec.add_pair(name=f"{a}_{b}", geomname1=f"{a}_collision",
                          geomname2=f"{b}_collision", condim=1)

        # Spawn just above the actual ground at (0, 0) instead of above the
        # highest peak, so the robot doesn't free-fall hundreds of metres.

        if player_pos is not None:
            player_x, player_y = player_pos.to_world(os.path.join("data", name + ".tif"))
        else:
            player_x, player_y = 0.0, 0.0
        print(f"Spawning player at world (x, y) = ({player_x:.2f}, {player_y:.2f})")
        ground_z = hf_lo + _hfieldHeight(hfield01, hf_relief, half_x, half_y, player_x, player_y)
        pelvis = spec.body("pelvis")

        
        pelvis.pos = np.array([player_x, player_y, ground_z + 0.8], dtype=np.float64)  # g1 pelvis stands ~0.79 m high

        # Chase camera; select it in the viewer's Rendering > Camera list (or press ']').
        pelvis.add_camera(
            name="follow",
            mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
            pos=[-10, 0, 3],
            xyaxes=[0, -1, 0, 0.3, 0, 1],
            quat=[-1, 0, 0, -1]
        )
    model = spec.compile()
    with open(os.path.join("data", name + ".xml"), "w", encoding="utf-8") as f:
        f.write(spec.to_xml())

    del spec

    return (model, dem_path)


def build_flat_world(name="flat_terrain", hfield01=None, half_x=100, half_y=100, relief=0.1):
    """
    Builds a world representation: flat by default, or the heights in hfield01
    (normalized 0..1, row 0 = -y) scaled by relief metres over 2*half_x by 2*half_y metres.

    Returns:
    A compiled MuJoCo model of the terrain.
    """
    spec = mujoco.MjSpec()
    spec.modelname = name
    spec.modelfiledir = os.path.abspath("data")

    spec.worldbody.add_light(
        name="sun",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, 0, 100 * 2], # At least twice as high as our terrain
        dir=[0.3, 0.3, -1],
        diffuse=[0.8, 0.8, 0.8],
        ambient=[0.35, 0.35, 0.35],
        specular=[0, 0, 0],
        castshadow=False,
    )
    
    if hfield01 is None:
        hfield01 = np.zeros((512, 512), dtype=np.float32)
    nrow, ncol = hfield01.shape
    terrain_hfield = spec.add_hfield(
        name="terrain",
        nrow=nrow,
        ncol=ncol,
        size=[half_x, half_y, relief, 0.1],
    )

    terrain_hfield.file = f"{name}_hfield.bin"  # binary: int32 nrow, int32 ncol, float32[nrow*ncol]
    with open(os.path.join("data", terrain_hfield.file), "wb+") as f:
        np.array([nrow, ncol], dtype=np.int32).tofile(f)
        np.asarray(hfield01, dtype=np.float32).tofile(f)

    spec.add_material(
        name="flat_material",
        rgba=[0.5, 0.5, 0.5, 1.0],  # Grey color
        specular=0.5,
        shininess=0.5
    )

    terrain_geom = spec.worldbody.add_geom()
    terrain_geom.name = "terrain_geom"
    terrain_geom.type = mujoco.mjtGeom.mjGEOM_HFIELD
    terrain_geom.hfieldname = "terrain"
    terrain_geom.material = "flat_material"
    terrain_geom.pos = np.array([0, 0, 0], dtype=np.float64)





    # Attach player
    xml = ""
    with open(os.path.join("robot", "g1_mjx.xml"), "r", encoding="utf-8") as xml_file:
        xml = xml_file.read()
    xml = xml.replace('<compiler angle="radian" meshdir="assets"/>', '<compiler angle="radian" meshdir="./robot/assets"/>') # Make sure assts are
    utils.import_mujoco_xml_to_spec(spec, xml, frame_name="person_frame")

    # Solver settings matching g1_mjx.xml (attaching a body doesn't copy <option>).
    spec.option.timestep = 0.004
    spec.option.iterations = 5
    spec.option.ls_iterations = 8
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP

    # g1_mjx.xml disables all automatic contacts (contype=conaffinity=0), so
    # every contact must be an explicit pair, as in robot/scene_mjx.xml.
    for side in ("left", "right"):
        for i in (1, 2, 3):
            spec.add_pair(name=f"{side}_foot{i}_terrain", geomname1=f"{side}_foot{i}_collision",
                            geomname2="terrain_geom", condim=3, solref=[0.008, 1],
                            friction=[1, 1, 0.005, 0.0001, 0.0001])
        for part in ("hand", "shoulder_yaw", "elbow_yaw", "wrist", "hip", "thigh", "shin"):
            spec.add_pair(name=f"{side}_{part}_terrain", geomname1=f"{side}_{part}_collision",
                            geomname2="terrain_geom", condim=3)
    for part in ("pelvis", "torso", "head"):
        spec.add_pair(name=f"{part}_terrain", geomname1=f"{part}_collision",
                        geomname2="terrain_geom", condim=3)

    # Self-collision pairs from robot/scene_mjx.xml.
    self_pairs = [
        ("left_foot_box", "right_foot_box"),
        ("left_foot_box", "right_shin"), ("right_foot_box", "left_shin"),
        ("left_foot_box", "right_linkage_brace"), ("right_foot_box", "left_linkage_brace"),
        ("left_hand", "left_hip"), ("right_hand", "right_hip"),
        ("left_hand", "left_thigh"), ("right_hand", "right_thigh"),
        ("left_shin", "right_shin"),
        ("torso", "left_shoulder_yaw"), ("torso", "right_shoulder_yaw"),
        ("torso", "left_elbow_yaw"), ("torso", "right_elbow_yaw"),
        ("torso", "left_wrist"), ("torso", "right_wrist"),
        ("torso", "left_hand"), ("torso", "right_hand"),
        ("left_thigh", "right_thigh"),
        ("left_shin", "right_thigh"), ("right_shin", "left_thigh"),
        ("left_shin", "right_hip"), ("right_shin", "left_hip"),
        ("left_hip", "right_thigh"), ("right_hip", "left_thigh"),
        ("left_hand", "right_hand"),
    ]
    for a, b in self_pairs:
        spec.add_pair(name=f"{a}_{b}", geomname1=f"{a}_collision",
                        geomname2=f"{b}_collision", condim=1)

    # Spawn just above the actual ground at (0, 0) instead of above the
    # highest peak, so the robot doesn't free-fall hundreds of metres.

    # No DEM here, so there is no GeoTIFF to convert coordinates with: spawn at the origin.
    player_x, player_y = 0.0, 0.0
    print(f"Spawning player at world (x, y) = ({player_x:.2f}, {player_y:.2f})")
    ground_z = 0.0  # Flat terrain, so ground_z is 0.0
    pelvis = spec.body("pelvis")

    
    pelvis.pos = np.array([player_x, player_y, ground_z + 0.8], dtype=np.float64)  # g1 pelvis stands ~0.79 m high

    # Chase camera; select it in the viewer's Rendering > Camera list (or press ']').
    pelvis.add_camera(
        name="follow",
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
        pos=[-10, 0, 3],
        xyaxes=[0, -1, 0, 0.3, 0, 1],
        quat=[-1, 0, 0, -1]
    )


    model = spec.compile()
    with open(os.path.join("data", f"{name}.xml"), "w", encoding="utf-8") as f:
        f.write(spec.to_xml())

    del spec

    return model