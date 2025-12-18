import re
import math
from typing import Literal, Dict, Tuple, Union
import numpy as np
from lucida.geometry.backend import xp, xp_float


DistortionModel = Literal['none', 'simple', 'standard', 'rational', 'thinprism', 'tilted', 'fisheye']

ExtrinsicsConvention = Literal['w2c', 'world-to-cam', 'world-to-camera', 'c2w', 'cam-to-world', 'camera-to-world']

CoordinateSystem = Literal['lucida', 'opencv', 'colmap', 'opengl', 'blender', 'godot', 'maya',
'mitsuba', 'nerf', 'pytorch3d', '3dsmax', 'autocad', 'sketchup', 'cryengine', 'matplotlib',
'unity', 'lightwave', 'cinema4d', 'directx', 'unreal']



def dist_coeffs_names(model: 'DistortionModel'):
    match model:
        case 'none':
            return []  # no distortion
        case 'simple':
            return ['k1', 'k2', 'p1', 'p2']
        case 'standard':
            return ['k1', 'k2', 'p1', 'p2', 'k3']
        case 'rational':
            return ['k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6']
        case 'thinprism':
            return ['k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6', 's1', 's2', 's3', 's4']
        case 'tilted':
            return ['k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6', 's1', 's2', 's3', 's4', 'tx', 'ty']
        case 'fisheye':
            return ['k1', 'k2', 'k3', 'k4']  # (Kannala-Brandt model)
        case _:
            return []


sensors: Dict[str, Tuple[float, float]] = {
            '1/10"': (1.28, 0.96),
            '1/8"': (1.60, 1.20),
            '1/4"': (3.20, 2.40),
            # '1/4"': (3.60, 2.70), # Sometimes 1/4" is this...
            '1/3.6"': (4.00, 3.00),
            '1/3.4"': (4.23, 3.17),
            '1/3.2"': (4.5, 3.37),
            '1/3.09"': (4.66, 3.5),
            '8 mm': (4.80, 3.50),
            '1/3"': (4.80, 3.60),
            '1/2.9"': (4.98, 3.74),
            '1/2.7"': (5.33, 4.00),
            'Super 8': (5.79, 4.01),
            '1/2.5"': (5.75, 4.32),
            '1/2.4"': (5.90, 4.43),
            '1/2.35"': (6.03, 4.52),
            '1/2.33"': (6.08, 4.56),
            '1/2.3"': (6.16, 4.62),
            '1/2"': (6.40, 4.80),
            '1/1.9"': (6.74, 5.05),
            '1/1.8"': (7.11, 5.33),
            '1/1.76"': (7.27, 5.46),
            '1/1.75"': (7.31, 5.49),
            '1/1.72"': (7.44, 5.58),
            '1/1.7"': (7.53, 5.64),
            '1/1.65"': (7.76, 5.81),
            '1/1.63"': (7.85, 5.89),
            '1/1.6"': (8.00, 6.00),
            '1/1.43"': (8.96, 6.3),
            '2/3"': (8.80, 6.60),
            '1/1.33"': (9.60, 7.20),
            '1/1.3"': (9.60, 7.20),
            '16 mm': (10.26, 7.49),
            'Super 16': (12.52, 7.41),
            '1"': (13.20, 9.75),
            '1.1"': (14.10, 10.30),
            'Four thirds': (17.30, 13.00),
            'Micro four thirds': (17.30, 13.00),
            '4/3"': (17.30, 13.00),
            '1.5"': (18.70, 14.00),
            'APS-C': (23.60, 15.60),
            'APS-C (Canon)': (22.30, 14.90),
            '35 mm': (22.00, 16.00),
            'APS-H': (27.90, 18.60),
            'Super 35': (24.89, 18.66),
            'Full frame': (36.00, 24.00),
            'Medium-format': (44.00, 33.00),
            'IMAX': (70.41, 52.63),
        }

class SensorConverter:

    # Pre-calculate diagonals for reverse lookup efficiency
    # Format: {diagonal_mm: 'name'}
    diag_lookup = {}
    for k, v in sensors.items():
        diag_lookup[np.linalg.norm(v)] = k

    @staticmethod
    def _clean_float(match):
        original_str = match.group()
        value = float(original_str)
        nearest_int = int(round(value))
        if math.isclose(value, nearest_int, abs_tol=1e-5):
            return str(nearest_int)
        return original_str

    @classmethod
    def _clean_str(cls, s: str) -> str:
        no_quotes = s.strip().replace("'", "").replace('"', '').lower() # remove all quotes
        mm_spaced = no_quotes.replace('mm', ' mm') # add a space before "mm"
        super_spaced = re.sub('^super(-?)', 'super ', mm_spaced) # add a space after "Super"
        format_format = re.sub(r'(?<=\w)\s+format', '-format', super_spaced) # make sure it's "-format"
        clean_spaces = re.sub(r'(?<=\w)\s{2,}', ' ', format_format) # remove any duplicated spaces
        final = re.sub(r'-?\b\d+\.\d+\b', cls._clean_float, clean_spaces) # strip trailing zeros from natural numbers
        return final

    @classmethod
    def get_dims(cls, identifier: str) -> Tuple[float, float, float]:
        """
        Input: sensor name (e.g., '1/2.3"')
        Output: (width, height, diagonal) in mm
        """
        clean_key = cls._clean_str(identifier)

        # Try exact match (case insensitive)
        for name, dims in sensors.items():
            if cls._clean_str(name) == clean_key:
                return *dims, float(np.linalg.norm(dims))

        # Try parsing "width x height" format
        dims_match = re.search(r'([\d\.]+)\s*(,|;|\*|x)\s*([\d\.]+)', identifier)
        if dims_match:
            w = float(dims_match.group(1))
            h = float(dims_match.group(2))
            return w, h, float(np.linalg.norm([w, h]))

        # Fallback: Vidicon calculation for unknown "inch" formats
        try:
            val = clean_key
            if '/' in val:
                num, den = val.split('/')
                inches = float(num) / float(den)
            else:
                inches = float(val)

            factor = 1.5875 if inches >= 0.5 else 1.4111
            diag_mm = (inches * 25.4) / factor

            # If not in dict, we assume 4:3 aspect ratio
            w = diag_mm * 0.8  # cos(arctan(3/4))
            h = diag_mm * 0.6  # sin(arctan(3/4))

            return round(w, 2), round(h, 2), round(diag_mm, 2)

        except ValueError as e:
            raise ValueError(f"Unkown identifier: {identifier}")

    @staticmethod
    def get_name(val: Union[float, Tuple[float, float]]) -> str:
        """
        Input: Either a single float (diagonal mm) or a tuple of (width, height).
        Output: The closest matching standard name.
        """
        target_w, target_h, target_d = None, None, None

        # Input is (width, height)
        if isinstance(val, (tuple, list)):
            target_w, target_h = val
            target_d = math.sqrt(target_w ** 2 + target_h ** 2)

            # Try to match w/h closely (Euclidean distance)
            best_name = None
            min_dist = float('inf')

            for name, (w, h) in sensors.items():
                dist = (w - target_w) ** 2 + (h - target_h) ** 2
                if dist < min_dist:
                    min_dist = dist
                    best_name = name

            # If match is very close (within 1 mm squared error) return it
            if min_dist < 1.0:
                return best_name

        # Input is float (diagonal or inch fraction converted to float?)
        # If input is small (< 2.0), we assume it's inches and convert to diag mm first
        if isinstance(val, (int, float)):
            if val < 2.0:
                factor = 1.5875 if val >= 0.5 else 1.4111
                target_d = (val * 25.4) / factor
            else:
                target_d = val

        # Find closest diagonal in dictionary
        best_name = None
        min_diff = float('inf')

        for name, (w, h) in sensors.items():
            d = math.sqrt(w ** 2 + h ** 2)
            diff = abs(d - target_d)
            if diff < min_diff:
                min_diff = diff
                best_name = name

        return best_name


# ──────────────────────────────── Coordinates transformations ────────────────────────────────


# Matrices that convert from lucida to CoordinateSystems target
coordinate_systems: Dict['CoordinateSystem', xp.ndarray] = {

    # Group 1: Computer vision standard
    # Target: X-Right, Y-Down, Z-Forward
    **dict.fromkeys(['lucida', 'opencv', 'colmap'],
                    xp.array([
                        [1, 0, 0, 0],   # identity matrix, no change
                        [0, 1, 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1]
                    ], dtype=xp_float)),

    # Group 2: Computer graphics standard
    # Target: X-Right, Y-Up, Z-Back
    # Transformation: Rotate 180 deg around X-axis
    **dict.fromkeys(['opengl', 'blender', 'godot', 'maya', 'mitsuba', 'nerf'],
                    xp.array([
                        [1,  0,  0,  0],
                        [0, -1,  0,  0],
                        [0,  0, -1,  0],
                        [0,  0,  0,  1]
                    ], dtype=xp_float)),

    # Group 3: PyTorch3D
    # Target: X-Left, Y-Up, Z-Forward
    # Transformation: Rotate 180 deg around Z-axis (relative to OpenGL), 
    # or reflect X and Y relative to Lucida
    'pytorch3d': xp.array([
        [-1,  0,  0,  0],
        [ 0, -1,  0,  0],
        [ 0,  0,  1,  0],
        [ 0,  0,  0,  1]
    ], dtype=xp_float),

    # Group 4: Engineering / CAD / Plotting
    # Target: X-Right, Y-Forward, Z-Up
    # Transformation: Rotate -90 deg around X-axis
    **dict.fromkeys(['3dsmax', 'autocad', 'sketchup', 'cryengine', 'matplotlib'],
                    xp.array([
                        [1,  0,  0,  0],
                        [0,  0,  1,  0],
                        [0, -1,  0,  0],
                        [0,  0,  0,  1]
                    ], dtype=xp_float)),

    # Group 5: Left-Handed Y-Up
    # Target: X-Right, Y-Up, Z-Forward
    # Transformation: Flip Y-axis
    # Note: Determinant is -1 (Reflection)
    **dict.fromkeys(['unity', 'lightwave', 'cinema4d', 'directx'],
                    xp.array([
                        [1,  0,  0,  0],
                        [0, -1,  0,  0],
                        [0,  0,  1,  0],
                        [0,  0,  0,  1]
                    ], dtype=xp_float)
                    ),

    # Group 6: Left-handed Z-Up
    # Target: X-Forward, Y-Right, Z-Up
    # Transformation:
    #   Source X (Right)   -> Target Y (Right)
    #   Source Y (Down)    -> Target -Z (Down)
    #   Source Z (Forward) -> Target X (Forward)
    'unreal': xp.array([
        [0,  0,  1,  0],
        [1,  0,  0,  0],
        [0, -1,  0,  0],
        [0,  0,  0,  1]
    ], dtype=xp_float),
}

# Mapping for metadata descriptions
systems_axes_desc: Dict['CoordinateSystem', str] = {

    # ─── Left handed ───

    # +Y up, +X right, +Z look dir
    'unity': 'X-Right, Y-Up, Z-Forward',
    'lightwave': 'X-Right, Y-Up, Z-Forward',
    'cinema4d': 'X-Right, Y-Up, Z-Forward',
    'directx': 'X-Right, Y-Up, Z-Forward',

    # +Z up, +Y right, +X look dir
    'unreal': 'X-Forward, Y-Right, Z-Up',

    # ─── Right handed ───

    # +Y up, +X right, -Z look dir
    # The standard "Computer graphics" convention
    'opengl': 'X-Right, Y-Up, Z-Back',
    'blender': 'X-Right, Y-Up, Z-Back', # Only for cameras/matrices!! Blender is otherwise X-Right, Y-Forward, Z-Up
    'godot': 'X-Right, Y-Up, Z-Back',   # Vector3.FORWARD is (0, 0, -1)
    'maya': 'X-Right, Y-Up, Z-Back',
    'mitsuba': 'X-Right, Y-Up, Z-Back', # Mitsuba 2/3
    'nerf': 'X-Right, Y-Up, Z-Back',

    # +Y up, -X right, +Z look dir
    # "Computer graphics" convention *but rotated 180 deg around Y*
    # so X points left relative to the screen/viewer
    'pytorch3d': 'X-Left, Y-Up, Z-Forward',

    # +Z up, +X right, +Y look dir
    # The standard "Engineering/CAD" convention
    '3dsmax': 'X-Right, Y-Forward, Z-Up',
    'autocad': 'X-Right, Y-Forward, Z-Up',
    'sketchup': 'X-Right, Y-Forward, Z-Up',
    'cryengine': 'X-Right, Y-Forward, Z-Up',
    'matplotlib': 'X-Right, Y-Forward, Z-Up',

    # -Y up, +X right, +Z look dir
    # The standard "Computer vision" convention
    'lucida': 'X-Right, Y-Down, Z-Forward',
    'opencv': 'X-Right, Y-Down, Z-Forward',
    'colmap': 'X-Right, Y-Down, Z-Forward',

}

##

def _get_origin_cam(rig: 'CameraRig'):
    # TODO: Integrate this somewhere AND decide on a standard for the metadata keys...

    if 'origin' in rig.metadata:
        origin_val = rig.metadata['origin']
        if origin_val.startswith('camera:'):
            cam_name = origin_val.split(':')[-1]
            origin_cam = rig[cam_name]
    elif 'origin_camera' in rig.metadata:
        origin_val = rig.metadata['origin_camera']
        origin_cam = rig[origin_val]
    else:
        # Fallback to first camera (for now)
        origin_cam = rig[0]

    # Try to see if one (and only one) camera looks like the origin
    non_orig_cam = np.zeros(len(rig), dtype=bool)
    for i, cam in enumerate(rig):
        if cam.extrinsics.is_set:
            non_orig_cam[i] = True
    if np.sum(~non_orig_cam) == 1:
        origin_cam = rig[int(np.argwhere(~non_orig_cam).squeeze())]

    return origin_cam