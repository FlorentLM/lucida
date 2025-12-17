import re
import math
from typing import Literal, Dict, Tuple, Union
import numpy as np
from lucida.geometry.backend import xp, xp_float


DistortionModel = Literal['none', 'simple', 'standard', 'rational', 'thinprism', 'tilted', 'fisheye']

ExtrinsicsConvention = Literal['w2c', 'world-to-cam', 'world-to-camera', 'c2w', 'cam-to-world', 'camera-to-world']

CoordinateSystem = Literal['matplotlib', 'opencv', 'colmap', 'opengl', 'blender', 'nerf']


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
            '1/3.6"': (4, 3),
            '1/3.4"': (4.23, 3.17),
            '1/3.2"': (4.5, 3.37),
            '1/3.09"': (4.66, 3.5),
            '8 mm': (4.8, 3.5),
            '1/3"': (4.8, 3.6),
            '1/2.9"': (4.98, 3.74),
            '1/2.7"': (5.33, 4),
            'Super 8': (4.8, 3.5),
            '1/2.5"': (5.75, 4.32),
            '1/2.4"': (5.90, 4.43),
            '1/2.35"': (6.03, 4.52),
            '1/2.33"': (6.08, 4.56),
            '1/2.3"': (6.16, 4.62),
            '1/2"': (6.4, 4.8),
            '1/1.9"': (6.74, 5.05),
            '1/1.8"': (7.11, 5.33),
            '1/1.76"': (7.27, 5.46),
            '1/1.75"': (7.31, 5.49),
            '1/1.72"': (7.44, 5.58),
            '1/1.7"': (7.53, 5.64),
            '1/1.65"': (7.76, 5.81),
            '1/1.63"': (7.85, 5.89),
            '1/1.6"': (8, 6),
            '2/3"': (8.8, 6.6),
            '1/1.33"': (9.6, 7.2),
            '16 mm': (10.26, 7.49),
            'Super 16': (12.52, 7.41),
            '1"': (13.2, 8.8),
            '1.1"': (14.1, 10.3),
            'Four thirds': (17.3, 13),
            '4/3"': (17.3, 13),
            '1.5"': (18.7, 14),
            'APS-C': (23.60, 15.60),
            'APS-C (Canon)': (22.30, 14.90),
            '35 mm': (22.00, 16.00),
            'APS-H': (27.90, 18.60),
            'Super 35': (24.89, 18.66),
            'Full frame': (36.00, 24.00),
            'Medium-format': (44.00, 33.00),
            '645 medium-format': (42.00, 56.00),
            'IMAX': (70.41, 52.63),
        }

class SensorConverter:
    # TODO: Unused for now but could be useful

    def __init__(self):

        self.sensors = sensors

        # Pre-calculate diagonals for reverse lookup efficiency
        # Format: {diagonal_mm: 'name'}
        self._diag_lookup = {}
        for k, v in self.sensors.items():
            self._diag_lookup[np.linalg.norm(v)] = k

    def _clean_str(self, s: str) -> str:
        return s.strip().replace("'", "").replace('"', '').lower()

    def get_dims(self, identifier: str) -> Tuple[float, float, float]:
        """
        Input: sensor name (e.g., '1/2.3"')
        Output: (width, height, diagonal) in mm
        """
        clean_key = self._clean_str(identifier)

        # Try exact match (case insensitive)
        for name, dims in self.sensors.items():
            if self._clean_str(name) == clean_key:
                return (*dims, math.sqrt(dims[0] ** 2 + dims[1] ** 2))

        # Try parsing "width x height" format
        dims_match = re.search(r'([\d\.]+)\s*x\s*([\d\.]+)', identifier)
        if dims_match:
            w = float(dims_match.group(1))
            h = float(dims_match.group(2))
            return w, h, math.sqrt(w ** 2 + h ** 2)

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

            return (round(w, 2), round(h, 2), round(diag_mm, 2))

        except ValueError:
            raise ValueError(f"Could not parse sensor string: {identifier}")

    def get_name(self, val: Union[float, Tuple[float, float]]) -> str:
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

            for name, (w, h) in self.sensors.items():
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

        for name, (w, h) in self.sensors.items():
            d = math.sqrt(w ** 2 + h ** 2)
            diff = abs(d - target_d)
            if diff < min_diff:
                min_diff = diff
                best_name = name

        return best_name


# Matrices that convert *from* lucida (= OpenCV standard) *to* CoordinateSystems target

coordinate_systems: Dict['CoordinateSystem', xp.ndarray] = {

    # OpenCV / Colmap: X-Right, Y-Down, Z-Forward
  **dict.fromkeys(['opencv', 'colmap'],
                  xp.eye(4, dtype=xp_float)
                  ),

    # Matplotlib, OpenGL / Blender / NeRF: X-Right, Y-Up, Z-Back
    # (= rotation of 180 deg around X-axis = this effectively flips Y and Z axes)
  **dict.fromkeys(['matplotlib', 'opengl', 'blender', 'nerf'],
                  xp.array([
                      [1, 0, 0, 0],
                      [0, -1, 0, 0],
                      [0, 0, -1, 0],
                      [0, 0, 0, 1]
                  ], dtype=xp_float)
                  )
}
