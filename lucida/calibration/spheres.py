from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from lucida.geometry import (
    apply_distortion, edges, find_circles, fit_cone, intersect_cones, norm_to_px, norm_to_ray, ray_distance, undistort_to_norm
)

if TYPE_CHECKING:
    from lucida.core.camera_rig import CameraRig


@dataclass
class Sphere2D:
    """Image of a sphere in a view"""
    center: np.ndarray      # Position (x,y in px) of the image's centre (without intrinsics: centre of the outline)
    radius: float           # px
    outline: np.ndarray     # px
    blur: float             # Gaussian sigma (px)


@dataclass
class Sphere3D:
    """Sphere in the 3D scene"""
    center: np.ndarray      # Position (x,y,z in world coords)
    diameter: float         # in world coords
    rms: float              # RMS of the outlines' points (px)
    per_camera: Dict[str, dict]     # 'diameter' and 'shift' (px) in each camera, 'noise' (px) of the outline
    images: Dict[str, Sphere2D] = field(default_factory=dict)    # per camera (if seen / found)


def find_spheres(
        image: ArrayLike,
        K: Optional[ArrayLike] = None,
        D: Optional[ArrayLike] = None,
        radius: Tuple[float, Optional[float]] = (8.0, None),
        dark: bool = True,
        distortion_model: str = 'standard'
    ) -> List[Sphere2D]:
    """
    Detect spheres in an image.

    Args:
        image: Image data (uint8, grayscale or RGB)
        K, D: Optional, intrinsics and distortion. Without, the centres are those of the outlines
            (i.e. not exactly where the real centres are because of perspective and distortion)
        radius: Smallest and largest radius in the image, in px
        dark: True = spheres are darker than the background, False = spheres are brighter than the background
        distortion_model: Distortion model of D

    Returns:
        The spheres found (largest first)
    """

    image = np.asarray(image)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if not dark:
        image = 255 - image
    if K is not None:
        K, D = np.asarray(K, dtype=np.float64), np.asarray(D, dtype=np.float64)

    r_min = radius[0]
    r_max = radius[1] or min(image.shape) / 2

    smooth = cv2.GaussianBlur(image, (5, 5), 0)

    share = min(50 * np.pi * r_min ** 2 / smooth.size, 50.0)    # % half of smallest sphere
    lo, hi = np.percentile(smooth, [share, 99.5])
    noise = 1.48 * np.median(cv2.absdiff(image, smooth))
    if hi - lo < max(20, 4 * noise):
        return []

    h, w = image.shape
    bounds = np.array([2, 2]), np.array([w - 3, h - 3])

    # Lighting and spheres shade vary so we use several thresholds
    candidates = []
    for level in np.linspace(lo, hi, 9)[1:-1]:
        _, mask = cv2.threshold(smooth, level, 255, cv2.THRESH_BINARY_INV)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

        for contour, (_, _, _, parent) in zip(contours, hierarchy[0] if contours else ()):
            if parent != -1 or len(contour) <= 4 * r_min or min(cv2.boundingRect(contour)[2:]) <= 1.5 * r_min:
                continue

            points = contour[:, 0].astype(np.float64)
            inside = ((points > bounds[0]) & (points < bounds[1])).all(axis=1)

            # One sphere alone: an ellipse
            if inside.all():
                ellipse = cv2.fitEllipse(contour)
                b, a = sorted(ellipse[1])

                if b > 0.6 * a and abs(cv2.contourArea(contour) / (np.pi * a * b / 4) - 1) < 0.04:
                    if r_min <= (a + b) / 4 <= r_max:
                        candidates.append(ellipse)
                    continue

            # Spheres that touch, or with their shadow
            points = points[inside]
            if len(points) > 1500:
                points = points[np.linspace(0, len(points) - 1, 1500).astype(int)]

            for c, r in zip(*find_circles(points, (r_min, r_max), bounds)):
                candidates.append((tuple(c), (2 * r, 2 * r), 0.0))

    # Same sphere at several thresholds -> middle one
    groups = []
    for e in candidates:
        r = np.mean(e[1]) / 2
        group = next(
            (g for g in groups
             if np.hypot(*np.subtract(e[0], g[0][0])) < 0.3 * r
             and 0.8 < r / (np.mean(g[0][1]) / 2) < 1.25), None)
        groups.append([e]) if group is None else group.append(e)

    found = []
    for group in groups:
        group.sort(key=lambda e: np.mean(e[1]))

        refined = edges.refine_disc(image, group[len(group) // 2])
        if refined is None:
            continue

        outline, ellipse, blur = refined
        center, radius = np.array(ellipse[0]), sum(ellipse[1]) / 4

        # The rays to the outline are a cone around the one to the centre
        if K is not None:
            axis, _ = fit_cone(norm_to_ray(undistort_to_norm(outline, K, D, distortion_model)))
            center = norm_to_px(apply_distortion(axis[None, :2] / axis[2], D, distortion_model), K)[0]

        if r_min <= radius <= r_max and all(np.hypot(*(center - s.center)) > 0.5 * max(radius, s.radius) for s in found):
            found.append(Sphere2D(center=center, radius=radius, outline=outline, blur=blur))

    return sorted(found, key=lambda s: -s.radius)


def fit_sphere(rig: 'CameraRig', outlines: Dict[str, np.ndarray]) -> Sphere3D:
    """
    Fit a 3D sphere to its outlines seen by several cameras.

    Args:
        rig: Calibrated rig
        outlines: Points (M, 2) of the sphere's outline in each camera {camera: points}, in px (at least 2 cameras)
    """

    names = list(outlines)
    if len(names) < 2:
        raise ValueError("At least 2 cameras are needed.")

    rays = []
    for name in names:
        origins, directions = (np.asarray(v, dtype=np.float64) for v in rig[name].raycast(outlines[name]))
        rays.append((origins[0], directions[np.isfinite(directions).all(axis=1)]))

    origins = np.stack([o for o, _ in rays])
    axes, angles = (np.stack(v) for v in zip(*[fit_cone(d) for _, d in rays]))

    center, radius = intersect_cones(origins, axes, angles)
    k = np.array([rig[name].intrinsics.f for name in names]) / np.linalg.norm(center - origins, axis=1)     # px per unit of length

    def residuals(x):
        return np.concatenate([(ray_distance(x[:3], o, d) - x[3]) * kc for (o, d), kc in zip(rays, k)])

    sol = least_squares(residuals, [*center, radius], loss='soft_l1', f_scale=0.5, x_scale='jac')
    center, radius = sol.x[:3], sol.x[3]

    per_camera = {}
    for name, (o, d), kc in zip(names, rays, k):
        # this camera's own radius and shift
        forward = (center - o) / np.linalg.norm(center - o)
        u = np.linalg.svd(forward[None])[2][1:]     # (2, 3), across the axis
        t = o + (d @ (center - o))[:, None] * d - center
        r = np.linalg.norm(t, axis=1)
        M = np.column_stack([np.ones(len(r)), t @ u.T / r[:, None]])
        coef = np.linalg.lstsq(M, (r - radius) * kc, rcond=None)[0]

        per_camera[name] = {
            'diameter': float(2 * (radius + coef[0] / kc)),
            'shift': float(np.hypot(*coef[1:])),
            'noise': float(np.std((r - radius) * kc - M @ coef))
        }

    return Sphere3D(
        center=center,
        diameter=float(2 * radius),
        rms=float(np.sqrt(np.mean(residuals(sol.x) ** 2))),
        per_camera=per_camera
    )


def locate_spheres(
        rig: 'CameraRig',
        images: Union[Dict[str, ArrayLike], Sequence[Optional[ArrayLike]]],
        diameter: Optional[float] = None,
        min_cameras: int = 2,
        radius: Tuple[float, Optional[float]] = (8.0, None),
        dark: bool = True,
        tolerance: float = 0.15
) -> List[Sphere3D]:
    """
    Spheres seen by a calibrated rig, from synchronised images.

    Args:
        rig: Calibrated rig
        images: One image per camera {camera name: image}, or in the rig's order (None where missing)
        diameter: Optional, expected diameter (rig's units): the other round things are ignored
        min_cameras: Cameras that must see a sphere. With 2, spheres can be mismatched if there are several
        radius, dark: As in find_spheres
        tolerance: Between cameras, how much the positions (in radii) and the sizes (relative) of a sphere can disagree.
                   Also for 'diameter'

    Returns:
        The spheres, the ones seen by most cameras first
    """

    if not isinstance(images, dict):
        images = dict(zip(rig.names, images))

    # (camera, sphere, origin, axis, half angle)
    found = []
    for name, image in images.items():
        if image is None:
            continue
        cam = rig[name]

        for sphere in find_spheres(image, cam.K, cam.D, radius=radius, dark=dark, distortion_model=cam.distortion_model):
            origins, rays = cam.raycast(sphere.outline)
            found.append((name, sphere, origins[0], *fit_cone(rays)))

    def agreement(x, r, obs):
        """Largest of the position and size errors of one camera's sphere with a sphere, in units of the tolerance."""
        _, _, o, axis, angle = obs
        depth = (x - o) @ axis
        if not depth > 0:
            return np.inf
        return max(ray_distance(x, o, axis) / r, abs(depth * np.sin(angle) / r - 1)) / tolerance

    # Every pair of rays that gives a sphere of the same size in both, with the other cameras that agree
    groups = []
    for i, a in enumerate(found):
        for b in found[i + 1:]:
            if a[0] == b[0]:
                continue

            x, r = intersect_cones(*(np.stack(v) for v in zip(a[2:], b[2:])))
            if not r > 0 or (diameter is not None and abs(2 * r / diameter - 1) > tolerance):
                continue

            members = {}
            for j, obs in enumerate(found):
                score = agreement(x, r, obs)
                if score < members.get(obs[0], (1.0, None))[0]:
                    members[obs[0]] = (score, j)

            if len(members) >= min_cameras:
                groups.append((sorted(j for _, j in members.values()), sum(score for score, _ in members.values()) / len(members)))

    spheres, used = [], set()
    for group, _ in sorted(groups, key=lambda g: (-len(g[0]), g[1])):
        if used.isdisjoint(group):
            used.update(group)
            sphere = fit_sphere(rig, {found[j][0]: found[j][1].outline for j in group})
            sphere.images = {found[j][0]: found[j][1] for j in group}
            spheres.append(sphere)

    return spheres


def spheres_as_points(
        rig: 'CameraRig',
        frames: Sequence[Sequence[Sphere3D]],
        diameter: float,
        tolerance: float = 0.01
) -> Tuple[np.ndarray, Dict[Tuple[int, int], Tuple[float, float]]]:
    """
    Spheres as static points for the PointsCalibrationTool, with the distances between the ones that touch: these are one
    diameter apart, which sets the rig's scale. The rig's current scale doesn't matter.

    Spheres are considered in contact from the distance between their centres relative to their measured diameter. A gap
    smaller than the tolerance is taken for a contact: spheres should either touch or be clearly apart.

    Args:
        rig: The rig that located the spheres
        frames: Spheres found by locate_spheres in each frame. They can move between frames
        diameter: Real diameter of the spheres (all the same)
        tolerance: How far from 1 the distance / measured diameter of two spheres in contact can be

    Returns:
        static_points2d: Images of the centres (C, M, 2), NaN where not seen
        static_distances: {(i, j): (diameter, std dev)} for the pairs in contact (std dev: 0.1 %)
    """

    spheres = [s for frame in frames for s in frame]
    points2d = np.full((len(rig), len(spheres), 2), np.nan)
    for i, sphere in enumerate(spheres):
        for name, image in sphere.images.items():
            points2d[rig.get_index(name), i] = image.center

    contacts = {}
    first = 0
    for frame in frames:
        for (i, a), (j, b) in combinations(enumerate(frame, first), 2):
            measured = (a.diameter + b.diameter) / 2

            if abs(a.diameter - b.diameter) < 0.05 * measured \
                    and abs(np.linalg.norm(a.center - b.center) / measured - 1) < tolerance:
                contacts[i, j] = (diameter, 0.001 * diameter)
        first += len(frame)

    return points2d, contacts
