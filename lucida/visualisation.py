from pathlib import Path
from typing import TYPE_CHECKING, Optional, Any, Dict, Sequence, Tuple, Union
import numpy as np
import cv2
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.spatial import ConvexHull, QhullError
from scipy.sparse import coo_matrix

from lucida import CameraRig, CameraModel, Intrinsics
from lucida.calibration.covariance import covariance_to_correlation
from lucida.core.commons import coordinate_systems, dist_coeffs_names, EXTRINSICS_NAMES
from numpy.typing import ArrayLike
from lucida.geometry import transform_points, homogenize, safe_nanmean, safe_nanmin, safe_nanmax, lookat_matrix

if TYPE_CHECKING:
    from lucida.calibration.bundle_adjustment import ParameterLayout


CUSTOM_COLORS = ['#9B5DE5', '#EF476F', '#FFD166', '#00BBF9', '#00F5D4', '#118ab2', '#073b4c', '#ee6c4d']

CORR_CMAP = 'Spectral_r'
DIAG_COLOUR = '#4c72b0'

MAGNITUDE_CMAP = LinearSegmentedColormap.from_list('magnitude', ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
INK = '#2b2b2b'
NO_DATA = '#d4d4d4'


# ──────────────── Some helpers ────────────────

def truncate_colormap(
        colormap: 'LinearSegmentedColormap',
        min: float = 0.0,
        max: float = 1.0,
        n: int = 100
    ) -> 'LinearSegmentedColormap':

    return LinearSegmentedColormap.from_list(
        f'trunc({colormap.name},{min:.2f},{max:.2f})',
        colormap(np.linspace(min, max, n))
    )


def _init_plot(ax: Optional[Axes3D] = None, figsize: Tuple[int, int] = (12, 12)) -> Axes3D:
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
    return ax


def _finalize_plot(ax: Axes3D, title: Optional[str] = None) -> Axes3D:

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    origin = np.mean(limits, axis=1)
    radius = 0.5 * np.max(np.abs(limits[:, 1] - limits[:, 0]))

    ax.set_xlim3d([origin[0] - radius, origin[0] + radius])
    ax.set_ylim3d([origin[1] - radius, origin[1] + radius])
    ax.set_zlim3d([origin[2] - radius, origin[2] + radius])

    ax.grid(False)
    ax.set_box_aspect((1, 1, 1))

    legend = ax.get_legend()
    if legend:
        ax.legend(loc='upper right', fontsize='small')
    if title:
        plt.title(title)

    plt.tight_layout()

    return ax


def _rig_alignment_matrix(rig: CameraRig, mode: str = 'down') -> np.ndarray:
    """
    Computes a 4x4 rotation matrix to align the rig's primary axis with a specific plot orientation.
    """

    anchor = rig.anchor_camera
    rig_dir = anchor.T[2, :3] if anchor else rig.directionality[0]

    T_align_z = lookat_matrix(eye=np.zeros(3), target=rig_dir, up=np.array([0., -1., 0.]))

    if mode == 'forward':
        # Align rig direction with plot forward (inside the screen)
        return T_align_z

    elif mode == 'down':
        # Align rig direction with downwards (facing the floor)
        R_z_to_y = np.array([
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        return R_z_to_y @ T_align_z

    elif mode == 'left':
        # Align rig direction with plot left
        R_z_to_x = np.array([
            [0, 0, -1, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        return R_z_to_x @ T_align_z

    elif mode == 'right':
        # Align rig direction with plot right
        R_z_to_pos_x = np.array([
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        return R_z_to_pos_x @ T_align_z

    elif mode == 'up':
        # Align rig direction with up (facing ceiling)
        R_z_to_neg_y = np.array([
            [-1, 0, 0, 0],
            [0, 0, -1, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        return R_z_to_neg_y @ T_align_z

    return np.eye(4, dtype=np.float64)


def _generate_ellipsoid(covariance: ArrayLike, center: ArrayLike, scale: float = 1.0):
    """Generates the wireframe mesh for a 3D Gaussian ellipsoid."""

    covariance = np.asarray(covariance, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)

    # Eigen decomposition
    vals, vecs = np.linalg.eigh(covariance)

    # Order by size
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]

    # Calculate radii (std dev * scale)
    radii = np.sqrt(np.maximum(vals, 0.0)) * scale

    # Generate unit sphere
    u = np.linspace(0.0, 2.0 * np.pi, 20)
    v = np.linspace(0.0, np.pi, 20)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    # Transform sphere to ellipsoid
    # scale -> rotate -> translate
    for i in range(len(x)):
        for j in range(len(x)):
            [x[i, j], y[i, j], z[i, j]] = np.dot([x[i, j], y[i, j], z[i, j]] * radii, vecs.T) + center
    return x, y, z


# ──────────────── 3D plots for the geometry ────────────────


def draw_covariance(
        rig: CameraRig,
        sigma: float = 3.0,
        scale: Optional[float] = 1.0,
        color: str = 'orange',
        alpha: float = 0.2,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """
    Draws uncertainty ellipsoids around camera centers.

    Args:
        sigma: Statistical confidence (1.0 = 68%, 2.0 = 95%, 3.0 = 99.7%)
        scale: Artificial multiplier to make microscopic errors visible in large scenes. None: automatic
    """

    ax = _init_plot(ax)

    view_transform = np.asarray(view_transform) if view_transform is not None else np.eye(4)

    # Covariance of camera centres in world axes
    covariances = {}
    factor = rig.uncertainty_factor()
    if factor is not None:
        for cam, L in zip(rig, factor):
            shift = np.asarray(cam.R_c2w) @ L[3:6]
            covariances[cam.name] = shift @ shift.T
    else:
        for cam in rig:
            if cam.extrinsics.covariance is not None:
                # Extrinsics covariance is 6x6 [rx, ry, rz, tx, ty, tz] (c-to-w)
                covariances[cam.name] = np.asarray(cam.extrinsics.covariance)[3:6, 3:6]

    if scale is None:
        # Longest ellipsoid: up to 10 % of the distance to the scene (1, 2 or 5 x power of 10)
        longest = sigma * np.sqrt(max((np.linalg.eigvalsh(c)[-1] for c in covariances.values()), default=0.0))
        most = 0.1 * float(np.median(rig.depths)) / longest if longest > 0 else 1.0
        power = 10.0 ** np.floor(np.log10(most))
        scale = float(power * max(m for m in (1, 2, 5) if m * power <= most * (1 + 1e-9)))

    for cam in rig:
        if cam.name not in covariances:
            continue

        center_world = np.asarray(cam.center)

        X, Y, Z = _generate_ellipsoid(covariances[cam.name], center_world, scale=sigma * scale)

        # Transform to mpl viz frame
        sh = X.shape
        xyz = np.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=1)
        xyz_viz = transform_points(xyz, view_transform)

        X_viz = xyz_viz[:, 0].reshape(sh)
        Y_viz = xyz_viz[:, 1].reshape(sh)
        Z_viz = xyz_viz[:, 2].reshape(sh)

        ax.plot_wireframe(X_viz, Y_viz, Z_viz, color=color, alpha=alpha, linewidth=0.5)

    ax = _finalize_plot(ax, title)
    return ax


def draw_convex_hull(
        vertices: ArrayLike,
        color: str = '#96d895',
        alpha: float = 0.1,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """Draws the convex hull defined by a set of vertices."""

    ax = _init_plot(ax)

    verts_world = np.asarray(vertices)
    if len(verts_world) < 4:
        return ax

    view_transform = np.asarray(view_transform) if view_transform is not None else np.eye(4)

    # Transform vertices to visualisation frame
    verts_viz = np.asarray(transform_points(verts_world, view_transform))

    try:
        # Compute Convex Hull on the visualisation vertices
        hull = ConvexHull(verts_viz)

        triangles = verts_viz[hull.simplices]

        poly = Poly3DCollection(triangles, facecolors=color, linewidths=1, edgecolors=color, alpha=alpha)
        ax.add_collection3d(poly)

        ax.scatter(verts_viz[:, 0], verts_viz[:, 1], verts_viz[:, 2],
                   color=color, marker='.', s=10, alpha=0.5)

    except QhullError:
        # if points are coplanar or degenerate just draw points
        ax.scatter(verts_viz[:, 0], verts_viz[:, 1], verts_viz[:, 2],
                   color=color, marker='x', s=20, label='Hull vertices (degenerate)')

    ax = _finalize_plot(ax, title)
    return ax


def draw_aabb(
        aabb: Dict[str, Any],
        center_point: Optional[ArrayLike] = None,
        color: str = '#96d895',
        alpha: float = 0.05,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """Draws an Axis-Aligned Bounding Box in 3D."""

    ax = _init_plot(ax)

    if not aabb:
        return ax

    view_transform = np.asarray(view_transform) if view_transform is not None else np.eye(4)

    if np.isscalar(list(aabb.values())[0]):
        # Relative extents: Center around the focal point
        cx, cy, cz = np.asarray(center_point) if center_point is not None else np.array([0, 0, 0])
        sx, sy, sz = aabb['x'], aabb['y'], aabb['z']
        min_x, max_x = cx - sx / 2, cx + sx / 2
        min_y, max_y = cy - sy / 2, cy + sy / 2
        min_z, max_z = cz - sz / 2, cz + sz / 2
    else:
        # Absolute coordinates
        min_x, max_x = aabb['x']
        min_y, max_y = aabb['y']
        min_z, max_z = aabb['z']

    corners = np.array([
        [min_x, min_y, min_z], [max_x, min_y, min_z], [max_x, max_y, min_z], [min_x, max_y, min_z],
        [min_x, min_y, max_z], [max_x, min_y, max_z], [max_x, max_y, max_z], [min_x, max_y, max_z],
    ])

    # Transform: world -> mpl viz
    corners_viz = transform_points(corners, view_transform)

    faces_idx = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [4, 7, 3, 0]]
    verts = [[corners_viz[i] for i in face] for face in faces_idx]

    poly = Poly3DCollection(verts, facecolors=color, linewidths=1, edgecolors=color, alpha=alpha)
    ax.add_collection3d(poly)

    center = np.mean(corners_viz, axis=0)
    ax.scatter(*center, color=color, marker='+', s=50, alpha=0.5)

    ax = _finalize_plot(ax, title)

    return ax


def draw_cameras(
        rig: CameraRig,
        depth: Optional[ArrayLike] = None,
        frustum_scale: float = 0.5,
        colors: Optional[Sequence[str]] = None,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """Draws cameras in 3D."""

    ax = _init_plot(ax)
    view_transform = np.asarray(view_transform) if view_transform is not None else np.eye(4)

    if depth is None:
        depth = rig.depths * frustum_scale
    else:
        depth = np.atleast_1d(depth)
        if len(depth) == 1:
            depth = np.ones(len(rig), dtype=np.float32) * depth

    # Frustums in world coordinates: the apex is the camera centre
    frustums_world = rig.frustum_points(depth)

    # Cast to numpy and split for plotting
    frustums_viz = np.asarray(transform_points(frustums_world, view_transform))
    frustum_bases = frustums_viz[:, :4, :]
    centers = frustums_viz[:, -1, :]

    anchor = rig.anchor_camera

    if colors is None:
        colors = CUSTOM_COLORS * (len(rig) // len(CUSTOM_COLORS) + 1)

    for i, cam in enumerate(rig):
        col = colors[i]
        is_anchor = (cam.name == anchor.name) if anchor is not None else False
        cam_pos = centers[i]
        frustum_plane = frustum_bases[i]

        # Transform world -> mpl viz

        # If it's the anchor, use a bigger/different marker
        marker_size = 50 if is_anchor else 20
        marker_style = '*' if is_anchor else 'o'

        ax.scatter(*cam_pos, color=col, s=marker_size, marker=marker_style, edgecolors='none', linewidth=0.5)

        label_suffix = " (Anchor)" if is_anchor else ""
        ax.text(*cam_pos, s=f" {rig.names[i]}{label_suffix}",
                color=col, fontsize=8, weight=('bold' if is_anchor else 'normal'))

        # Frustum face (the rectangular base)
        face = Poly3DCollection([frustum_plane], facecolors=col, alpha=0.1, linewidths=1.2, edgecolors=col)
        ax.add_collection3d(face)

        # Frustum edges (connect camera centre to frustum corners)
        for p in frustum_plane:
            ax.plot(*zip(cam_pos, p), color=col, linestyle='-', linewidth=1.0, alpha=0.3)

    ax = _finalize_plot(ax, title)

    return ax


def draw_observations(
        points2d: ArrayLike,
        rig: CameraRig,
        depth: Optional[ArrayLike] = None,
        visibility_mask: Optional[ArrayLike] = None,
        colors: Optional[Sequence[str]] = None,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """Draws 2D observations projected onto the 3D frustum planes."""

    ax = _init_plot(ax)

    points2d = np.asarray(points2d)
    view_transform = np.asarray(view_transform) if view_transform is not None else np.eye(4)

    if depth is None:
        depth = rig.depths
    else:
        depth = np.atleast_1d(depth)
        if len(depth) == 1:
            depth = np.ones(len(rig), dtype=np.float32) * depth

    if colors is None:
        colors = CUSTOM_COLORS

    for c, cam in enumerate(rig):
        col = colors[c % len(colors)]

        # Filter valid points
        mask = np.isfinite(points2d[c, :, 0])
        if visibility_mask is not None:
            mask = mask & visibility_mask.astype(bool)[c]

        if not np.any(mask):
            continue

        valid_2d = points2d[c][mask]

        # Unproject 2D points to the convergence plane
        pts_world = cam.unproject(valid_2d, depth=depth[c])

        # Transform world -> mpl viz
        pts_viz = transform_points(pts_world, view_transform)
        pts_viz = np.asarray(pts_viz)

        ax.scatter(pts_viz[:, 0], pts_viz[:, 1], pts_viz[:, 2],
                   color=col, marker='x', s=10, alpha=0.9, depthshade=False)

    ax = _finalize_plot(ax, title)

    return ax


def draw_points(
        points3d: ArrayLike,
        errors: Optional[ArrayLike] = None,
        default_color: str = 'k',
        worst_point_idx: Optional[int] = None,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None,
) -> Axes3D:
    """Draws 3D points."""

    ax = _init_plot(ax)

    points3d = np.asarray(points3d)
    view_transform = np.asarray(view_transform) if view_transform is not None else np.eye(4)

    # Transform world -> mpl viz
    pts_viz = transform_points(points3d, view_transform)
    pts_viz = np.asarray(pts_viz)
    xs, ys, zs = pts_viz.T

    if errors is not None:
        errors = np.asarray(errors)
        valid = np.isfinite(errors)
        if valid.any():
            if errors.ndim == 2:
                errors = safe_nanmean(errors, axis=0)

            cmap = truncate_colormap(colormap=plt.cm.brg, min=0.45, max=1.0).reversed()
            norm = matplotlib.colors.Normalize(vmin=0, vmax=5.0)
            ax.scatter(xs, ys, zs, c=errors, cmap=cmap, norm=norm, s=10, alpha=1.0, label='3D points')
    else:
        ax.scatter(xs, ys, zs, color=default_color, s=10, alpha=0.8, label='3D points')

    if worst_point_idx is not None and 0 <= worst_point_idx < len(pts_viz):
        wx, wy, wz = pts_viz[worst_point_idx]
        ax.scatter(wx, wy, wz, c='red', marker='x', s=25, linewidth=2, zorder=100, label='Worst error')

    ax = _finalize_plot(ax, title)

    return ax


def draw_rays(
        points2d: ArrayLike,
        points3d: ArrayLike,
        rig: CameraRig,
        depth: Optional[ArrayLike] = None,
        visibility_mask: Optional[ArrayLike] = None,
        colors: Optional[Sequence[str]] = None,
        worst_point_idx: Optional[int] = None,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """Draws the camera rays extending to the depth of the 3D point."""

    ax = _init_plot(ax)

    points2d = np.asarray(points2d)
    points3d = np.asarray(points3d)
    view_transform = np.asarray(view_transform) if view_transform is not None else np.eye(4)

    C, N = points2d.shape[:2]

    if depth is None:
        depth = rig.depths
    else:
        depth = np.atleast_1d(depth)
        if len(depth) == 1:
            depth = np.ones(len(rig), dtype=np.float32) * depth

    pts_3d_viz = np.asarray(transform_points(points3d, view_transform))

    if colors is None:
        colors = CUSTOM_COLORS

    for c, cam in enumerate(rig):
        col = colors[c % len(colors)]

        # Observation points on the convergence plane (usually far out)
        # or on the visualization frustum plane if depth passed is small.
        # But here we usually want to draw the line start->obs->3D.
        pts_obs_world = cam.unproject(points2d[c], depth=depth[c])
        cam_center_world = cam.center

        # Transform camera geometry from world -> mpl viz
        pts_obs_viz = np.asarray(transform_points(pts_obs_world, view_transform))
        cam_center_viz = np.asarray(transform_points(cam_center_world[None, :], view_transform)[0])

        segments = []
        ray_ends = []

        for n in range(N):
            if visibility_mask is not None and not visibility_mask[c, n]:
                continue

            p_obs = pts_obs_viz[n]  # Point on frustum
            p_tri = pts_3d_viz[n]  # Actual 3D point (triangulated)

            if not np.isfinite(p_obs).all() or not np.isfinite(p_tri).all():
                continue

            # Draw ray from camera -> through observation -> to 3D point
            # 'p_obs' might be at 1 m, 'p_tri' at 5 m
            # -> faint line for the whole ray, and a dot at p_tri

            # Re-normalise direction visually to ensure alignment
            dist_to_tri = np.linalg.norm(p_tri - cam_center_viz)

            vec_ray = p_obs - cam_center_viz
            vec_ray_norm = vec_ray / (np.linalg.norm(vec_ray) + 1e-9)

            p_ray_end = cam_center_viz + vec_ray_norm * dist_to_tri

            if worst_point_idx is not None and n == worst_point_idx:
                ax.plot(*zip(p_obs, p_ray_end), color='red', alpha=0.3, linestyle=(0, (5, 5)), linewidth=0.7)
                ax.scatter(*p_ray_end, marker='.', s=100, alpha=0.5, edgecolors='none', facecolors='red')
            else:
                segments.append([p_obs, p_ray_end])
                ray_ends.append(p_ray_end)

        if segments:
            lc = Line3DCollection(segments, colors=col, alpha=0.15, linestyle='-', linewidths=0.5)
            ax.add_collection3d(lc)

        if ray_ends:
            re = np.array(ray_ends)
            ax.scatter(re[:, 0], re[:, 1], re[:, 2], marker='.', s=100, alpha=0.5, edgecolors='none', facecolors=col)

    ax = _finalize_plot(ax, title)

    return ax


def draw_object(
        object_points: ArrayLike,
        object_pose: ArrayLike,
        color: str = '#0000ff',
        label: str = 'Ground truth object',
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """Draws an object (e.g. calibration pattern) based on local points and a pose (T_o2w)."""

    ax = _init_plot(ax)

    pts_local = np.asarray(object_points)
    T_o2w = np.asarray(object_pose)
    view_transform = np.asarray(view_transform) if view_transform is not None else np.eye(4)

    # Transform points: object local -> world
    pts_local_h = homogenize(pts_local)
    pts_world_h = pts_local_h @ T_o2w.T

    # Transform world -> mpl visualisation
    pts_viz = np.asarray(transform_points(pts_world_h[:, :3], view_transform))

    ax.scatter(pts_viz[:, 0], pts_viz[:, 1], pts_viz[:, 2],
               c=color, s=20, marker='+', label=label, alpha=0.8)

    # Draw object gizmo (RGB)
    axis_len = np.max(np.ptp(pts_local, axis=0)) * 0.2  # 20% of object size
    if axis_len < 1e-3:
        axis_len = 0.1

    # Origin X, Y, Z in *object local* frame
    axes_local = np.array([
        [0, 0, 0],
        [axis_len, 0, 0],
        [0, axis_len, 0],
        [0, 0, axis_len]
    ])

    # Transform axes: object local -> world and then world -> mpl visualisation
    axes_world_h = homogenize(axes_local) @ T_o2w.T[:, :3]
    axes_viz = np.asarray(transform_points(axes_world_h[:, :3], view_transform))

    origin = axes_viz[0]
    ax.plot(*zip(origin, axes_viz[1]), color='r', linewidth=2)  # X
    ax.plot(*zip(origin, axes_viz[2]), color='g', linewidth=2)  # Y
    ax.plot(*zip(origin, axes_viz[3]), color='b', linewidth=2)  # Z

    ax = _finalize_plot(ax, title)

    return ax


def draw_calibration_scene(
        rig: CameraRig,
        points3d: Optional[ArrayLike] = None,
        points2d: Optional[ArrayLike] = None,
        visibility_mask: Optional[ArrayLike] = None,
        working_volume: Optional[Dict] = None,
        point_errors: Optional[ArrayLike] = None,
        worst_point_idx: Optional[int] = None,
        object_points: Optional[ArrayLike] = None,
        object_pose: Optional[ArrayLike] = None,
        frustum_scale: float = 0.5,
        title: Optional[str] = None,
        rig_orientation: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """
    Draws the entire calibration scene.

    Args:
        rig: The CameraRig object
        points3d: Triangulated points (N, 3)
        points2d: Observed points (C, N, 2)
        visibility_mask: Mask of valid observations (C, N)
        working_volume: Optional dict, override the rig's working volume
        point_errors: Per-camera per-point errors (C, N) for colouring
        worst_point_idx: Index of the worst point to highlight
        object_points: Local coordinates of calibration board points (N, 3)
        object_pose: Transform T_o2w (4, 4) of the calibration board
        frustum_scale: Scale of camera frustums in the plot
        title: A title to add to the plot
        rig_orientation: Optional, how the rig is facing in real life
        view_transform: Optional transform to override the plot's view orientation
        ax: Existing Axes3D object
    """

    ax = _init_plot(ax)

    T_mpl = coordinate_systems.get('matplotlib', np.eye(4))

    if rig_orientation is not None:
        leveling = _rig_alignment_matrix(rig, mode=rig_orientation)
        T_view = T_mpl @ leveling
    elif view_transform is not None:
        T_view = np.asarray(view_transform)
    else:
        T_view = T_mpl

    # Draw elements
    center_point = rig.convergence_point
    viz_depths = rig.depths * frustum_scale

    volume_data = working_volume or rig.metadata.get('working_volume', None)

    if volume_data is not None:
        if 'vertices' in volume_data:
            draw_convex_hull(
                volume_data['vertices'],
                view_transform=T_view,
                ax=ax
            )
        else:
            draw_aabb(
                volume_data['aabb'],
                center_point=center_point,
                view_transform=T_view,
                ax=ax
            )

    if points3d is not None:
        draw_points(
            points3d,
            errors=point_errors,
            worst_point_idx=worst_point_idx,
            view_transform=T_view,
            ax=ax
        )

    if object_points is not None and object_pose is not None:
        draw_object(
            object_points,
            object_pose,
            color='blue',
            label='Calibration board',
            view_transform=T_view,
            ax=ax
        )

    if points2d is not None:
        draw_observations(
            points2d,
            rig,
            depth=viz_depths,
            visibility_mask=visibility_mask,
            view_transform=T_view,
            ax=ax
        )

    if points3d is not None and points2d is not None:
        draw_rays(
            points2d,
            points3d,
            rig,
            depth=viz_depths,
            visibility_mask=visibility_mask,
            worst_point_idx=worst_point_idx,
            view_transform=T_view,
            ax=ax
        )

    draw_cameras(
        rig,
        depth=viz_depths,
        view_transform=T_view,
        ax=ax
    )

    draw_covariance(
        rig,
        sigma=3.0,
        scale=None,
        view_transform=T_view,
        ax=ax
    )

    # Overlay stats
    if point_errors is not None:
        stats_text = "Per-camera errors (px):\n"

        point_errors = np.asarray(point_errors)

        for i, cam_name in enumerate(rig.names):
            errors = point_errors[i]
            valid = np.isfinite(errors)
            if valid.any():
                mean_err = safe_nanmean(errors)
                max_err = safe_nanmax(errors)
                min_err = safe_nanmin(errors)
                stats_text += (f"{cam_name:>10}: Mean={mean_err:.2f}, Max={max_err:.2f}, Min={min_err:.2f}\n")
            else:
                stats_text += f"{cam_name:>10}: No observations\n"

        ax.text2D(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9, verticalalignment='top',
                  family='monospace', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax = _finalize_plot(ax, title)

    return ax


# ──────────────── Visualise intrinsics ────────────────

def _distortion_map(intrinsics: 'Intrinsics') -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Pixels (u, v), how far the lens moves each of them (px, NaN where there is no ray), and the end of the colour scale.
    """
    w, h = intrinsics.image_size
    step = max(1, min(w, h) // 300)
    u, v = np.meshgrid(*(np.linspace(0, n - 1, (n - 1) // step + 1) for n in (w, h)))
    p = np.stack([u, v], axis=-1)
    mag = np.linalg.norm(p - np.asarray(intrinsics.undistort(p)), axis=-1)

    if np.isnan(mag).all():
        return u, v, mag, 1.0
    # (near a fold, a few values are huge)
    return u, v, mag, float(min(np.nanmax(mag), 1.5 * np.nanpercentile(mag, 99), np.hypot(w, h)))


def plot_intrinsics(
        intrinsics_or_camera: Union['Intrinsics', 'CameraModel', 'CameraRig'],
        image_path: Optional[Union[str, Path]] = None,
        grid_steps: int = 25,
        arrow_scale: Optional[float] = None,
        alpha: float = 0.5,
        vmin: Optional[float] = 0.0,
        vmax: Optional[float] = None,
        figsize: tuple = (12, 9)
    ):
    """
    Visualises the camera intrinsics distortion.

    If image_path is provided:
        Displays the undistorted image with a straight grid overlay.
    If image_path is None:
        Over the sensor: how far the lens moves each ray from its pinhole position.

    For a whole rig: one figure per camera, all with the same colour scale (that of the largest distortion).
    """

    if isinstance(intrinsics_or_camera, CameraRig):
        if vmax is None:
            vmax = max(_distortion_map(cam.intrinsics)[-1] for cam in intrinsics_or_camera)
        for cam in intrinsics_or_camera:
            plot_intrinsics(cam, image_path, grid_steps, arrow_scale, alpha, vmin, vmax, figsize)
        return

    if isinstance(intrinsics_or_camera, CameraModel):
        intrinsics = intrinsics_or_camera.intrinsics
        name = intrinsics_or_camera.name
    else:
        intrinsics = intrinsics_or_camera
        name = None

    w, h = intrinsics.image_size
    model = intrinsics.distortion_model
    camera_name = f' (camera {name})' if name else ''

    # Image Mode: undistort and check straightness
    if image_path:

        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Could not load image at {image_path}")
        undistorted_img = cv2.cvtColor(intrinsics.undistort_image(img), cv2.COLOR_BGR2RGB)

        fig, ax = plt.subplots(figsize=figsize)

        ax.imshow(undistorted_img)

        # Overlay a faint straight grid
        for x in np.linspace(0, w, grid_steps):
            ax.axvline(x, color='cyan', linewidth=0.5, alpha=alpha)

        for y in np.linspace(0, h, grid_steps):
            ax.axhline(y, color='cyan', linewidth=0.5, alpha=alpha)

        plt.title(f"Undistorted image{camera_name}: {model} model")

        ax.text(0.01, -0.02, f"Resolution: {w} x {h}", transform=ax.transAxes,
                fontsize=10, color='gray', verticalalignment='top')

        plt.axis('off')
        plt.show()

    # Vector mode: heatmap, contours and arrows
    else:
        u, v, mag, largest = _distortion_map(intrinsics)
        folded = np.isnan(mag)
        if vmax is None:
            vmax = largest
        vmin = 0.0 if vmin is None else vmin

        fig, ax = plt.subplots(figsize=figsize)

        cmap = MAGNITUDE_CMAP.copy()
        cmap.set_bad(NO_DATA)

        im = ax.imshow(
            mag,
            extent=(-0.5, w - 0.5, h - 0.5, -0.5),
            origin='upper',
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation='nearest'
        )

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.15)
        plt.colorbar(im, cax=cax, label='Distortion (px)')

        # Contours at round values
        levels = [lv for lv in matplotlib.ticker.MaxNLocator(nbins=6).tick_values(vmin, vmax) if vmin < lv <= vmax]
        if levels and not folded.all():
            cs = ax.contour(u, v, np.where(folded, np.nan, mag), levels=levels, colors=INK, linewidths=0.6, alpha=0.7)
            ax.clabel(cs, fmt=lambda lv: f'{lv:g} px', fontsize=8, colors=INK)

        # No ray: striped
        handles = []
        if folded.any():
            with matplotlib.rc_context({'hatch.color': '#8a8a8a', 'hatch.linewidth': 0.6}):
                ax.contourf(u, v, folded.astype(float), levels=[0.5, 1.5], colors='none', hatches=['///'])
            handles.append(matplotlib.patches.Patch(facecolor=NO_DATA, edgecolor='#8a8a8a', hatch='///',
                                                    label=f'No ray: model folds, or beyond 90° ({100 * folded.mean():.1f}%)'))

        # Arrows
        ua, va = np.meshgrid(np.linspace(0, w - 1, grid_steps), np.linspace(0, h - 1, grid_steps))
        pa = np.stack([ua, va], axis=-1)
        d = pa - np.asarray(intrinsics.undistort(pa))

        length = np.linalg.norm(d, axis=-1, keepdims=True)
        max_dist = float(np.nanmax(length)) if np.isfinite(d).any() else 0.0
        d = d * np.minimum(1.0, vmax / np.maximum(length, 1e-12))

        if arrow_scale is None:
            arrow_scale = 1.0 if vmax < 1e-6 else w * 0.03 / vmax

        ax.quiver(ua, va, d[..., 0], d[..., 1], color='white', edgecolor=INK, linewidth=0.4, pivot='tip',
                  angles='xy', scale_units='xy', scale=1 / arrow_scale,
                  width=0.0018, headwidth=4, headlength=5)

        handles.append(ax.scatter(intrinsics.cx, intrinsics.cy, color=INK, marker='+', s=150, linewidth=1.2,
                                  label='Principal point'))
        ax.annotate(f'({intrinsics.cx:.1f}, {intrinsics.cy:.1f})', (intrinsics.cx, intrinsics.cy), xytext=(9, 9),
                    textcoords='offset points', fontsize=10, color=INK,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.7))
        ax.set_title(f'Distortion{camera_name}: {model} model', pad=20)

        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(h - 0.5, -0.5)

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.text(0.01, -0.02, f"Resolution: {w} x {h}   |   largest distortion: {max_dist:.1f} px", transform=ax.transAxes,
                fontsize=10, color='gray', verticalalignment='top')

        ax.legend(handles=handles, loc='upper right', framealpha=0.8)
        plt.show()


def _label_points(ax, points: np.ndarray, names: Sequence[str], away_from: np.ndarray):
    """
    Names next to 2D points, on the side opposite to a position. Those of close points are spread apart.
    """
    gap = 0.07 * np.linalg.norm(points - away_from, axis=-1).max()

    for side in (-1, 1):
        last = -np.inf
        of_side = np.flatnonzero((points[:, 0] >= away_from[0]) == (side > 0))

        for i in of_side[np.lexsort((-side * points[of_side, 0], points[of_side, 1].round(6)))]:
            last = max(points[i, 1], last + gap)
            near = of_side[np.linalg.norm(points[of_side] - points[i], axis=-1) < 2 * gap]

            ax.annotate(names[i], points[i], xytext=(side * np.max(side * points[near, 0]) + side * gap, last), fontsize=9, color=INK,
                        ha='left' if side > 0 else 'right', va='center',
                        arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))


def plot_blur(
        rig: 'CameraRig',
        plane: Optional[str] = None,
        center: Optional[ArrayLike] = None,
        size: Optional[float] = None,
        vmax: Optional[float] = None,
        resolution: int = 200
    ):
    """
    Expected defocus blur over a slice of the scene, one map per camera, and how many cameras are in focus where.
    The first panel shows where the slice is in the rig.

    Args:
        rig: A rig whose focus is known (extrinsics calibrated from images of a board)
        plane: 'xy', 'xz' or 'yz' (world axes). By default, the slice that the cameras look along the most
        center: Centre of the slice. Defaults to the middle of the working volume
        size: Side of the slice. Defaults to 1.5x the working volume
        vmax: Blur (px) at the end of the colour scale
        resolution: Points along each side

    In focus: blur below sqrt(2) x the camera's smallest. Grey: not seen by the camera (or unknown focus).
    """

    sharpest = np.array([cam.intrinsics.stats.get('focus', {}).get('sharpest', np.nan) for cam in rig])

    if np.isnan(sharpest).all():
        print("Cameras focus is not known (no blur to plot).")
        return None

    bounds = np.array([rig.subject_bounds()[a] for a in 'xyz'], dtype=np.float64)
    center = bounds.mean(axis=1) if center is None else np.asarray(center, dtype=np.float64)
    size = 1.5 * np.ptp(bounds, axis=1).max() if size is None else size

    if plane is not None:
        axes = np.eye(3)[['xyz'.index(a) for a in plane.lower()]]

        labels = list(plane.upper())

        offset = axes @ center

    else:
        # Up: towards the cameras. Across: where their directions differ the most
        forwards = np.asarray(rig.forwards, dtype=np.float64)
        up = -forwards.mean(axis=0)
        up = up / np.linalg.norm(up) if np.linalg.norm(up) > 1e-3 else np.linalg.svd(forwards)[2][0]

        spread = forwards - np.outer(forwards @ up, up)

        across = np.linalg.svd(spread)[2][0] if np.linalg.norm(spread) > 1e-3 else np.asarray(rig[0].right)
        across = across - (across @ up) * up

        axes = np.stack([across / np.linalg.norm(across), up])

        labels = ['Across cameras', 'Towards cameras']

        offset = np.zeros(2)

    s = np.linspace(-0.5, 0.5, resolution) * size
    X, Y = np.meshgrid(s, s)
    points = center + X[..., None] * axes[0] + Y[..., None] * axes[1]

    uv = np.asarray(rig.project(points.reshape(-1, 3))).reshape(len(rig), resolution, resolution, 2)
    w_h = np.asarray(rig.image_size).reshape(-1, 1, 1, 2)

    seen = np.isfinite(uv).all(-1) & (uv >= 0).all(-1) & (uv <= w_h - 1).all(-1)
    blur = np.where(seen, rig.blur(points), np.nan)

    if not np.isfinite(blur).any():
        print("No camera sees this slice.")
        return None

    limits = np.sqrt(2) * sharpest
    in_focus = (blur < limits[:, None, None]).sum(axis=0)
    inside = rig.is_inside_volume(points)

    # Colours for working volume
    inner = blur[:, inside] if np.isfinite(blur[:, inside]).any() else blur
    vmin = float(np.nanmin(blur))
    vmax = max(float(np.nanpercentile(inner, 98)), vmin + 1e-3) if vmax is None else vmax

    n = len(rig) + 2
    square = int(np.ceil(np.sqrt(n)))
    cols = min((square, square + 1), key=lambda k: -n % k)      # fewest empty panels
    rows = int(np.ceil(n / cols))

    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False, layout='constrained')

    cmap = MAGNITUDE_CMAP.copy()
    cmap.set_bad(NO_DATA)

    X, Y = X + offset[0], Y + offset[1]
    extent = (X[0, 0], X[0, -1], Y[0, 0], Y[-1, 0])

    # Full rig from the side of the slice (straight onto the plane)
    ax = axs.flat[0]
    at = (np.asarray(rig.centers, dtype=np.float64) - center) @ axes.T + offset

    aim = np.asarray(rig.forwards, dtype=np.float64) @ axes.T
    reach = np.linalg.norm(np.asarray(rig.centers) - center, axis=-1, keepdims=True)
    ends = at + reach * aim

    for cam, p, q, d in zip(rig, at, ends, aim):
        ax.plot(*np.stack([p, q]).T, color=DIAG_COLOUR, lw=1.0)

        if np.linalg.norm(d) > 0.1:
            ax.annotate('', xy=p + 0.25 * (q - p), xytext=p, arrowprops=dict(arrowstyle='-|>', color=DIAG_COLOUR, lw=1.0))

        ax.plot(*p, 's', color=DIAG_COLOUR, ms=8, markeredgecolor='white')

    _label_points(ax, at, [cam.name for cam in rig], away_from=offset)

    ax.add_patch(matplotlib.patches.Rectangle((extent[0], extent[2]), size, size, fill=False, edgecolor=INK, lw=1.2))
    ax.annotate('slice', offset + (0, -0.5 * size), xytext=(0, -3), textcoords='offset points', ha='center', va='top',
                fontsize=9, color=INK)

    every = np.concatenate([at, ends, offset + 0.5 * size * np.array([[-1, -1], [1, 1]])])
    mid, half = 0.5 * (every.min(0) + every.max(0)), 0.75 * np.ptp(every, axis=0).max()

    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)

    ax.set_title('Full rig')

    maps = axs.flat[1:n]
    for c, (cam, ax) in enumerate(zip(rig, maps)):

        im = ax.imshow(blur[c], extent=extent, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)

        ax.set_title(cam.name if np.isfinite(sharpest[c]) else f'{cam.name} (focus unknown)')

        near = np.nan_to_num(blur[c], nan=np.inf) < limits[c]
        if near.any() and not near.all():
            ax.contour(X, Y, near, levels=[0.5], colors=INK, linewidths=1.0)

        # Where camera looks
        d = axes @ np.asarray(cam.forward, dtype=np.float64)
        if np.linalg.norm(d) > 0.1:
            ax.annotate('', xy=offset - 0.28 * size * d, xytext=offset - 0.46 * size * d, zorder=3,
                        arrowprops=dict(arrowstyle='->', color=INK, lw=1.2))

    ax = maps[-1]
    steps = ListedColormap(['#ffffff'] + [MAGNITUDE_CMAP(x) for x in np.linspace(0, 1, len(rig))])
    im_n = ax.imshow(in_focus, extent=extent, origin='lower', cmap=steps, vmin=-0.5, vmax=len(rig) + 0.5)
    ax.set_title('Cameras in focus')

    for ax in maps:
        if inside.any() and not inside.all():
            ax.contour(X, Y, inside, levels=[0.5], colors=INK, linewidths=0.8, linestyles=':')

    for ax in axs.flat[:n]:
        ax.set_aspect('equal')

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.tick_params(length=0, colors='gray')

    for ax in axs.flat[n:]:
        ax.set_visible(False)

    for ax in axs[:, 0]:
        ax.set_ylabel(labels[1])

    for c in range(cols):
        axs[(n - 1 - c) // cols, c].set_xlabel(labels[0])

    fig.colorbar(im_n, ax=axs, label='Cameras in focus', ticks=range(len(rig) + 1), fraction=0.03, pad=0.02)
    fig.colorbar(im, ax=axs, label='Blur (px)', extend='max', fraction=0.03, pad=0.02)

    fig.suptitle('Defocus (solid line: in focus, dotted: working volume, arrow: camera direction)')

    return fig


# ──────────────── Metrics and stats ────────────────


def plot_spatial_metric(
        points3d: ArrayLike,
        metric_values: ArrayLike,
        metric_name: str = 'Metric',
        cmap: str = 'viridis',
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        figsize: Tuple[int, int] = (15, 5)
) -> None:
    """
    Plots the 3D point cloud projected onto XY, XZ, and YZ planes, coloured by the provided metric values.
    Useful for finding spatial patterns in errors.
    """
    pts = np.asarray(points3d)
    vals = np.asarray(metric_values)

    mask = np.isfinite(vals) & np.isfinite(pts).all(axis=-1)
    pts = pts[mask]
    vals = vals[mask]

    if vmin is None:
        vmin = np.nanpercentile(vals, 2) # robust min

    if vmax is None:
        vmax = np.nanpercentile(vals, 98) # robust max

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # XY view (top)
    sc0 = axes[0].scatter(pts[:, 0], pts[:, 1], c=vals, cmap=cmap, s=10, alpha=0.7, vmin=vmin, vmax=vmax)
    axes[0].set_title(f"{metric_name} (Top view: XY)")
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].axis('equal')

    # XZ view (side 1)
    axes[1].scatter(pts[:, 0], pts[:, 2], c=vals, cmap=cmap, s=10, alpha=0.7, vmin=vmin, vmax=vmax)
    axes[1].set_title(f"{metric_name} (Side view: XZ)")
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Z')
    axes[1].axis('equal')

    # YZ view (side 2)
    axes[2].scatter(pts[:, 1], pts[:, 2], c=vals, cmap=cmap, s=10, alpha=0.7, vmin=vmin, vmax=vmax)
    axes[2].set_title(f"{metric_name} (Side view: YZ)")
    axes[2].set_xlabel('Y')
    axes[2].set_ylabel('Z')
    axes[2].axis('equal')

    fig.colorbar(sc0, ax=axes, orientation='horizontal', fraction=0.05, label=metric_name)
    plt.show()


def plot_metric_correlations(metrics_dict: Dict[str, Any]):
    """
    Corner pair plot of per-point quality metrics: reprojection error, std, parallax and
    observation count.
    """
    import pandas as pd
    import seaborn as sns

    columns = {
        'MRE (px)': 'mre_per_point',
        'std (px)': 'std_per_point',
        'Parallax score': 'parallax_score',
        'Observations': 'observation_count'
    }
    data = {name: np.asarray(np.asarray(metrics_dict[key]), dtype=np.float64).ravel()
            for name, key in columns.items() if metrics_dict.get(key) is not None}

    if 'MRE (px)' not in data:
        print("No per-point metrics found to plot.")
        return None

    df = pd.DataFrame(data).replace([np.inf, -np.inf], np.nan).dropna()

    g = sns.PairGrid(df, corner=True, diag_sharey=False, height=2.2)
    g.map_diag(sns.histplot, color=DIAG_COLOUR, alpha=0.5, edgecolor=DIAG_COLOUR, linewidth=0.6)

    lower = list(zip(*np.tril_indices(df.shape[1], -1)))
    for (i, j), colour in zip(lower, sns.color_palette('Set2', len(lower))):
        g.axes[i, j].scatter(df.iloc[:, j], df.iloc[:, i], s=8, facecolor=[*colour, 0.3],
                             edgecolor=[*0.8 * np.array(colour), 0.6], linewidth=0.5)

    return g


def plot_parameter_correlations(camera: 'CameraModel', cmap: str = CORR_CMAP):
    """
    Correlation matrices of a camera's intrinsics and extrinsics.
    """
    import seaborn as sns

    parts = []
    if camera.intrinsics.covariance is not None:
        coeffs = dist_coeffs_names(camera.distortion_model)
        parts.append((f"Intrinsics ({camera.distortion_model} model)", camera.intrinsics.covariance,
                      ['fx', 'fy', 'cx', 'cy'] + coeffs))
    if camera.extrinsics.covariance is not None:
        parts.append(("Extrinsics (se(3))", camera.extrinsics.covariance, EXTRINSICS_NAMES))

    if not parts:
        print(f"Camera '{camera.name}' has no covariance data.")
        return None

    fig, axes = plt.subplots(1, len(parts), figsize=(6.5 * len(parts), 5.5), squeeze=False, layout='constrained')

    for ax, (title, cov, labels) in zip(axes[0], parts):
        corr = covariance_to_correlation(np.asarray(cov, dtype=np.float64))
        labels = labels[:len(corr)]
        sns.heatmap(corr, ax=ax, mask=np.triu(np.ones_like(corr, dtype=bool), 1), cmap=cmap, vmin=-1, vmax=1,
                    annot=True, fmt='.2f', annot_kws=dict(size=7), square=True,
                    xticklabels=labels, yticklabels=labels, cbar_kws=dict(shrink=0.7))
        ax.set_title(title)

    fig.suptitle(f"Correlation matrices: camera {camera.name}")

    return fig


# ──────────────── Bundle adjustment matrices ────────────────

def _param_axis(layout: 'ParameterLayout', camera_names: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    """Parameters of the layout regrouped per camera / frame / point."""

    section, group, label = np.array(layout.labels(camera_names)).T
    axis = dict(idx=np.arange(len(section)), section=section, group=group, label=label)
    _, first, inverse = np.unique(_group_keys(axis), return_index=True, return_inverse=True)
    order = np.argsort(first[inverse], kind='stable')

    return {k: a[order] for k, a in axis.items()}


def _runs(keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Starts and stops of the runs of equal consecutive keys."""
    change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    return np.r_[0, change], np.r_[change, len(keys)]


def _group_keys(axis: Dict[str, np.ndarray]) -> np.ndarray:
    return np.char.add(np.char.add(axis['section'], '\0'), axis['group'])


def _draw_axis_labels(ax, axis: Dict[str, np.ndarray], side: str, max_fine: int, max_groups: int):

    top = side == 'top'
    n = len(axis['idx'])
    offset = 2.0
    unit = (ax.bbox.width if top else ax.bbox.height) * 72 / ax.figure.dpi / n     # points per element (approx.)

    def place(pos, off):
        if top:
            return dict(xy=(pos, 1), xycoords=('data', 'axes fraction'), xytext=(0, off), textcoords='offset points')
        return dict(xy=(1, pos), xycoords=('axes fraction', 'data'), xytext=(off, 0), textcoords='offset points')

    def text(pos, s, off, fs, rotate):
        align = dict(ha='center', va='bottom') if top else dict(ha='left', va='center')
        ax.annotate(s, **place(pos, off), **align, fontsize=fs, rotation=(90 if top else 270) if rotate else 0)

    def tick(pos, length, lw, color):
        ax.annotate('', **place(pos, length), arrowprops=dict(arrowstyle='-', lw=lw, color=color, shrinkA=0, shrinkB=0))

    if n <= max_fine and any(axis['label']) and unit >= 4.5:
        fs = min(6.0, unit - 0.5)
        rotate = top and n > 40

        for k, s in enumerate(axis['label']):
            text(k, s, offset, fs, rotate)

        longest = max(len(s) for s in axis['label'])
        offset += (0.65 * fs * longest if rotate or not top else fs) + 3

    starts, stops = _runs(_group_keys(axis))
    room = unit * np.min(stops - starts)        # narrowest group, in points

    if len(starts) <= max_groups and any(axis['group']) and room >= 5:
        fs = 8 if len(starts) <= 24 else 6

        width = 0.65 * fs * max(len(axis['group'][a]) for a in starts)
        along = width + 4 <= room       # text runs along the axis edge (horizontal on top, vertical on the right)
        for a, b in zip(starts, stops):
            text((a + b - 1) / 2, axis['group'][a], offset, min(fs, room - 1), along != top)

        offset += (fs if along else width) + 4
        for a in starts[1:]:
            tick(a - 0.5, offset, 0.6, '#3d5a98')

    starts, stops = _runs(axis['section'])
    if len(starts) > 1:
        for a, b in zip(starts, stops):
            if unit * (b - a) >= 0.65 * 11 * len(axis['section'][a]):
                text((a + b - 1) / 2, axis['section'][a], offset, 11, not top)
        for a in starts[1:]:
            tick(a - 0.5, offset + 14, 1.0, '#a3268c')


def _draw_block_matrix(
        M,
        rows: Dict[str, np.ndarray],
        cols: Dict[str, np.ndarray],
        scale: str,
        drop_empty_rows: bool,
        max_pixels: int,
        max_fine: int,
        max_groups: int,
        aspect: str,
        figsize: Tuple[float, float],
        title: Optional[str]
    ):
    """
    Draw a matrix (dense or sparse) with its rows and columns reordered and labelled.
    Very large matrices are pooled to max_pixels.
    """

    M = coo_matrix(M)
    nz = M.data != 0
    r, c, v = M.row[nz], M.col[nz], M.data[nz]

    if scale == 'auto':
        if M.dtype == bool:
            scale = 'structure'
        else:
            unit = M.shape[0] == M.shape[1] and np.allclose(M.diagonal(), 1) and np.all(np.abs(v) <= 1 + 1e-9)
            scale = 'signed' if unit else 'log'
    if scale not in ('structure', 'log', 'signed'):
        raise ValueError(f"scale must be 'auto', 'structure', 'log' or 'signed', got '{scale}'")

    def positions(axis, size):
        pos = np.full(size, -1, dtype=np.int64)
        pos[axis['idx']] = np.arange(len(axis['idx']))
        return pos

    pr, pc = positions(rows, M.shape[0])[r], positions(cols, M.shape[1])[c]
    shown = (pr >= 0) & (pc >= 0)
    pr, pc, v = pr[shown], pc[shown], v[shown].astype(np.float64)

    if drop_empty_rows:
        has = np.zeros(len(rows['idx']), dtype=bool)
        has[pr] = True
        rows = {k: a[has] for k, a in rows.items()}
        pr = np.cumsum(has)[pr] - 1

    nr, nc = len(rows['idx']), len(cols['idx'])
    H, W = min(nr, max_pixels), min(nc, max_pixels)

    vals = {
        'structure': np.ones_like(v),
        'log': np.log10(np.abs(v)),
        'signed': v
    }[scale]

    order = np.argsort(np.abs(v), kind='stable')
    img = np.full((H, W), np.nan)
    img[(pr * H // nr)[order], (pc * W // nc)[order]] = vals[order]

    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    ax.set_facecolor('#fbfbee')

    if scale == 'structure':
        cmap, vmin, vmax = ListedColormap(['#8c8c8c']), 0, 1

    elif scale == 'signed':
        lim = float(np.max(np.abs(v))) if len(v) else 1.0
        cmap, vmin, vmax = 'RdBu_r', -lim, lim
    else:
        cmap = 'viridis'
        vmin, vmax = (np.percentile(vals, 1), np.max(vals)) if len(v) else (0, 1)

    im = ax.imshow(img, extent=(-0.5, nc - 0.5, nr - 0.5, -0.5), interpolation='nearest', aspect=aspect,
                   cmap=cmap, vmin=vmin, vmax=vmax, zorder=1)

    # Grid, group and section lines
    if nr <= max_fine and nc <= max_fine:
        ax.vlines(np.arange(1, nc) - 0.5, -0.5, nr - 0.5, color='#b9d9a6', lw=0.3, zorder=2)
        ax.hlines(np.arange(1, nr) - 0.5, -0.5, nc - 0.5, color='#b9d9a6', lw=0.3, zorder=2)

    for axis, lines, other in ((cols, ax.vlines, nr), (rows, ax.hlines, nc)):
        starts = _runs(_group_keys(axis))[0][1:]
        if len(starts) <= 4 * max_groups:
            lines(starts - 0.5, -0.5, other - 0.5, color='#3d5a98', lw=0.5, alpha=0.6, zorder=3)
        lines(_runs(axis['section'])[0][1:] - 0.5, -0.5, other - 0.5, color='#a3268c', lw=1.0, zorder=4)

    ax.set_xticks([])
    ax.set_yticks([])

    _draw_axis_labels(ax, cols, 'top', max_fine, max_groups)
    _draw_axis_labels(ax, rows, 'right', max_fine, max_groups)

    if scale != 'structure':
        label = 'log$_{10}$ |value|' if scale == 'log' else 'value'
        fig.colorbar(im, ax=ax, location='bottom', fraction=0.03, pad=0.01, aspect=50, label=label)

    if title:
        fig.suptitle(title)

    return fig


def plot_parameter_matrix(
        M,
        layout: 'ParameterLayout',
        camera_names: Optional[Sequence[str]] = None,
        scale: str = 'auto',
        max_pixels: int = 2000,
        max_fine: int = 150,
        max_groups: int = 60,
        figsize: Tuple[float, float] = (12, 12),
        title: Optional[str] = None
    ):
    """
    Plots a matrix of the bundle adjustment: J^T J, a covariance or a correlation,
    over the whole optimisation vector or only its camera part.

    Parameters are regrouped per camera / frame / point.

    Similar to figures in 10.3390/s24237416

    Args:
        M: Square matrix, dense or sparse. Boolean for the structure only
        layout: Layout of the optimisation vector
        camera_names: Optional camera names
        scale: 'structure' (non-zero entries), 'log' (log10 of the magnitude), 'signed' (diverging, e.g. correlation),
               or 'auto' (structure if boolean, signed if unit diagonal and |values| <= 1, log otherwise)
        max_pixels: Larger matrices are pooled to this many pixels per side
        max_fine: Per-parameter labels and grid up to this many parameters
        max_groups: Group labels up to this many groups per side
        figsize: Figure size
        title: Optional title
    """

    axis = _param_axis(layout, camera_names)
    axis = {k: a[axis['idx'] < M.shape[0]] for k, a in axis.items()}

    return _draw_block_matrix(
        M=M,
        rows=axis,
        cols=axis,
        scale=scale,
        drop_empty_rows=False,
        max_pixels=max_pixels,
        max_fine=max_fine,
        max_groups=max_groups,
        aspect='equal',
        figsize=figsize,
        title=title
    )


def plot_jacobian(
        J,
        layout: 'ParameterLayout',
        camera_names: Optional[Sequence[str]] = None,
        scale: str = 'auto',
        drop_empty_rows: bool = True,
        max_pixels: int = 2000,
        max_fine: int = 150,
        max_groups: int = 60,
        figsize: Tuple[float, float] = (10, 12),
        title: Optional[str] = None
    ):
    """
    Plots the bundle adjustment Jacobian (residuals x parameters).

    Args:
        J: Jacobian (dense or sparse), or its sparsity pattern
        layout: Layout of the optimisation vector
        drop_empty_rows: Hide the rows without any non-zero entry (unobserved points)
    """

    if J.shape[1] != layout.size:
        raise ValueError(f"Jacobian has {J.shape[1]} columns, the layout {layout.size} parameters")

    section, group = layout.residual_labels(J.shape[0], camera_names)

    rows = dict(
        idx=np.arange(J.shape[0]),
        section=section,
        group=group,
        label=np.full(J.shape[0], '')
    )

    return _draw_block_matrix(
        M=J,
        rows=rows,
        cols=_param_axis(layout=layout,camera_names=camera_names),
        scale=scale,
        drop_empty_rows=drop_empty_rows,
        max_pixels=max_pixels,
        max_fine=max_fine,
        max_groups=max_groups,
        aspect='auto',
        figsize=figsize,
        title=title
    )


def plot_parameter_pairs(
        camera_or_cov: Union['CameraModel', ArrayLike],
        part: str = 'intrinsics',
        labels: Optional[Sequence[str]] = None,
        nb_samples: int = 1000,
        seed: int = 0,
        cmap: str = CORR_CMAP
    ):
    """
    Corner pair plot of samples drawn from a posterior covariance, points coloured by their correlation
    coefficient.

    Parameters with zero variance (fixed) are not plotted.

    Args:
        camera_or_cov: A CameraModel, or a covariance matrix
        part: 'intrinsics' or 'extrinsics' (CameraModel only)
        labels: Parameter names (covariance only)
        nb_samples: Samples drawn from the Gaussian
        seed: Random seed for the samples
        cmap: Diverging colormap for the correlation
    """
    import pandas as pd
    import seaborn as sns

    title = None

    if isinstance(camera_or_cov, CameraModel):
        cam = camera_or_cov
        if part == 'intrinsics':
            cov, labels = cam.intrinsics.covariance, ['fx', 'fy', 'cx', 'cy'] + dist_coeffs_names(cam.distortion_model)
        elif part == 'extrinsics':
            cov, labels = cam.extrinsics.covariance, EXTRINSICS_NAMES
        else:
            raise ValueError(f"part must be 'intrinsics' or 'extrinsics', got '{part}'")
        if cov is None:
            raise ValueError(f"Camera '{cam.name}' has no {part} covariance")

        title = f"{part.title()} posterior: camera {cam.name}"

    else:
        cov = camera_or_cov

    cov = np.asarray(cov, dtype=np.float64)
    labels = list(labels) if labels is not None else [f'p{i}' for i in range(len(cov))]
    free = np.diag(cov) > 0
    cov = cov[np.ix_(free, free)]
    labels = [f'Δ{l}' for l, f in zip(labels, free) if f]

    samples = np.random.default_rng(seed).multivariate_normal(np.zeros(len(labels)), cov, nb_samples, method='eigh')

    corr = covariance_to_correlation(cov)
    cm = plt.get_cmap(cmap)

    g = sns.PairGrid(pd.DataFrame(samples, columns=labels), corner=True, diag_sharey=False, height=1.6)
    g.map_diag(sns.kdeplot, fill=True, color=DIAG_COLOUR, alpha=0.35, linewidth=1)

    for i, j in zip(*np.tril_indices(len(labels), -1)):
        ax, colour = g.axes[i, j], np.array(cm(0.5 + 0.5 * corr[i, j]))

        ax.scatter(samples[:, j], samples[:, i], s=10, facecolor=[*colour[:3], 0.3],
                   edgecolor=[*0.8 * colour[:3], 0.6], linewidth=0.5)

        ax.text(0.04, 0.96, f'ρ={corr[i, j]:.2f}', transform=ax.transAxes, ha='left', va='top', fontsize=7,
                color='0.2', fontweight='bold' if abs(corr[i, j]) > 0.5 else 'normal',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.8), zorder=3)

    g.tick_params(axis='x', labelrotation=45, labelsize=7)
    g.tight_layout()

    if title:
        g.figure.suptitle(title)
        g.figure.subplots_adjust(top=0.95)

    return g
