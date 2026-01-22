from pathlib import Path
from typing import Optional, Any, Dict, Sequence, Tuple, Union
import numpy as np
import cv2
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.spatial import ConvexHull, QhullError

from lucida import CameraRig, CameraModel, Intrinsics
from lucida.calibration.covariance import covariance_to_correlation
from lucida.core.commons import coordinate_systems, dist_coeffs_names
from lucida.geometry.backend import xp, ArrayLike, xp_float
from lucida.geometry import transform_points, homogenize, safe_nanmean, safe_nanmin, safe_nanmax, lookat_matrix


CUSTOM_COLORS = ['#9B5DE5', '#EF476F', '#FFD166', '#00BBF9', '#00F5D4', '#118ab2', '#073b4c', '#ee6c4d']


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


def _rig_alignment_matrix(rig: CameraRig, mode: str = 'down') -> xp.ndarray:
    """
    Computes a 4x4 rotation matrix to align the rig's primary axis with a specific plot orientation.
    """

    anchor = rig.anchor_camera
    rig_dir = anchor.T[2, :3] if anchor else rig.directionality[0]

    T_align_z = lookat_matrix(eye=xp.zeros(3), target=rig_dir, up=xp.array([0., -1., 0.]))

    if mode == 'forward':
        # Align rig direction with plot forward (inside the screen)
        return T_align_z

    elif mode == 'down':
        # Align rig direction with downwards (facing the floor)
        R_z_to_y = xp.array([
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 1]
        ], dtype=xp_float)
        return R_z_to_y @ T_align_z

    elif mode == 'left':
        # Align rig direction with plot left
        R_z_to_x = xp.array([
            [0, 0, -1, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1]
        ], dtype=xp_float)
        return R_z_to_x @ T_align_z

    elif mode == 'right':
        # Align rig direction with plot right
        R_z_to_pos_x = xp.array([
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, 0, 1]
        ], dtype=xp_float)
        return R_z_to_pos_x @ T_align_z

    elif mode == 'up':
        # Align rig direction with up (facing ceiling)
        R_z_to_neg_y = xp.array([
            [-1, 0, 0, 0],
            [0, 0, -1, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 1]
        ], dtype=xp_float)
        return R_z_to_neg_y @ T_align_z

    return xp.eye(4, dtype=xp_float)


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
    radii = np.sqrt(vals) * scale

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
        scale: float = 1.0,
        color: str = 'orange',
        alpha: float = 0.2,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """
    Draws uncertainty ellipsoids around camera centers based on their extrinsics covariance.

    Args:
        sigma: Statistical confidence (1.0 = 68%, 2.0 = 95%, 3.0 = 99.7%)
        scale: Artificial multiplier to make microscopic errors visible in large scenes.
    """

    ax = _init_plot(ax)

    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)
    total_scale = sigma * scale

    for cam in rig:
        if cam.extrinsics.covariance is None:
            continue

        # Extract Covariance
        # The covariance in Extrinsics is 6x6 [rx, ry, rz, tx, ty, tz]
        covariance = np.asarray(cam.extrinsics.covariance)
        pos_cov = covariance[3:6, 3:6]  # we only want the position uncertainty

        # This covariance is in the frame of the definition (w2c)
        # However visualisation is in world coordinates (c2w)
        # -> so rotate the covariance ellipsoid by R^T (cam-to-world rotation)
        R_c2w = np.asarray(cam.R_c2w)
        pos_cov_world = R_c2w @ pos_cov @ R_c2w.T

        center_world = np.asarray(cam.center)

        X, Y, Z = _generate_ellipsoid(pos_cov_world, center_world, scale=total_scale)

        # Transform to mpl viz frame
        # Flatten, transform, reshape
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

    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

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

    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

    if np.isscalar(list(aabb.values())[0]):
        # Relative extents: Center around the focal point
        cx, cy, cz = xp.asarray(center_point) if center_point is not None else xp.array([0, 0, 0])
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
    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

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

    points2d = xp.asarray(points2d)
    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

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
        mask = xp.isfinite(points2d[c, :, 0])
        if visibility_mask is not None:
            mask = mask & visibility_mask.astype(bool)[c]

        if not xp.any(mask):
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

    points3d = xp.asarray(points3d)
    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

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

    points2d = xp.asarray(points2d)
    points3d = xp.asarray(points3d)
    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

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

    pts_local = xp.asarray(object_points)
    T_o2w = xp.asarray(object_pose)
    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

    # Transform points: object local -> world
    pts_local_h = homogenize(pts_local)
    pts_world_h = pts_local_h @ T_o2w.T

    # Transform world -> mpl visualisation
    pts_viz = np.asarray(transform_points(pts_world_h[:, :3], view_transform))

    ax.scatter(pts_viz[:, 0], pts_viz[:, 1], pts_viz[:, 2],
               c=color, s=20, marker='+', label=label, alpha=0.8)

    # Draw object gizmo (RGB)
    axis_len = xp.max(xp.ptp(pts_local, axis=0)) * 0.2  # 20% of object size
    if axis_len < 1e-3:
        axis_len = 0.1

    # Origin X, Y, Z in *object local* frame
    axes_local = xp.array([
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

    T_mpl = coordinate_systems.get('matplotlib', xp.eye(4))

    if rig_orientation is not None:
        leveling = _rig_alignment_matrix(rig, mode=rig_orientation)
        T_view = T_mpl @ leveling
    elif view_transform is not None:
        T_view = xp.asarray(view_transform)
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
        scale=100.0,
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

def plot_intrinsics(
        intrinsics_or_camera: Union['Intrinsics', 'CameraModel'],
        image_path: Optional[Union[str, Path]] = None,
        grid_steps: int = 25,
        arrow_scale: Optional[float] = None,
        alpha: float = 0.5,
        vmin: Optional[float] = 0.0,
        vmax: Optional[float] = 0.65,
        figsize: tuple = (12, 9)
    ):
    """
    Visualises the camera intrinsics distortion.

    If image_path is provided:
        Displays the undistorted image with a straight grid overlay.
    If image_path is None:
        Displays a quiver plot (vector field) and heatmap of the distortion.
    """

    if isinstance(intrinsics_or_camera, CameraModel):
        intrinsics = intrinsics_or_camera.intrinsics
        name = intrinsics_or_camera.name
    else:
        intrinsics = intrinsics_or_camera
        name = None

    w, h = intrinsics_or_camera.image_size
    model = intrinsics_or_camera.distortion_model

    # Image Mode: undistort and check straightness
    if image_path:

        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Could not load image at {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Generate the undistortion map using the intrinsics objects's logic
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        dst_points = np.stack([u.ravel(), v.ravel()], axis=1)
        # Find where each 'ideal' pixel came from in the 'distorted' image
        src_points = np.asarray(intrinsics_or_camera.distort(dst_points)).astype(np.float32)

        map_x = src_points[:, 0].reshape((h, w))
        map_y = src_points[:, 1].reshape((h, w))

        # Remap the image (undistort)
        undistorted_img = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)

        fig, ax = plt.subplots(figsize=figsize)

        ax.imshow(undistorted_img)

        # Overlay a faint, perfectly straight grid
        x_grid = np.linspace(0, w, grid_steps)
        y_grid = np.linspace(0, h, grid_steps)

        for x in x_grid:
            ax.axvline(x, color='cyan', linewidth=0.5, alpha=alpha)
        for y in y_grid:
            ax.axhline(y, color='cyan', linewidth=0.5, alpha=alpha)

        camera_name = f' (camera {name})' if name else ''
        plt.title(f"Undistorted image{camera_name}: {model} model")

        # image size in bottom left
        ax.text(0.01, -0.02, f"Resolution: {w} x {h}", transform=ax.transAxes,
                fontsize=10, color='gray', verticalalignment='top')

        plt.axis('off')
        plt.show()

    # Vector mode: Quiver and heatmap
    else:
        # Create grid for vectors
        u, v = np.meshgrid(
            np.linspace(0, w, grid_steps),
            np.linspace(0, h, grid_steps)
        )
        ideal_pts = np.stack([u.ravel(), v.ravel()], axis=1)
        distorted_pts = np.asarray(intrinsics.distort(ideal_pts))

        d = distorted_pts - ideal_pts
        du = d[:, 0]
        dv = d[:, 1]
        max_dist = np.max(np.sqrt(du ** 2 + dv ** 2))

        # Auto-scale arrows if not provided:
        # Longest arrow should be roughly 3% of the image width to be visible
        if arrow_scale is None:
            target_len = w * 0.03
            arrow_scale = 1.0 if max_dist < 1e-6 else (target_len / max_dist)

        if vmin is None:
            vmin = np.nanpercentile(np.abs(d), 2)  # robust min

        if vmax is None:
            vmax = np.nanpercentile(np.abs(d), 98)  # robust max

        fig, ax = plt.subplots(figsize=figsize)

        # Heatmap
        dense_steps = 150
        ud, vd = np.meshgrid(np.linspace(0, w, dense_steps), np.linspace(0, h, dense_steps))
        dense_ideal = np.stack([ud.ravel(), vd.ravel()], axis=1)
        dense_distorted = np.asarray(intrinsics.distort(dense_ideal))
        dense_dist = np.linalg.norm(dense_distorted - dense_ideal, axis=1).reshape((dense_steps, dense_steps))

        im = ax.imshow(dense_dist, extent=(0, w, h, 0), origin='upper', cmap='magma', alpha=0.9, vmin=vmin, vmax=vmax)

        # Match colorbar height
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.15)
        plt.colorbar(im, cax=cax, label='Distortion Magnitude (pixels)')

        # Plot arrows
        ax.quiver(u, v, du, dv, color='white', alpha=0.8,
                  angles='xy', scale_units='xy',
                  scale=1 / arrow_scale,  # because matplotlib's scale is 'units per arrow length'
                  width=0.0015, headwidth=4, headlength=5)

        ax.scatter(intrinsics.cx, intrinsics.cy, color='red', marker='+', s=150, linewidth=1, label='Principal Point')
        camera_name = f' (camera {name})' if name else ''
        ax.set_title(f'Distortion{camera_name}: {intrinsics.distortion_model} model', pad=20)

        # Remove axes labels and ticks
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        # image size in bottom left
        ax.text(0.01, -0.02, f"Resolution: {w} x {h}", transform=ax.transAxes,
                fontsize=10, color='gray', verticalalignment='top')

        ax.legend(loc='upper right', framealpha=0.5)
        plt.show()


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


def plot_metric_correlations(
        metrics_dict: Dict[str, Any],
        figsize: Tuple[int, int] = (14, 4)
) -> None:
    """
    Plots correlations between different point quality metrics.
    - Error vs. parallax
    - Error vs. observation count
    - std dev vs. error (is high error consistently high or just noisy?)
    """

    mre = np.asarray(xp.asarray(metrics_dict.get('mre_per_point', [])))
    para = np.asarray(xp.asarray(metrics_dict.get('parallax_score', [])))
    track = np.asarray(xp.asarray(metrics_dict.get('observation_count', [])))
    std = np.asarray(xp.asarray(metrics_dict.get('std_per_point', [])))

    if len(mre) == 0:
        print("No per-point metrics found to plot.")
        return

    mask = np.isfinite(mre)
    if len(para) > 0: mask &= np.isfinite(para)
    if len(track) > 0: mask &= np.isfinite(track)
    if len(std) > 0: mask &= np.isfinite(std)

    mre = mre[mask]
    if len(para) > 0: para = para[mask]
    if len(track) > 0: track = track[mask]
    if len(std) > 0: std = std[mask]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Error vs. Parallax
    if len(para) > 0:
        axes[0].scatter(para, mre, s=5, alpha=0.4, c='teal')
        axes[0].set_xlabel('Parallax score (higher is better)')
        axes[0].set_ylabel('Mean Reprojection Error (px)')
        axes[0].set_title('Error vs. Parallax')
        axes[0].set_ylim(0, np.percentile(mre, 98))
        axes[0].grid(True, alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "No parallax data", ha='center')

    # Error vs. Observation count
    if len(track) > 0:
        unique_tracks = np.unique(track)
        if len(unique_tracks) < 20:
            data_to_plot = [mre[track == t] for t in unique_tracks]
            axes[1].boxplot(data_to_plot, positions=unique_tracks, widths=0.6, showfliers=False)
            axes[1].set_xlabel('Observation count (cameras)')
            axes[1].set_ylabel('Mean Reprojection Error (px)')
            axes[1].set_title('Error vs. Observation count')
        else:
            axes[1].scatter(track, mre, s=5, alpha=0.4, c='purple')
    else:
        axes[1].text(0.5, 0.5, "No obs. count data", ha='center')

    # std vs. error
    if len(std) > 0:
        axes[2].scatter(mre, std, s=5, alpha=0.4, c='orange')
        axes[2].set_xlabel('Mean Reprojection Error (px)')
        axes[2].set_ylabel('std dev of Error (px)')
        axes[2].set_title('Consistency check')
        lim = max(np.percentile(mre, 98), np.percentile(std, 98))
        axes[2].plot([0, lim], [0, lim], 'k--', alpha=0.5, label='y=x')
        axes[2].set_xlim(0, lim)
        axes[2].set_ylim(0, lim)
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()
    else:
        axes[2].text(0.5, 0.5, "No std data", ha='center')

    plt.tight_layout()
    plt.show()


def plot_parameter_correlations(
        camera: 'CameraModel',
        figsize: Tuple[int, int] = (14, 6),
        cmap: str = 'RdBu_r'
) -> None:
    """Plots the Correlation matrices for Intrinsics and Extrinsics."""

    has_intr = camera.intrinsics.covariance is not None
    has_extr = camera.extrinsics.covariance is not None

    if not has_intr and not has_extr:
        print(f"Camera '{camera.name}' has no covariance data.")
        return

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Intrinsics
    if has_intr:
        cov_I = np.asarray(camera.intrinsics.covariance)
        corr_I = covariance_to_correlation(cov_I)
        coeffs_names = dist_coeffs_names(camera.distortion_model)
        labels_I = ['fx', 'fy', 'cx', 'cy'] + coeffs_names

        # Truncate labels if matrix size doesn't match expected model (e.g. partial calibration)
        if len(labels_I) != corr_I.shape[0]:
            labels_I = labels_I[:corr_I.shape[0]]

        im1 = axes[0].imshow(corr_I, cmap=cmap, vmin=-1, vmax=1)
        axes[0].set_title(f"Intrinsics Correlation\n{camera.distortion_model.title()} model ({', '.join(coeffs_names)})")

        # Ticks
        axes[0].set_xticks(range(len(labels_I)))
        axes[0].set_yticks(range(len(labels_I)))
        axes[0].set_xticklabels(labels_I, rotation=45)
        axes[0].set_yticklabels(labels_I)

        # Annotate values
        for i in range(len(labels_I)):
            for j in range(len(labels_I)):
                val = corr_I[i, j]
                if abs(val) > 0.3:  # only show significant correlations
                    color = "white" if abs(val) > 0.7 else "black"
                    axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

        plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    else:
        axes[0].text(0.5, 0.5, "No Intrinsics covariance", ha='center')
        axes[0].axis('off')

    # Extrinsics
    if has_extr:
        cov_E = np.asarray(camera.extrinsics.covariance)
        corr_E = covariance_to_correlation(cov_E)
        labels_E = ['rx', 'ry', 'rz', 'tx', r'$\tau$y', r'$\tau$z']

        im2 = axes[1].imshow(corr_E, cmap=cmap, vmin=-1, vmax=1)
        axes[1].set_title("Extrinsics Correlation\nLie Algebra SE(3)")

        axes[1].set_xticks(range(6))
        axes[1].set_yticks(range(6))
        axes[1].set_xticklabels(labels_E, rotation=45)
        axes[1].set_yticklabels(labels_E)

        for i in range(6):
            for j in range(6):
                val = corr_E[i, j]
                if abs(val) > 0.3:
                    color = "white" if abs(val) > 0.7 else "black"
                    axes[1].text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    else:
        axes[1].text(0.5, 0.5, "No Extrinsics Covariance", ha='center')
        axes[1].axis('off')

    plt.suptitle(f"Correlation matrices: Camera {camera.name}")
    plt.tight_layout()
    plt.show()