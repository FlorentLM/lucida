from typing import Optional, Any, Dict, Sequence, Tuple, Union
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

from lucida import CameraRig
from lucida.geometry.backend import xp, ArrayLike
from lucida.geometry import intersect_rays, transform_points, homogenize


CUSTOM_COLORS = ['#9B5DE5', '#EF476F', '#FFD166', '#00BBF9', '#00F5D4', '#118ab2', '#073b4c', '#ee6c4d']


def truncate_colormap(cmap, minval: float = 0.0, maxval: float = 1.0, n: int = 100):
    import matplotlib.colors as colors
    return colors.LinearSegmentedColormap.from_list(
        f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
        cmap(np.linspace(minval, maxval, n))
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

    legend = ax.get_legend()
    if legend:
        ax.legend(loc='upper right', fontsize='small')
    if title:
        plt.title(title)

    plt.tight_layout()
    
    return ax


# Tiny geometry helper

def calculate_depths(T_c2w: ArrayLike, scale: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculates the focal point, and the depth for each camera frustum relative to the focal point.
    (intersects rays to find scene center in world space)
    """

    T_c2w = xp.asarray(T_c2w)
    centers = T_c2w[:, :3, 3]
    axes = T_c2w[:, :3, 2]

    focal_point = intersect_rays(centers, axes)

    diffs = centers - focal_point
    dists = xp.linalg.norm(diffs, axis=1)

    depths = dists * scale
    depths = xp.where(depths < 1e-3, 1.0, depths)

    return np.asarray(focal_point), np.asarray(depths)


# Plotting functions

def draw_trust_volume(
        trust_volume: Dict[str, Any],
        center_point: Optional[ArrayLike] = None,
        color: str = '#96d895',
        alpha: float = 0.05,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:

    ax = _init_plot(ax)
        
    if not trust_volume:
        return ax

    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

    if np.isscalar(list(trust_volume.values())[0]):
        # Relative extents: Center around the focal point
        cx, cy, cz = xp.asarray(center_point) if center_point is not None else xp.array([0, 0, 0])
        sx, sy, sz = trust_volume['x'], trust_volume['y'], trust_volume['z']
        min_x, max_x = cx - sx / 2, cx + sx / 2
        min_y, max_y = cy - sy / 2, cy + sy / 2
        min_z, max_z = cz - sz / 2, cz + sz / 2
    else:
        # Absolute coordinates
        min_x, max_x = trust_volume['x']
        min_y, max_y = trust_volume['y']
        min_z, max_z = trust_volume['z']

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
        cameras_names: Optional[Sequence[str]] = None,
        colors: Optional[Sequence[str]] = None,
        title: Optional[str] = None,
        view_transform: Optional[ArrayLike] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """
    Draws camera frustums.
    """

    ax = _init_plot(ax)

    C = len(rig)

    if depth is None:
        _, depth = calculate_depths(rig.T_c2w, scale=frustum_scale)
    else:
        depth = np.atleast_1d(depth)
        if len(depth) == 1:
            depth = np.ones(C, dtype=np.float32) * depth

    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

    if colors is None:
        colors = CUSTOM_COLORS * (C // len(CUSTOM_COLORS) + 1)
    if cameras_names is None:
        cameras_names = [cam.name for cam in rig]

    for i, cam in enumerate(rig):
        col = colors[i]

        # Returns (5, 3) in world space
        frustum_world = cam.unproject(cam.image_corners[:4], depth=depth[i])
        center_world = cam.center

        # Transform world -> mpl viz
        frustum_viz = transform_points(frustum_world, view_transform)
        center_viz = transform_points(center_world[None, :], view_transform)[0]
        frustum_viz = np.asarray(frustum_viz)
        center_viz = np.asarray(center_viz)

        ax.scatter(*center_viz, color=col, s=20)
        ax.text(*center_viz, s=f" {cameras_names[i]}", color=col, fontsize=8)

        # Frustum face
        face = Poly3DCollection([frustum_viz], facecolors=col, alpha=0.1, linewidths=1.2, edgecolors=col)
        ax.add_collection3d(face)

        # Frustum edges
        for p in frustum_viz[:-1]:
            ax.plot(*zip(center_viz, p), color=col, linestyle='-', linewidth=1.0, alpha=0.3)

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
    """
    Draws 2D observations projected onto the 3D frustum planes.
    """

    ax = _init_plot(ax)

    points2d = xp.asarray(points2d)
    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

    C = len(rig)

    if depth is None:
        _, depth = calculate_depths(rig.T_c2w, scale=1.0)
    else:
        depth = np.atleast_1d(depth)
        if len(depth) == 1:
            depth = np.ones(C, dtype=np.float32) * depth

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

        # Unproject to world space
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
                absent = np.all(~valid, axis=0)
                computable_errors = np.nanmean(errors[:, ~absent], axis=0)
                errors = np.full(errors.shape[1], np.nan)
                errors[~absent] = computable_errors

            cmap = truncate_colormap(plt.cm.brg, 0.45, 1.0).reversed()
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
    """
     Draws the camera rays extending to the depth of the 3D point.
    """

    ax = _init_plot(ax)

    points2d = xp.asarray(points2d)
    points3d = xp.asarray(points3d)
    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

    C, N = points2d.shape[:2]

    if depth is None:
        _, depth = calculate_depths(rig.T_c2w, scale=1.0)
    else:
        depth = np.atleast_1d(depth)
        if len(depth) == 1:
            depth = np.ones(C, dtype=np.float32) * depth

    # Transform target 3D points: world -> mpl viz
    pts_3d_viz = transform_points(points3d, view_transform)
    pts_3d_viz = np.asarray(pts_3d_viz)

    if colors is None:
        colors = CUSTOM_COLORS

    for c, cam in enumerate(rig):
        col = colors[c % len(colors)]

        # Observation points in world space
        # (the start of the ray on the image plane)
        pts_obs_world = cam.unproject(points2d[c], depth=depth[c])
        cam_center_world = cam.center

        # Transform camera geometry from world -> mpl viz
        pts_obs_viz = transform_points(pts_obs_world, view_transform)
        pts_obs_viz = np.asarray(pts_obs_viz)
        cam_center_viz = transform_points(cam_center_world[None, :], view_transform)[0]
        cam_center_viz = np.asarray(cam_center_viz)

        segments = []
        ray_ends = []

        for n in range(N):
            if visibility_mask is not None and not visibility_mask[c, n]:
                continue

            p_obs = pts_obs_viz[n]  # Point on frustum
            p_tri = pts_3d_viz[n]  # 3D point (triangulated)

            if not np.isfinite(p_obs).all() or not np.isfinite(p_tri).all():
                continue

            # Calculate ray extension visually
            # (draw from center -> observation -> (extended to distance of 3D point)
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
    """
    Draws a rigid object (e.g. calibration pattern) based on local points and a pose T_o2w.
    """

    ax = _init_plot(ax)

    pts_local = xp.asarray(object_points)
    T_o2w = xp.asarray(object_pose)
    view_transform = xp.asarray(view_transform) if view_transform is not None else xp.eye(4)

    # Transform points: object local -> world
    pts_local_h = homogenize(pts_local)
    pts_world_h = pts_local_h @ T_o2w.T
    pts_world = pts_world_h[:, :3]

    # Transform world -> mpl visualisation
    pts_viz = transform_points(pts_world, view_transform)
    pts_viz = np.asarray(pts_viz)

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
    axes_viz = transform_points(axes_world_h[:, :3], view_transform)
    axes_viz = np.asarray(axes_viz)

    origin = axes_viz[0]
    ax.plot(*zip(origin, axes_viz[1]), color='r', linewidth=2)  # X
    ax.plot(*zip(origin, axes_viz[2]), color='g', linewidth=2)  # Y
    ax.plot(*zip(origin, axes_viz[3]), color='b', linewidth=2)  # Z

    ax = _finalize_plot(ax, title)
    
    return ax


def visualise_calibration_scene(
        rig: CameraRig,
        points3d: Optional[ArrayLike] = None,
        points2d: Optional[ArrayLike] = None,
        visibility_mask: Optional[ArrayLike] = None,
        trust_volume: Optional[Dict] = None,
        point_errors: Optional[ArrayLike] = None,
        worst_point_idx: Optional[int] = None,
        object_points: Optional[ArrayLike] = None,
        object_pose: Optional[ArrayLike] = None,
        orientation: Optional[str] = None,
        frustum_scale: float = 0.5,
        title: Optional[str] = None,
        ax: Optional[Axes3D] = None
) -> Axes3D:
    """
    Main entry point for visualising the calibration scene.

    Args:
        rig: The CameraRig object.
        points3d: Triangulated points (N, 3).
        points2d: Observed points (C, N, 2).
        visibility_mask: Mask of valid observations (C, N).
        trust_volume: Dictionary defining the volume of trust.
        point_errors: Per-camera per-point errors (C, N) for coloring.
        worst_point_idx: Index of the worst point to highlight.
        object_points: Local coordinates of calibration board points (N, 3).
        object_pose: Transform T_o2w (4, 4) of the calibration board.
        orientation: 'upright' flips Y and Z for better MPL interaction.
        frustum_scale: Scale of camera frustums in the plot.
        ax: Existing Axes3D object.
    """

    ax = _init_plot(ax)

    # Define view transform (matplotlib visualisation space)
    T_view = np.eye(4)
    if orientation is not None and orientation == 'upright':
        T_view[1, 1] = -1
        T_view[2, 2] = -1
    T_view = xp.asarray(T_view)

    focal_point, depths = calculate_depths(rig.T_c2w, scale=frustum_scale)

    # Draw elements (T_view is passed down so they can transform world -> mpl viz at the end)

    if trust_volume is not None:
        draw_trust_volume(
            trust_volume,
            center_point=focal_point,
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
            depth=depths,
            visibility_mask=visibility_mask,
            view_transform=T_view,
            ax=ax
        )

    if points3d is not None and points2d is not None:
        draw_rays(
            points2d,
            points3d,
            rig,
            depth=depths,
            visibility_mask=visibility_mask,
            worst_point_idx=worst_point_idx,
            view_transform=T_view,
            ax=ax
        )

    draw_cameras(
        rig,
        depth=depths,
        view_transform=T_view,
        ax=ax
    )

    # Overlay stats
    if point_errors is not None:
        camera_names = [c.name for c in rig]
        stats_text = "Per-camera errors (px):\n"

        point_errors = np.asarray(point_errors)

        for i, cam_name in enumerate(camera_names):
            errors = point_errors[i]
            valid = np.isfinite(errors)
            if valid.any():
                if errors.ndim == 2:
                    absent = np.all(~valid, axis=0)
                    computable_errors = np.nanmean(errors[:, ~absent], axis=0)
                    errors = np.full(errors.shape[1], np.nan)
                    errors[~absent] = computable_errors

                mean_err = np.nanmean(errors)
                max_err = np.nanmax(errors)
                min_err = np.nanmin(errors)

                stats_text += (f"{cam_name:>10}: Mean={mean_err if np.isfinite(mean_err) else '-':.2f}, "
                               f"Max={max_err if np.isfinite(max_err) else '-':.2f}, "
                               f"Min={min_err if np.isfinite(min_err) else '-':.2f}\n")
            else:
                stats_text += (f"{cam_name:>10}: No observations\n")

        ax.text2D(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9, verticalalignment='top',
                  family='monospace', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax = _finalize_plot(ax, title)

    return ax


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
    Plots the 3D point cloud projected onto XY, XZ, and YZ planes,
    colored by the provided metric values. Useful for finding spatial patterns in errors.
    """
    pts = np.asarray(points3d)
    vals = np.asarray(metric_values)

    # Handle nan in values by masking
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
        # Boxplot is better for discrete X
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

    # 3. Std vs Error
    if len(std) > 0:
        axes[2].scatter(mre, std, s=5, alpha=0.4, c='orange')
        axes[2].set_xlabel('Mean Reprojection Error (px)')
        axes[2].set_ylabel('std dev of Error (px)')
        axes[2].set_title('Consistency check')
        # Add y=x line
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