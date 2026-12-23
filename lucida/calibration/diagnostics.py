import warnings
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from lucida import CameraRig
from lucida import visualisation as viz
from lucida.geometry import largest_std
from lucida.utils import format_intrinsics_report, format_extrinsics_report, format_lens_report, format_rig_errors


def report(
        rig: 'CameraRig',
        points2d: Optional[np.ndarray] = None,
        frame: Optional[int] = None,
        select: str = '',
        flip: str = '',
) -> dict:
    """
    Prints calibration reports and plots diagnostic figures for a rig.

    Args:
        - rig: The (calibrated) CameraRig
        - points2d: Optional, observed 2D points (e.g. the 'observed_points' (C, P, N, 2) array).
        - frame: Optional frame index to inspect.
        - select: 'worst_point' | 'worst_frame' | '' (most detections). Used when 'frame' is None.
        - flip: Axes of the 3D scene to flip, e.g. 'z' or 'yz'.

    Returns:
        A dict with metrics (empty if points2d is None).
    """

    print(format_intrinsics_report(rig))
    print(format_extrinsics_report(rig))

    lens = format_lens_report(rig)
    if lens:
        print(lens)

    if points2d is None:
        viz.draw_calibration_scene(rig=rig, flip=flip, title=f'Calibration Setup ({len(rig)} cameras)')
        plt.show()

        if any(cam.intrinsics.has_focus for cam in rig):
            viz.plot_blur(rig)

        for cam in rig:
            viz.plot_parameter_correlations(cam)
        viz.plot_intrinsics(rig)

        return {}

    visibility = np.isfinite(points2d).all(axis=-1)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=UserWarning)
        points3d, covariance = rig.triangulate(points2d.reshape(len(rig), -1, 2), return_covariance=True)

    points3d = points3d.reshape(points2d.shape[1:-1] + (3,))

    uncertainty = largest_std(covariance).reshape(points3d.shape[:-1])     # std dev, worst direction
    known = np.isfinite(uncertainty)

    metrics = rig.compute_metrics(
        points2d=points2d,
        points3d=points3d,
        per_point=True,
        per_view=True,
        include_residuals=True
    )

    per_point_err = metrics['mre_per_point']
    per_obs_err = np.linalg.norm(metrics['residuals'], axis=-1)

    parallax = metrics.get('parallax_score')

    print(format_rig_errors(rig, per_obs_err))
    print(f"Global MRE: {metrics['mre']:.4f} px")
    print(f"Global STD: {metrics['std']:.4f} px")

    if known.any():
        print(
            f"3D uncertainty (std dev in the worst direction): median {np.nanmedian(uncertainty):.3g}, "
            f"95 % of points below {np.nanpercentile(uncertainty, 95):.3g}"
            + ("" if 'uncertainty' in rig.stats else " (observations only, calibration uncertainty not known)")
        )

    if np.all(np.isnan(per_point_err)):
        worst, worst_point = None, None
    else:
        worst = np.unravel_index(np.nanargmax(per_point_err), per_point_err.shape)
        worst_point = int(worst[1])
        print(f"Worst 3D point: frame {worst[0]}, point {worst_point} (error {per_point_err[worst]:.4f} px)")

    if frame is None:

        if select == 'worst_point' and worst is not None:
            frame = int(worst[0])

        elif select == 'worst_frame' and worst is not None:

            # TODO: rename 'mre_per_view' to 'mre_per_camera'?
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)  # frames without any point
                per_frame_err = np.nanmean(np.asarray(per_point_err), axis=1)

            frame = int(np.nanargmax(per_frame_err))

        else:
            frame = int(np.argmax(np.sum(visibility, axis=(0, 2))))

    viz.draw_calibration_scene(
        rig=rig,
        points3d=points3d[frame],
        points2d=points2d[:, frame],
        visibility_mask=visibility[:, frame],
        point_errors=per_obs_err[:, frame],
        worst_point_idx=worst_point,
        frustum_scale=0.5,
        flip=flip,
        title=f"3D Scene (Frame {frame})"
    )
    plt.show()

    viz.plot_metric_correlations(metrics)

    if parallax is not None:
        viz.plot_spatial_metric(
            points3d=points3d,
            metric_values=parallax,
            metric_name='Parallax score (higher is better)',
            cmap='RdYlGn',
            vmin=0.0, vmax=1.0
        )

    viz.plot_spatial_metric(
        points3d=points3d,
        metric_values=per_point_err,
        metric_name='Reprojection error (px)',
        cmap='turbo',
        vmax=5.0
    )

    if known.any():
        viz.plot_spatial_metric(
            points3d=points3d,
            metric_values=uncertainty,
            metric_name='3D uncertainty (std dev, worst direction)',
            cmap='turbo',
            vmax=float(np.nanpercentile(uncertainty, 98))
        )

    if any(cam.intrinsics.has_focus for cam in rig):
        viz.plot_blur(rig)

    for cam in rig:
        viz.plot_parameter_correlations(cam)

    viz.plot_intrinsics(rig)

    return metrics
