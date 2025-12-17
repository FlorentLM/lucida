import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from lucida.core.camera_rig import CameraRig
from lucida.visualisation import visualise_calibration_scene, plot_spatial_metric, plot_metric_correlations

##

FOLDER = 'Desktop/3d_ant_data/240905-1616/calibration'
FRAME = None
# METHOD = 'worst_frame'
METHOD = ''

##

if __name__ == "__main__":

    folder_path = Path().home() / FOLDER
    param_file = folder_path / 'camera_rig.toml'

    if not folder_path.is_dir():
        print(f"Folder not found: {folder_path}")
        sys.exit(1)

    if not param_file.exists():
        print(f"Error: {param_file} does not exist.")
        sys.exit(1)

    rig = CameraRig.load(param_file)
    print(f"Loaded rig with {len(rig)} cameras: {[c.name for c in rig]}")

    volume = rig.metadata.get('volume_of_trust', None)

    # Check for debug point data
    pts_path = folder_path / 'ba_points.npz'

    if not pts_path.is_file():
        print("No debug points found (ba_points.npz). Plotting cameras only.")
        visualise_calibration_scene(
            rig=rig,
            trust_volume=volume,
            title=f"Calibration Setup: {folder_path.name}"
        )
        plt.show()
        sys.exit(0)

    print("Debug points found.")
    observed_points_ba = np.load(pts_path)['arr_0']
    visibility = np.isfinite(observed_points_ba).all(axis=-1)

    points3d = rig.triangulate(
        observed_points_ba,
    )

    metrics_dict = rig.reprojection_metrics(
        points2d=observed_points_ba,
        points3d=points3d,
        per_point=True,
        per_view=True,
        include_residuals=True
    )

    per_point_mean_err = metrics_dict['mre_per_point'] # (N,)
    residuals = metrics_dict['residuals']  # (C, N, 2)
    per_obs_error = np.linalg.norm(residuals, axis=-1)  # (C, N)

    parallax = metrics_dict.get('parallax_score', None)

    # Print stats
    print(f"Reprojection errors:")
    for i, cam in enumerate(rig):
        cam_errs = per_obs_error[i, :]

        # Filter out invalid points (residuals for invalid points are 0.0, but mask handles it)
        valid_errs = cam_errs[np.isfinite(cam_errs)]

        if len(valid_errs) > 0:
            stats = f"Mean={np.mean(valid_errs):.4f} px, Max={np.max(valid_errs):.4f} px"
        else:
            stats = "No detections"

        print(f"  {cam.name:<15}: {stats}")

    print(f"Global MRE: {metrics_dict['mre']:.4f} px")
    print(f"Global STD: {metrics_dict['std']:.4f} px")


    if np.all(np.isnan(per_point_mean_err)):
        worst_indices = None
        worst_point_idx = None
    else:
        worst_indices = np.unravel_index(np.nanargmax(per_point_mean_err), per_point_mean_err.shape)
        worst_point_idx = int(worst_indices[1])
        print(f"Worst 3D point: frame {worst_indices[0]}, point {worst_point_idx} (Error: {per_point_mean_err[worst_indices]:.4f} px)")

    # Select frame
    if FRAME is None:
        if METHOD == 'worst_point' and worst_indices is not None:
            frame_idx = int(worst_indices[0])
            print(f'Selected frame {frame_idx} because it contains the worst point.')
        elif METHOD == 'worst_frame':
            frame_idx = int(np.argmin(np.nansum(metrics_dict['mre_per_view'], axis=0)))
            print(f'Selected frame {frame_idx} because it is the worst one.')
        else:
            # Auto-select frame with most detections across all cameras
            detections_per_frame = np.sum(visibility, axis=(0, 2))
            frame_idx = np.argmax(detections_per_frame)
            print(f'Selected frame {frame_idx} because it contains most observations.')
    else:
        frame_idx = FRAME

    points3d_frame = points3d[frame_idx, :, :]
    points2d_frame = observed_points_ba[:, frame_idx, :, :]
    vis_mask_frame = visibility[:, frame_idx, :]
    per_obs_error_frame = per_obs_error[:,frame_idx, :]

    # 3D scene plot for one frame
    visualise_calibration_scene(
        rig=rig,
        points3d=points3d_frame,
        points2d=points2d_frame,
        visibility_mask=vis_mask_frame,
        trust_volume=volume,
        point_errors=per_obs_error_frame,
        worst_point_idx=worst_point_idx,
        frustum_scale=0.5,
        title=f"3D Scene (Frame {frame_idx})"
    )
    plt.show()

    # Correlation dashboard
    plot_metric_correlations(metrics_dict)

    # Spatial analysis of parallax
    if parallax is not None:
        plot_spatial_metric(
            points3d=points3d,
            metric_values=parallax,
            metric_name='Parallax score (higher is better)',
            cmap='RdYlGn',
            vmin=0.0,
            vmax=1.0
        )

    # Spatial analysis of error
    plot_spatial_metric(
        points3d=points3d,
        metric_values=per_point_mean_err,  # mean error per point (1D) because we are plotting 1 dot per 3D point
        metric_name='Reprojection error (px)',
        cmap='turbo',
        vmax=5.0  # clip extreme outliers for better contrast
    )

from lucida.visualisation import plot_parameter_correlations

# Pass a single camera model (since intrinsics are usually per-camera)
plot_parameter_correlations(rig[0])