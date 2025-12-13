import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from lucida.core.rig import CameraRig
from lucida.visualisation import visualise_calibration_scene, plot_spatial_metric, plot_metric_correlations

##

FOLDER = 'Desktop/3d_ant_data/240905-1616/calibration'
FRAME = None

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
            orientation='upright',
            title=f"Calibration Setup: {folder_path.name}"
        )
        plt.show()
        sys.exit(0)

    # Process Scene with points
    print("Debug points found. Calculating scene...")
    loaded = np.load(pts_path)
    points2d_stacked = loaded['ba_points2d']
    visibility_masks_stacked = loaded['ba_points2d_visibility']

    # Select frame
    frame_idx = FRAME
    if frame_idx is None:
        # Auto-select frame with most detections across all cameras
        detections_per_frame = np.sum(visibility_masks_stacked, axis=(0, 2))
        frame_idx = np.argmax(detections_per_frame)
        count = detections_per_frame[frame_idx]
        print(f"Auto-selected frame {frame_idx} (Total {int(count)} detections)")

    # Slice data for specific frame: (C, N, 2)
    points2d_frame = points2d_stacked[:, frame_idx, :, :]
    vis_mask_frame = visibility_masks_stacked[:, frame_idx, :]
    points2d_frame[~vis_mask_frame] = np.nan

    points3d = rig.triangulate(
        points2d_frame,
        weights=vis_mask_frame
    )

    metrics_dict = rig.reprojection_metrics(
        points2d=points2d_frame,
        points3d=points3d,
        visibility_mask=vis_mask_frame,
        per_point=True,
        include_residuals=True
    )

    per_point_mean_err = metrics_dict['mre_per_point'] # (N,)
    residuals = metrics_dict['residuals']  # (C, N, 2)
    per_obs_error = np.linalg.norm(residuals, axis=-1)  # (C, N)

    parallax = metrics_dict.get('parallax_score', None)

    # Print stats
    print(f"\nReprojection errors (Frame {frame_idx})")
    for i, cam in enumerate(rig):
        cam_errs = per_obs_error[i, :]

        # Filter out invalid points (residuals for invalid points are 0.0, but mask handles it)
        # Note: We use the visibility mask to select only valid observations
        valid_errs = cam_errs[vis_mask_frame[i, :]]

        if len(valid_errs) > 0:
            stats = f"Mean={np.mean(valid_errs):.4f} px, Max={np.max(valid_errs):.4f} px"
        else:
            stats = "No detections"

        print(f"  {cam.name:<15}: {stats}")

    print(f"Global MRE: {metrics_dict['mre']:.4f} px")
    print(f"Global STD: {metrics_dict['std']:.4f} px")

    # Find worst point for highlighting (using the per-point average)
    if np.all(np.isnan(per_point_mean_err)):
        worst_idx = None
    else:
        worst_idx = np.nanargmax(per_point_mean_err)
        print(f"Worst 3D point index: {worst_idx} (Error: {per_point_mean_err[worst_idx]:.4f} px)")

    # 3D Scene Plot
    visualise_calibration_scene(
        rig=rig,
        points3d=points3d,
        points2d=points2d_frame,
        visibility_mask=vis_mask_frame,
        trust_volume=volume,
        point_errors=per_obs_error,  # per-obs errors (C, N) to color rays individually per camera
        worst_point_idx=worst_idx,
        frustum_scale=0.5,
        orientation='upright',
        title=f"3D Scene (Frame {frame_idx})"
    )

    # Correlation dashboard
    print("Plotting correlations...")
    plot_metric_correlations(metrics_dict)

    # Spatial analysis of parallax
    if parallax is not None:
        print("Plotting spatial parallax analysis...")
        plot_spatial_metric(
            points3d=points3d,
            metric_values=parallax,
            metric_name='Parallax score (higher is better)',
            cmap='RdYlGn',
            vmin=0.0,
            vmax=1.0
        )

    # Spatial analysis of error
    print("Plotting spatial error analysis...")
    plot_spatial_metric(
        points3d=points3d,
        metric_values=per_point_mean_err,  # mean error per point (1D) because we are plotting 1 dot per 3D point
        metric_name='Reprojection error (px)',
        cmap='turbo',
        vmax=5.0  # clip extreme outliers for better contrast
    )

    plt.show()