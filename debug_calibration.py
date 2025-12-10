import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import rtoml

from lucida.core.rig import CameraRig
from lucida.visualisation import visualise_calibration_scene
from lucida.geometry import reprojection_errors


##

FOLDER = 'Desktop/3d_ant_data/240905-1616/calibration'
FRAME = None


##

if __name__ == "__main__":

    folder_path = Path().home() / FOLDER
    param_file = folder_path / 'parameters.toml'
    vol_path = folder_path / 'volume.toml'  # TODO: this should be included in the rig's metadata

    if not folder_path.is_dir():
        print(f"Folder not found: {folder_path}")
        sys.exit(1)

    if not param_file.exists():
        print(f"Error: {param_file} does not exist.")
        sys.exit(1)

    rig = CameraRig.load(param_file)
    print(f"Loaded rig with {len(rig)} cameras: {[c.name for c in rig]}")

    volume = None
    if vol_path.exists():
        volume = rtoml.load(vol_path)
        print("Loaded Volume of Trust.")

    # Check for debug point data
    pts_path = folder_path / 'points2d_stacked.npz'
    vis_path = folder_path / 'visibility_masks_stacked.npz'
    has_points = pts_path.exists() and vis_path.exists()

    if not has_points:
        print("No debug points found (points2d_stacked.npz). Plotting cameras only.")
        visualise_calibration_scene(
            rig=rig,
            trust_volume=volume,
            orientation='upright'
        )
        plt.title(f"Calibration Setup: {folder_path.name}")
        plt.show()
        sys.exit(0)

    # Process Scene with points
    print("Debug points found. Calculating scene...")

    # Load arrays: (C, Frames, N, 2)
    points2d_stacked = np.load(pts_path)['arr_0']
    visibility_masks_stacked = np.load(vis_path)['arr_0']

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

    # Clean up plot data (replace invisible with NaN)
    points2d_frame[~vis_mask_frame] = np.nan

    points3d = rig.triangulate(
        points2d_frame,
        weights=vis_mask_frame
    )

    error_dict = rig.reprojection_errors(
        points2d=points2d_frame,
        points3d=points3d,
        visibility_mask=vis_mask_frame,
        per_point=True
    )

    # Extract stats
    per_point_dists = error_dict['mre_per_point']  # (C, N)

    # Print stats
    print(f"\nReprojection errors (Frame {frame_idx})")
    for i, cam in enumerate(rig):
        cam_errs = per_point_dists[i, :]
        valid_errs = cam_errs[~np.isnan(cam_errs)]

        if len(valid_errs) > 0:
            stats = f"Mean={np.mean(valid_errs):.4f} px, Max={np.max(valid_errs):.4f} px"
        else:
            stats = "No detections"

        print(f"  {cam.name:<15}: {stats}")

    # Find worst point for highlighting
    max_err_per_point = np.nanmax(per_point_dists, axis=0)
    if np.all(np.isnan(max_err_per_point)):
        worst_idx = None
    else:
        worst_idx = np.nanargmax(max_err_per_point)
        print(f"Worst 3D point index: {worst_idx} (Error: {max_err_per_point[worst_idx]:.4f} px)")

    visualise_calibration_scene(
        rig=rig,
        points3d=points3d,
        points2d=points2d_frame,
        visibility_mask=vis_mask_frame,
        trust_volume=volume,
        point_errors=per_point_dists,
        worst_point_idx=worst_idx,
        frustum_scale=0.5,
        orientation='upright'
    )

    plt.suptitle(f"Calibration Scene (Frame {frame_idx})")
    plt.show()