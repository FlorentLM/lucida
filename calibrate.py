import argparse
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
import cv2
import numpy as np

from lucida import Intrinsics, Extrinsics, CameraModel, CameraRig
from lucida.calibration import MonocularCalibrationTool, MultiviewCalibrationTool, CharucoBoard, CharucoDetector
from lucida.utils import convert_legacy_calibration

# ──────────────────────────────────────────────────── Config ──────────────────────────────────────────────────────────

DEFAULT_BOARD = CharucoBoard(rows=6, cols=5, square_length=1.5, marker_size=4)
DEFAULT_DIST_MODEL = 'standard'

# Default specs (Basler acA1440-220um with Sony IMX273 sensor), Basler C23-5028-5M f50 mm lenses, 10 mm extension ring
DEFAULT_INTRINSICS = Intrinsics.from_specs(
    image_size=(1440, 1080),
    focal=62.5,     # 50 mm lens + 10 mm ring + 2.5 mm focus breathing
    pixel_pitch=3.45,
    distortion_model='simple'
)

PARAMETERS_FILE = "parameters.toml"

# ────────────────────────────────────────────────── Helpers ───────────────────────────────────────────────────────────


def get_video_files(folder: Path) -> Tuple[List[Path], List[str], Path]:

    if folder.name != "calibration" and (folder / "calibration").is_dir():
        out_dir = folder / "calibration"
    else:
        out_dir = folder

    # Ensure output dir exists
    out_dir.mkdir(exist_ok=True, parents=True)

    video_paths = sorted(folder.glob("*.mp4"))
    if not video_paths:
        # Fallback: check inside the calibration folder if user pointed to root
        video_paths = sorted(out_dir.glob("*.mp4"))

    if not video_paths:
        raise FileNotFoundError(f"No .mp4 files found in {folder} or {out_dir}")

    # cam_names = []
    # for vp in video_paths:
    #     parts = vp.stem.split("_")
    #     if len(parts) >= 2:
    #         # assume camera name is the second to last part
    #         cam_names.append(parts[-2])
    #     else:
    #         cam_names.append(vp.stem)

    cam_names = ['avocado', 'coconut', 'banana', 'strawberry', 'blueberry']  # TODO: proper matching

    return video_paths, cam_names, out_dir


def open_cameras(video_paths: List[Path]) -> List[cv2.VideoCapture]:
    return [cv2.VideoCapture(str(vp)) for vp in video_paths]


def print_report(errors: Dict[str, float], title: str = "Report"):
    print(f"\n─── {title} ───")
    for name, err in errors.items():
        err_str = f"{err:.4f}" if np.isfinite(err) else "Inf"
        print(f"  {name:<15} : {err_str} px RMSE")
    print("────────────────────────────────")


def print_intrinsics_details(cameras: Union[CameraRig, List[CameraModel]]):
    print("\n─── Intrinsics ───")
    for cam in cameras:

        K = cam.K
        D = cam.D
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # Flatten and format distortion coeffs
        d_str = ", ".join([f"{x:.3f}" for x in D.flatten()])

        print(f"[{cam.name}]")
        if np.isclose(fx, fy, rtol=0.01):
            print(f"  Focal:   f={fx:.2f}")
        else:
            print(f"  Focal:   fx={fx:.2f}, fy={fy:.2f}")
        print(f"  Center:  cx={cx:.2f} px, cy={cy:.2f}")
        print(f"  Dist:    [{d_str}] ({cam.distortion_model})")
    print("───────────────────────────")


def confirm_save(prompt: str = "Save these parameters to disk?") -> bool:
    """Interactively ask user to confirm action."""
    while True:
        choice = input(f"\n{prompt} [y/N]: ").strip().lower()
        if choice in ['y', 'yes']:
            return True
        if choice in ['n', 'no', '']:
            return False


# ──────────────────────────────────────────────── Intrinsics ──────────────────────────────────────────────────────────

def run_intrinsics(folder: Path,
                   step: int = 1,
                   min_coverage: float = 75.0,
                   min_samples: int = 30,
                   stabilize_frames: int = 500) -> bool:

    print(f"[INTRINSICS] Starting calibration in: {folder}")

    video_paths, cam_names, work_dir = get_video_files(folder)
    caps = open_cameras(video_paths)
    C = len(caps)

    cameras = []
    for name in cam_names:
        # We copy the intrinsics so they start identical but diverge during calibration
        cam = CameraModel(
            intrinsics=DEFAULT_INTRINSICS.copy(),
            extrinsics=Extrinsics(),  # Identity extrinsics for fresh intrinsics run
            name=name
        )
        # Use simple model for online estimation stability
        cam.distortion_model = 'simple'
        cameras.append(cam)

    tools = [
        MonocularCalibrationTool(
            camera=cam,
            calibration_board=DEFAULT_BOARD,
            min_samples=min_samples,
            max_samples=min_samples * 2
        ) for cam in cameras
    ]

    detector = CharucoDetector(DEFAULT_BOARD)

    # State tracking
    refining = [False] * C
    best_errors = [np.inf] * C
    frames_no_imp = [0] * C
    frame_idx = 0

    try:
        while True:
            # Read Frames
            frames = []
            for cap in caps:
                ret, fr = cap.read()
                frames.append(fr if ret else None)

            if any(f is None for f in frames):
                print("\n[Video End] Reached end of stream.")
                break

            # Skip redundant frames if requested
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            system_stable = True
            any_refining = False

            for i, m in enumerate(tools):

                detection = detector.detect(
                    frame=frames[i],
                    K=cameras[i].K,
                    D=cameras[i].D,
                    refine_markers=True,
                    refine_points=True
                )

                if detection.valid:
                    registered = m.register_detection(
                        points2d=detection.image_points,
                        min_area=0.1
                    )

                    if registered:

                        # State machine
                        if not refining[i]:
                            system_stable = False
                            if m.current_coverage >= min_coverage and m.sample_count >= min_samples:
                                refining[i] = True
                                print(f"\n[Cam {cameras[i].name}] Target coverage reached.")
                        else:
                            any_refining = True
                            frames_no_imp[i] += step

                            if (frame_idx // step) % 25 == 0:
                                # Attempt calibration
                                m.compute_intrinsics(keep_samples=True, fix_aspect_ratio=True)
                                curr_err = np.nanmean(m.intrinsics_rmse_per_view)

                                if curr_err < best_errors[i]:
                                    frames_no_imp[i] = 0
                                    best_errors[i] = curr_err
                                else:
                                    # if individual cam hasn't improved in X frames it contributes to stability
                                    if frames_no_imp[i] < stabilize_frames:
                                        system_stable = False
                    else:
                        # Board seen, but no new info (held still)
                        if refining[i]:
                            frames_no_imp[i] += step

            if system_stable and any_refining:
                # don't exit if some cameras are lagging significantly in collection unless video is ending
                print(f"[Stable] No improvement for {stabilize_frames} frames.")
                break

            # Print status line
            if frame_idx > 0 and (frame_idx // step) % 10 == 0:
                stats = []
                for i in range(C):
                    state = "Refining" if refining[i] else "Collecting"
                    err_s = f"{best_errors[i]:.3f}" if best_errors[i] != np.inf else "-"
                    cov_s = f"{tools[i].current_coverage:.0f}%"
                    stats.append(f"{cameras[i].name}: {state} ({cov_s}, {err_s} px)")
                print(f"\rFrame {frame_idx} | " + " | ".join(stats), end="")

            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[Interrupt] User stopped processing.")
    finally:
        for c in caps: c.release()

    # Final polish
    print("\n\nFinalizing Intrinsics")
    results = {}

    for i, m in enumerate(tools):
        name = cameras[i].name
        if m.sample_count > min_samples:
            print(f"  Optimizing '{name}'...")

            # Switch to standard model for final solve
            m.camera.distortion_model = 'standard'
            m.compute_intrinsics(keep_samples=False, fix_aspect_ratio=False)
            results[name] = np.nanmean(m.intrinsics_rmse_per_view)
        else:
            results[name] = np.inf
            print(f"  Skipping '{name}': Not enough samples.")

    print_report(results, "Final Intrinsic RMSE")
    print_intrinsics_details(cameras)

    if confirm_save(f"Overwrite {PARAMETERS_FILE} with new intrinsics?"):
        final_rig = CameraRig(cameras=cameras)

        save_path = work_dir / PARAMETERS_FILE

        final_rig.save(save_path)
        print(f"Saved parameters to {save_path}")

        return True

    return False


# ──────────────────────────────────────────────── Extrinsics ──────────────────────────────────────────────────────────

def run_extrinsics(folder: Path,
                   step: int = 1,
                   origin_cam: str = "",
                   min_coverage: float = 60.0,
                   min_samples: int = 100,
                   save_debug_points: bool = False) -> bool:

    print(f"[EXTRINSICS] Starting calibration in: {folder}")
    video_paths, cam_names, work_dir = get_video_files(folder)

    # Load parameters
    param_path = work_dir / PARAMETERS_FILE

    # Legacy check
    if param_path.is_file():
        convert_legacy_calibration(param_path, backup=True) # does nothing if already correct formar

    source_rig: Optional[CameraRig] = None
    if param_path.is_file():
        try:
            source_rig = CameraRig.load(param_path)
            print(f"[Loader] Loaded {param_path.name}")
        except Exception as e:
            print(f"[Loader] Error loading {param_path.name}: {e}")

    # Check if we have prior extrinsics to refine
    has_priors = False
    # TODO: Use this

    # Check rig
    if source_rig is not None:
        if len(source_rig) != len(video_paths):
            print(
                f"[Error] Number of cameras in loaded rig ({len(source_rig)}) does not match videos ({len(video_paths)})")
            return False

        rig = source_rig

        for cam in rig:
            if not np.allclose(cam.T, np.eye(4)):
                has_priors = True
    else:
        cameras = []

        for name in cam_names:
            # Check for individual override file
            override_path = work_dir / f"{name}.toml"
            if override_path.exists():
                try:
                    cam = CameraModel.load(override_path)
                    print(f"[Loader] {name}: Loaded override from file")
                    cameras.append(cam)
                    # If we load a full camera model, it might have extrinsics
                    if not np.allclose(cam.T, np.eye(4)):
                        has_priors = True
                    continue
                except Exception:
                    pass
            else:
                # Default
                print(f"[Loader] {name}: Using defaults")
                cameras.append(CameraModel(intrinsics=DEFAULT_INTRINSICS.copy(), extrinsics=Extrinsics(), name=name))

        rig = CameraRig(cameras)

    # Setup tools
    rig.distortion_model = DEFAULT_DIST_MODEL

    # Determine origin
    if not origin_cam:
        if 'origin_camera' in rig.metadata:
            origin_cam = rig.metadata['origin_camera']
            print(f"Using origin from metadata: {origin_cam}")
        else:
            origin_cam = cam_names[0]
            print(f"Origin not specified. Defaulting to: {origin_cam}")

    detector = CharucoDetector(DEFAULT_BOARD)

    mv_tool = MultiviewCalibrationTool(
        rig=rig,
        calibration_board=DEFAULT_BOARD,
        origin_cam=origin_cam,
        min_samples=min_samples,
    )

    # Collection Loop
    caps = open_cameras(video_paths)
    frame_idx = 0

    try:
        while True:
            frames = []
            for cap in caps:
                ret, fr = cap.read()
                frames.append(fr if ret else None)

            if any(f is None for f in frames):
                break

            if frame_idx % step != 0:
                frame_idx += 1
                continue

            for cam_idx, frame in enumerate(frames):
                if frame is not None:

                    detection = detector.detect(
                        frame=frame,
                        K=rig[cam_idx].K,
                        D=rig[cam_idx].D,
                        refine_markers=True,
                        refine_points=True
                    )

                    if detection.valid:

                        registered = mv_tool.register_detection(
                            cam_idx=cam_idx,
                            frame_idx=frame_idx,
                            points2d=detection.image_points,
                            min_area=0.1
                        )

            cov = mv_tool.current_coverage

            # We assume coverage is good if all cameras meet the threshold
            all_covered = all(c >= min_coverage for c in cov)

            if all_covered and mv_tool.sample_count >= min_samples:
                print("[Ready] Sufficient coverage and BA samples collected.")
                break

            # Status
            if frame_idx > 0 and (frame_idx // step) % 10 == 0:
                cov_str = ", ".join([f"{c:.0f}%".rjust(4) for c in cov])
                print(f"\rFrame {frame_idx} | BA Samples: {mv_tool.sample_count} | Coverage: [{cov_str}]", end="")

            frame_idx += 1

    except KeyboardInterrupt:
        print("[Interrupt] Stopping collection.")
    finally:
        for c in caps:
            c.release()

    if mv_tool.sample_count < 10:
        print("[Error] Not enough common samples found for Bundle Adjustment.")
        return False

    # Refinement
    print("\nRunning Bundle Adjustment...")

    success = mv_tool.refine()

    if not success:
        print("Bundle Adjustment failed.")
        return False

    print("\nCalibration refinement complete.")

    # Print results
    print("\n─── Extrinsics (world-to-camera) ───")
    for cam in rig:
        pos = cam.extrinsics.position
        print(f"[{cam.name}] Pos: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]")

    print_intrinsics_details(rig)

    if confirm_save(f"Update {PARAMETERS_FILE} with refined parameters?"):

        save_path = work_dir / PARAMETERS_FILE
        rig.save(save_path)
        print(f"Saved parameters to {save_path}")

        if save_debug_points:
            points_save_path = work_dir / 'ba_points.npz'
            ba_points2d, ba_points2d_visibility = mv_tool.observed_points
            np.savez(points_save_path, ba_points2d=ba_points2d, ba_points2d_visibility=ba_points2d_visibility)

        return True

    return False


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Calibration Tool")
    parser.add_argument("folder", type=str, help="Path to folder containing video files")
    parser.add_argument("--mode", choices=["intrinsics", "extrinsics", "both"],
                        default="both", help="Calibration mode.")

    # Tuning params
    parser.add_argument("--step", type=int, default=1, help="Process every n-th frame.")
    parser.add_argument("--origin", type=str, default="", help="Name of camera to be world origin.")

    # Thresholds
    parser.add_argument("--coverage", type=float, default=70.0, help="Min coverage %")
    parser.add_argument("--samples", type=int, default=30, help="Min samples")

    parser.add_argument("--coverage_intrinsics", type=float, required=False, default=None,
                        help="Min coverage % (intrinsics only)")
    parser.add_argument("--coverage_extrinsics", type=float, required=False, default=None,
                        help="Min coverage % (extrinsics only)")
    parser.add_argument("--samples_intrinsics", type=int, required=False, default=None,
                        help="Min samples (intrinsics only)")
    parser.add_argument("--samples_extrinsics", type=int, required=False, default=None,
                        help="Min samples (extrinsics only)")

    # Debug
    parser.add_argument("--save_observed", action='store_true', help="Save observed points to disk.")

    args = parser.parse_args()

    target_folder = Path(args.folder)
    if not target_folder.exists():
        print(f"Error: Folder {target_folder} does not exist.")
        sys.exit(1)

    if args.mode in ["intrinsics", "both"]:
        success = run_intrinsics(
            target_folder,
            step=args.step,
            min_coverage=args.coverage_intrinsics if args.coverage_intrinsics else args.coverage,
            min_samples=args.samples_intrinsics if args.samples_intrinsics else args.samples
        )
        if not success and args.mode == "both":
            print("Intrinsics failed or were not saved. Aborting Extrinsics.")
            sys.exit(0)

    if args.mode in ["extrinsics", "both"]:
        run_extrinsics(
            target_folder,
            step=args.step,
            origin_cam=args.origin,
            min_coverage=args.coverage_extrinsics if args.coverage_extrinsics else args.coverage,
            min_samples=args.samples_extrinsics if args.samples_extrinsics else args.samples,
            save_debug_points=args.save_observed
        )