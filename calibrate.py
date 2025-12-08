import argparse
import sys
from pathlib import Path
from typing import List, Tuple, Dict

import cv2
import numpy as np
import toml

from lucida.core.model import CameraModel
from lucida.core.rig import CameraRig
from lucida.core.intrinsics import Intrinsics
from lucida.core.extrinsics import Extrinsics

from lucida.calibration.monocular import MonocularCalibrationTool
from lucida.calibration.multiview import MultiviewCalibrationTool
from lucida.calibration.utils import CharucoBoard
from mokap.utils.datatypes import DetectionPayload

# ──────────────────────────────────────────────────── Config ──────────────────────────────────────────────────────────

DEFAULT_BOARD = CharucoBoard(rows=6, cols=5, square_length=1.5, marker_size=4)
DEFAULT_DIST_MODEL = 'simple'  # or even none? Basler lenses are pretty linear


# TODO: get rid of this once debug done
def load_old_intrinsics(work_dir: Path, cam_name: str) -> Tuple[np.ndarray, np.ndarray]:
    toml_path = work_dir / f"parameters.toml"
    if toml_path.exists():
        data = toml.load(toml_path)[cam_name]
        if "camera_matrix" in data and "dist_coeffs" in data:
            K = np.array(data["camera_matrix"], dtype=np.float64)
            D = np.array(data["dist_coeffs"], dtype=np.float64).flatten()
            return K, D
    raise FileNotFoundError(f"No old-format intrinsics found for {cam_name}")


# Default specs (Basler acA1440-220um with Sony IMX273 sensor), Basler C23-5028-5M f50 mm lenses, 10 mm extension rings
DEFAULT_INTRINSICS = Intrinsics.from_specs(
    image_size=(1440, 1080),
    focal=65.0,
    pixel_pitch=3.45,
    distortion_model=DEFAULT_DIST_MODEL
)


# ────────────────────────────────────────────────── Helpers ───────────────────────────────────────────────────────────


def get_video_files(folder: Path) -> Tuple[List[Path], List[str], Path]:
    """Scans folder for mp4s and returns paths, camera names, and the calibration output dir."""
    # Handle both raw folder or a 'calibration' subfolder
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

    cam_names = []
    for vp in video_paths:
        parts = vp.stem.split("_")
        if len(parts) >= 2:
            cam_names.append(parts[-2])
        else:
            cam_names.append(vp.stem)

    cam_names = ['avocado', 'coconut', 'banana', 'strawberry', 'blueberry']  # TODO: proper matching

    return video_paths, cam_names, out_dir


def open_cameras(video_paths: List[Path]) -> List[cv2.VideoCapture]:
    """Opens video captures."""
    return [cv2.VideoCapture(str(vp)) for vp in video_paths]


def print_report(errors: Dict[str, float], title: str = "Report"):
    """Pretty prints a dictionary of errors."""
    print(f"\n─── {title} ───")
    for name, err in errors.items():
        err_str = f"{err:.4f}" if np.isfinite(err) else "Inf"
        print(f"  {name:<15} : {err_str} px RMSE")
    print("────────────────────────────────")


def print_intrinsics_details(names: List[str], tools: List[MonocularCalibrationTool]):
    """Prints detailed intrinsic parameters."""
    print("\n─── Intrinsics ───")
    for name, tool in zip(names, tools):
        # We access the camera model inside the tool
        cam = tool.camera

        K = cam.K
        D = cam.D
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # Flatten and format distortion coeffs
        d_str = ", ".join([f"{x:.3f}" for x in D.flatten()])

        print(f"[{name}]")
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
    """
    Runs the monocular intrinsic calibration loop.
    """
    print(f"[INTRINSICS] Starting calibration in: {folder}")

    video_paths, cam_names, work_dir = get_video_files(folder)
    caps = open_cameras(video_paths)
    C = len(caps)

    cameras = []
    for name in cam_names:
        # We copy the intrinsics so they start identical but diverge during calibration
        cam = CameraModel(
            intrinsics=DEFAULT_INTRINSICS.copy(),
            extrinsics=Extrinsics(),
            name=name
        )
        cameras.append(cam)

        # probably safer to use the simple model during online estimation
        cam.distortion_model = DEFAULT_DIST_MODEL

    tools = [
        MonocularCalibrationTool(
            camera=cam,
            calibration_board=DEFAULT_BOARD,
            min_samples=min_samples,
            max_samples=min_samples * 2,
            distortion_model=DEFAULT_DIST_MODEL
        ) for cam in cameras
    ]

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
                # Always detect and try to register novel samples
                m.detect(frames[i])
                m.register_sample(min_area=0.1)

                # State machine
                if not refining[i]:
                    system_stable = False  # not stable if still collecting
                    if m.pct_coverage >= min_coverage and m.sample_count >= min_samples:
                        refining[i] = True
                        print(f"\n[Cam {cameras[i].name}] Target coverage reached. Starting refinement.")
                else:
                    any_refining = True
                    frames_no_imp[i] += step

                    # Attempt re-calibration every 25 processed frames
                    if (frame_idx // step) % 25 == 0:
                        success = m.compute_intrinsics(keep_samples=True, fix_aspect_ratio=True,
                                                       distortion_model=DEFAULT_DIST_MODEL)

                        if success:
                            curr_err = np.nanmean(m.intrinsics_rmse_per_view)

                            if curr_err < best_errors[i]:
                                frames_no_imp[i] = 0
                                best_errors[i] = curr_err
                            else:
                                # if individual cam hasn't improved in X frames it contributes to stability
                                if frames_no_imp[i] < stabilize_frames:
                                    system_stable = False
                        else:
                            system_stable = False

            # Check stability
            # System is stable if everyone who is refining has stopped improving,
            # and everyone is refining (or we decided to stop waiting for laggards?)
            # if all active cameras are stable, we quit.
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
                    cov_s = f"{tools[i].coverage:.0f}%"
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
            # switch to standard model for final high-quality solve
            m.camera.distortion_model = 'standard'
            m.compute_intrinsics(keep_samples=False, fix_aspect_ratio=False)
            results[name] = np.nanmean(m.intrinsics_rmse_per_view)
        else:
            results[name] = np.inf
            print(f"  Skipping '{name}': Not enough samples.")

    print_report(results, "Final Intrinsic RMSE")
    print_intrinsics_details(cam_names, tools)

    if confirm_save("Overwrite intrinsic files in calibration folder?"):
        for cam in cameras:
            # We save individual camera files
            out_path = work_dir / f"{cam.name}.toml"
            cam.save(out_path)
            print(f"Saved {out_path}")
        return True

    return False


# ──────────────────────────────────────────────── Extrinsics ──────────────────────────────────────────────────────────

def run_extrinsics(folder: Path,
                   step: int = 1,
                   origin_cam: str = "",
                   min_coverage: float = 60.0,
                   min_samples: int = 100) -> bool:
    """
    Runs the multi-view extrinsic calibration loop.
    """
    print(f"[EXTRINSICS] Starting calibration in: {folder}")
    video_paths, cam_names, work_dir = get_video_files(folder)

    if not origin_cam:
        origin_cam = cam_names[0]
        print(f"Origin not specified. Defaulting to: {origin_cam}")

    cameras = []

    for name in cam_names:
        path = work_dir / f"{name}.toml"
        if path.exists():
            try:
                # Load CameraModel from TOML
                cam = CameraModel.load(path)
                print(f"Loaded {name}: fx={cam.fx:.1f}, dist={cam.distortion_model}")
                cameras.append(cam)
            except Exception as e:
                print(f"Error loading {path}: {e}")
                print(f"Falling back to default intrinsics for {name}.")
                cam = CameraModel(
                    intrinsics=DEFAULT_INTRINSICS.copy(),
                    extrinsics=Extrinsics(),
                    name=name
                )
                cameras.append(cam)
        else:
            try:
                K, D = load_old_intrinsics(work_dir, name)
                intrinsics = Intrinsics(K=K, D=D, distortion_model=DEFAULT_DIST_MODEL, image_size=(1440, 1080))
                cam = CameraModel(
                    intrinsics=intrinsics,
                    extrinsics=Extrinsics(),
                    name=name
                )
                print(f"Loaded old-format intrinsics for {name}: fx={cam.fx:.1f}")
                cameras.append(cam)
            except FileNotFoundError:
                print(f"Warning: No intrinsics found for {name}. Using default intrinsics.")
                cam = CameraModel(
                    intrinsics=DEFAULT_INTRINSICS.copy(),
                    extrinsics=Extrinsics(),
                    name=name
                )
                cameras.append(cam)

    # Setup tools

    rig = CameraRig(cameras)

    # Monocular tools are still needed for detection and coverage tracking
    mono_tools = [
        MonocularCalibrationTool(
            camera=cam,
            calibration_board=DEFAULT_BOARD
        ) for cam in rig
    ]

    mv_tool = MultiviewCalibrationTool(
        rig=rig,
        calibration_board=DEFAULT_BOARD,
        origin_cam=origin_cam,
        min_samples=min_samples,
        max_samples=min_samples * 2,
        distortion_model=DEFAULT_DIST_MODEL
    )

    caps = open_cameras(video_paths)
    C = len(caps)
    frame_idx = 0

    try:
        while True:
            # Read
            frames = []
            for cap in caps:
                ret, fr = cap.read()
                frames.append(fr if ret else None)

            if any(f is None for f in frames):
                break  # Video ended

            if frame_idx % step != 0:
                frame_idx += 1
                continue

            # Detect
            detections = [None] * C
            for i, img in enumerate(frames):
                mono_tools[i].detect(img)
                if mono_tools[i].has_detection:
                    detections[i] = mono_tools[i].detection

            # Register decision (coverage hunt + buffer fill)
            should_add = False

            # Are all cameras covered enough?
            all_covered = all(m.coverage >= min_coverage for m in mono_tools)

            if not all_covered:
                # Add if it helps a camera that needs coverage
                for i, m in enumerate(mono_tools):
                    if m.coverage < min_coverage and detections[i]:
                        if m.register_sample(min_area=0.1):
                            should_add = True
                            break
            elif mv_tool.sample_count < min_samples:
                # Coverage done, just filling the BA buffer
                should_add = True

            # Add to MultiView tool
            if should_add:
                # Must have at least 2 views for useful extrinsics
                views = sum(1 for d in detections if d is not None)
                if views >= 2:
                    for i, det in enumerate(detections):
                        if det:
                            payload = DetectionPayload(
                                frame_idx=frame_idx,
                                points2D=det[0],
                                pointsIDs=det[1]
                            )
                            mv_tool.register_sample(i, payload)

            # Check termination
            if all_covered and mv_tool.sample_count >= min_samples:
                print("[Ready] Sufficient coverage and BA samples collected.")
                break

            # Status
            if frame_idx > 0 and (frame_idx // step) % 10 == 0:
                cov_str = ", ".join([f"{m.coverage:.0f}%".rjust(4) for m in mono_tools])
                print(f"\rFrame {frame_idx} | BA Samples: {mv_tool.sample_count} | Coverage: [{cov_str}]", end="")

            frame_idx += 1

    except KeyboardInterrupt:
        print("[Interrupt] Stopping collection.")
    finally:
        for c in caps: c.release()

    if mv_tool.sample_count < 10:
        print("[Error] Not enough common samples found for Bundle Adjustment.")
        return False

    # Bundle Adjustment
    print("\nRunning Bundle Adjustment (this may take a moment)...")

    # This updates the Rig in-place
    success = mv_tool.refine()

    if not success:
        print("Bundle Adjustment Failed.")
        return False

    print("\nCalibration Refinement Complete.")

    # Print results
    print("\n─── Extrinsics (World-to-Camera) ───")
    for cam in rig:
        pos = cam.extrinsics.position
        print(f"[{cam.name}] Pos: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]")

    print_intrinsics_details(cam_names, mono_tools)

    if confirm_save("Save Rig (Extrinsics + Refined Intrinsics)?"):

        # Save the full rig
        rig_path = work_dir / "rig.toml"
        rig.save(rig_path)
        print(f"Rig saved to {rig_path}")

        # Also save individual files for backward compat
        for cam in rig:
            cam.save(work_dir / f"{cam.name}.toml")

        vol = mv_tool.volume_of_trust()
        if vol:
            with open(work_dir / 'volume.toml', 'w') as f:
                toml.dump(vol, f)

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
    parser.add_argument("--origin", type=str, default="",
                        help="Name of camera to be world origin (extrinsics only).")

    # Advanced thresholds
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
            min_samples=args.samples_extrinsics if args.samples_extrinsics else args.samples
        )