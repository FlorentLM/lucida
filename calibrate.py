import argparse
import sys
import numpy as np
from pathlib import Path

from lucida import Intrinsics
from lucida.calibration import CharucoBoard
from lucida.utils import format_error_report, format_intrinsics_report, format_extrinsics_report
from lucida.utils.script_utils import run_intrinsics_pipeline, run_extrinsics_pipeline


##

# Example default board: a tiny 9.0 x 7.5 mm Charuco board with 1.5 mm markers
DEFAULT_BOARD = CharucoBoard(rows=6, cols=5, square_length=1.5, marker_size=4)

# Example default specs:
# Basler acA1440-220um cameras (Sony IMX273 sensor)
# Basler C23-5028-5M f50 mm lenses
# 10 mm extension rings
DEFAULT_INTRINSICS = Intrinsics.from_specs(
    image_size=(1440, 1080),    # Basler acA1440-220um is 1440 x 1080
    focal=62.5,                 # 50 + 10 + ~2.5 mm focus breathing
    pixel_pitch=3.45,           # Sony IMX273 sensor has 3.45 μm pixels
    distortion_model='simple'   # C23-5028-5M is pretty linear, 'simple' or even 'none' would probably be fine
)

RIG_FILE_NAME = "camera_rig.toml"

UNITS = 'millimetres'

DEBUG = False
##

DEBUG_FOLDER = Path().home() / "Desktop/3d_ant_data/240905-1616"
DEBUG_MODE = 'extrinsics'
DEBUG_STEP = 5
DEBUG_ANCHOR = None
DEBUG_SAMPLES = 35
DEBUG_COVERAGE = 20
DEBUG_SAVE_OBSERVED = True

##

def confirm_action(prompt: str) -> bool:
    choice = input(f"\n{prompt} [y/N]: ").strip().lower()
    return choice in ['y', 'yes']

def main():

    parser = argparse.ArgumentParser(description="Lucida Unified Calibration CLI")

    parser.add_argument("folder", type=str, help="Path to folder containing calibration videos")
    parser.add_argument("--mode", choices=["intrinsics", "extrinsics", "both"], default="both")
    parser.add_argument("--step", type=int, default=1, help="Process every n-th frame")
    parser.add_argument("--anchor", type=str, default=None,
                        help="Name of camera to use as anchor during online phase")
    parser.add_argument("--samples", type=int, default=30, help="Min samples for intrinsics")
    parser.add_argument("--coverage", type=float, default=70.0, help="Min coverage percentage")
    parser.add_argument("--save_observed", action='store_true', help="Save observed points to disk.")
    parser.add_argument("--yes", action='store_true', help="Save without asking (overwrites).")

    args = parser.parse_args()

    if DEBUG:
        folder = DEBUG_FOLDER
        mode = DEBUG_MODE
        step = DEBUG_STEP
        anchor = DEBUG_ANCHOR
        samples = DEBUG_SAMPLES
        coverage = DEBUG_COVERAGE
        save_observed = DEBUG_SAVE_OBSERVED
    else:
        folder = args.folder
        mode = args.mode
        step = args.step
        anchor = args.anchor
        samples = args.samples
        coverage = args.coverage
        save_observed = args.save_observed

    target_folder = Path(folder)
    if not target_folder.exists():
        print(f"[ERROR]: Folder {target_folder} not found.")
        sys.exit(1)

    # Intrinsics mode
    if mode in ["intrinsics", "both"]:
        print(f"[INFO] Starting Intrinsics calibration...")
        success, rig, work_dir = run_intrinsics_pipeline(
            path=target_folder,
            board=DEFAULT_BOARD,
            initial_intrinsics=DEFAULT_INTRINSICS,
            step=step,
            min_samples=samples,
            min_coverage=coverage
        )

        if success:
            results = {
                c.name: float(np.mean(c.intrinsics.stats['rms_per_view'])) if c.intrinsics.is_set else np.inf
                for c in rig
            }

            print(format_error_report(results, "Monocular RMS results"))
            print(format_intrinsics_report(rig))

            if args.yes:
                rig.save(work_dir / RIG_FILE_NAME)
                print(f"[INFO] Rig saved to {work_dir / RIG_FILE_NAME}")

            elif confirm_action(f"Save results to {RIG_FILE_NAME}?"):
                rig.save(work_dir / RIG_FILE_NAME)
                print(f"[INFO] Rig saved to {work_dir / RIG_FILE_NAME}")

            elif mode == "both":
                print("[INFO] Intrinsics not saved. Aborting Extrinsics.")
                return
        else:
            print("[INFO] Intrinsics computation failed. Aborting Extrinsics.")
            return

    # Extrinsics mode
    if mode in ["extrinsics", "both"]:
        print(f"[INFO] Starting Extrinsics calibration...")

        success, rig, work_dir, observed_points = run_extrinsics_pipeline(
            path=target_folder,
            board=DEFAULT_BOARD,
            initial_intrinsics=DEFAULT_INTRINSICS,
            anchor=anchor,
            step=step,
            min_samples=samples,
            min_coverage=coverage
        )

        if success:
            print("[INFO] Bundle adjustment complete.")
            print(format_intrinsics_report(rig))
            print(format_extrinsics_report(rig))

            if args.yes:
                rig.metadata['units'] = UNITS
                rig.save(work_dir / RIG_FILE_NAME)
                print("[INFO] Rig file updated.")

                if save_observed:
                    np.savez(work_dir / 'detections.npz', observed_points)

            elif confirm_action("Update rig file with optimized extrinsics?"):
                rig.metadata['units'] = UNITS
                rig.save(work_dir / RIG_FILE_NAME)
                print("[INFO] Rig file updated.")

                if save_observed:
                    np.savez(work_dir / 'detections.npz', observed_points)
        else:
            print("[INFO] Bundle Adjustment failed to converge.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)