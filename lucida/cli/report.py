"""CLI: plot diagnostics for a calibrated camera rig."""
import argparse
import sys
from pathlib import Path

import numpy as np

from lucida import CameraRig
from lucida.calibration import diagnostics, offline
from lucida.cli import ensure_printable_output


def main():

    parser = argparse.ArgumentParser(description="Plot diagnostics for a calibrated camera rig.")
    parser.add_argument("folder", help="Folder containing camera_rig.toml (and optionally detections.npz)")
    parser.add_argument("--frame", type=int, default=None, help="Frame index to inspect")
    parser.add_argument("--select", choices=["", "worst_point", "worst_frame"], default="",
                         help="How to auto-pick a frame when --frame is not given")

    parser.add_argument("--flip", choices=["x", "y", "z", "xy", "xz", "yz", "xyz"], default="",
                         help="Axes of the 3D scene to flip")

    args = parser.parse_args()
    ensure_printable_output()

    folder = Path(args.folder)
    if not folder.exists():
        print(f'[ERROR] {folder} not found.')
        sys.exit(1)

    work_dir, rig_file = offline.resolve_work_dir(folder)
    points_file = work_dir / 'detections.npz'

    if not rig_file.exists():
        print(f'[ERROR] {rig_file} not found.')
        sys.exit(1)

    rig = CameraRig.load(rig_file)
    print(f'Loaded rig with {len(rig)} cameras: {[c.name for c in rig]}')

    points2d = np.load(points_file)['arr_0'] if points_file.exists() else None
    if points2d is None:
        print(f'No detections found ({points_file.name}). Reporting on the cameras only.')

    diagnostics.report(rig, points2d=points2d, frame=args.frame, select=args.select, flip=args.flip)


if __name__ == '__main__':
    main()
