"""CLI: offline camera calibration from a folder of pre-recorded videos (or images)."""
import argparse
import sys
from pathlib import Path

import numpy as np
from alive_progress import alive_bar

from lucida import Intrinsics
from lucida.calibration import CalibrationTarget, CharucoBoard, ChessBoard, Profile, load_robot_poses, load_timestamps, offline
from lucida.cli import ensure_printable_output
from lucida.utils import (
    format_report, format_intrinsics_report, format_extrinsics_report, format_lens_report, is_images,
    match_images, probe_video, source_name
)

RIG_FILE = 'camera_rig.toml'
DEFAULT_BOARD_FILE = 'board.toml'


def _confirm(prompt: str) -> bool:
    return input(f"\n{prompt} [y/N]: ").strip().lower() in ('y', 'yes')


def _ask_path(prompt: str):
    answer = input(f"\n{prompt} (leave blank to skip): ").strip()
    return answer or None


def _load_board_at(path: Path, label: str):
    """
    Tries to load a board from 'path'.
    """
    if not path.is_file():
        print(f'[WARN] {label} not found: {path}')
        answer = _ask_path('Where is it?')
        if not answer:
            return None, None
        path = Path(answer)
        if not path.is_file():
            print(f"[ERROR] {path} not found either.")
            return None, None
    try:
        return CalibrationTarget.load(path), path
    except Exception as e:
        print(f"[ERROR] Couldn't load board from {path}: {e}")
        return None, None


def _bar_progress(bar):

    def cb(frame_idx, stats):
        if isinstance(stats, list):  # intrinsics: one dict per camera
            text = " | ".join(f"{c['name']}: {c['state']} ({c['coverage']:.0f}%)" for c in stats)
        elif 'views' in stats:  # hand-eye
            text = f"views {stats['views']}"
        else:  # extrinsics: one summary dict
            cov = ", ".join(f"{c:.0f}%" for c in stats['coverage'])
            text = f"samples {stats['samples']}/{stats['min_samples']} | coverage [{cov}]"
            if stats.get('min_shared'):
                text += f" | weakest link {stats['shared']}/{stats['min_shared']}"
        bar.text(f"frame {frame_idx} | {text}")
        bar()
    return cb


def _bootstrap_rig(args, work_dir, rig_file):
    """
    Init a fresh camera_rig.toml file from a folder of videos
    """

    try:
        video_paths = offline.find_videos(work_dir)
    except ValueError as e:
        print(f'[ERROR] {e}.')
        sys.exit(1)

    if not video_paths:
        print(f'[ERROR] No videos or images found in {work_dir}.')
        sys.exit(1)

    stems = [source_name(v) for v in video_paths]
    print(f"[INFO] Found {'images of ' if is_images(video_paths[0]) else ''}{len(video_paths)} {'cameras' if is_images(video_paths[0]) else 'videos'}: {', '.join(stems)}")

    if args.names:
        cam_names = [n.strip() for n in args.names.split(',')]
        if len(cam_names) != len(stems):
            print(f"[ERROR] --names has {len(cam_names)} names for {len(stems)} videos.")
            sys.exit(1)

        print(f"[INFO] Using --names as camera names: {', '.join(cam_names)}")

    elif args.yes or _confirm('Use these as camera names?'):
        cam_names = stems
    else:
        cam_names = [input(f'  Name for {p.name}: ').strip() or stem for p, stem in zip(video_paths, stems)]

    image_size = args.image_size
    lenses = {}

    if any(v is not None for v in (args.image_size, args.focal, args.pixel_pitch)):

        if args.focal is None or args.pixel_pitch is None:
            print('[ERROR] A new rig needs both --focal and --pixel-pitch (or none of these and no --image-size).')
            sys.exit(1)

        lenses = dict.fromkeys(cam_names, (args.focal, args.pixel_pitch))
        print(f"[INFO] Using shared specs for all cameras: {args.focal}mm, {args.pixel_pitch}um, "
              f"'{args.distortion_model}'")

    elif args.yes:
        print("[INFO] No specs given -- starting from an unset guess per camera "
              "(intrinsics calibration will need more samples to converge).")

    elif _confirm('Do all cameras share the same lens & sensor?'):

        image_size = input("  Image size WxH: ").strip()

        focal = float(input("  Focal length (mm): ").strip())
        pixel_pitch = float(input("  Pixel pitch (um): ").strip())

        lenses = dict.fromkeys(cam_names, (focal, pixel_pitch))

    else:
        for name in cam_names:
            print(f"  Camera '{name}':")
            focal = float(input("    Focal length (mm): ").strip())
            pixel_pitch = float(input("    Pixel pitch (um): ").strip())
            lenses[name] = (focal, pixel_pitch)

    if image_size:
        sizes = dict.fromkeys(cam_names, tuple(int(v) for v in image_size.lower().split('x')))
    else:
        video_meta = [probe_video(v) for v in video_paths]
        sizes = {name: (m['width'], m['height']) for name, m in zip(cam_names, video_meta)}

    intrinsics = {}
    for name, size in sizes.items():
        if name in lenses:
            focal, pixel_pitch = lenses[name]

            intrinsics[name] = Intrinsics.from_specs(
                size, focal,
                pixel_pitch=pixel_pitch,
                distortion_model=args.distortion_model,
                metadata={'lens_focal': focal}
            )
        else:
            intrinsics[name] = Intrinsics(image_size=size, distortion_model=args.distortion_model)

    rig = offline.build_rig(cam_names, intrinsics)
    rig.save(rig_file)
    print(f"[INFO] Created {rig_file} ({len(cam_names)} cameras, uncalibrated)")


def _resolve_board(args, work_dir, existing_ref):
    """
    Resolves the board to use from --board/--rows..., or the rig's stored reference.
    Prompts if both are given and disagree (or if neither is available).
    """

    existing_board = None

    if existing_ref:
        existing_board, existing_path = _load_board_at(offline.resolve_path(work_dir, existing_ref), 'Stored board')
        if existing_path is not None:
            existing_ref = offline.ref_for(existing_path, work_dir)

    cli_board, cli_file = None, None

    if args.board:
        cli_board, cli_file = _load_board_at(Path(args.board), "Board")
        if cli_board is None:
            sys.exit(1)

    elif any(v is not None for v in (args.rows, args.cols, args.square, args.marker)):

        if args.rows is None or args.cols is None or args.square is None:
            print('[ERROR] --rows, --cols and --square must all be given together.')
            sys.exit(1)

        cli_board = (CharucoBoard(rows=args.rows, cols=args.cols, square_length=args.square, marker_size=args.marker)
                     if args.marker is not None else
                     ChessBoard(rows=args.rows, cols=args.cols, square_length=args.square))

    if cli_board is not None and existing_board is not None and cli_board.to_dict() != existing_board.to_dict():

        print(f'[WARN] The board you specified differs from the one already stored for this rig:')
        print(f'  stored:    {existing_board!r}')
        print(f'  specified: {cli_board!r}')

        if not _confirm('Use the board you specified instead of the stored one?'):
            return existing_board, existing_ref

    elif cli_board is None:
        if existing_board is not None:
            print(f'[INFO] Using board already set for this rig: {existing_ref}')
            return existing_board, existing_ref

        if args.yes:
            print('[ERROR] No board found for this rig and none specified. '
                  'Pass --board, or --rows/--cols/--square (+ --marker).')
            sys.exit(1)

        print('No board set for this rig.')

        answer = _ask_path("Path to an existing board TOML, or leave blank to describe a new one")
        if answer:
            cli_board, cli_file = _load_board_at(Path(answer), "Board")
            if cli_board is None:
                sys.exit(1)

        else:
            rows = int(input('  Rows: ').strip())
            cols = int(input('  Cols: ').strip())
            square = float(input('  Square size (scene units, e.g. mm): ').strip())
            marker = input('  Marker bit-grid size (leave blank for a plain chessboard): ').strip()

            cli_board = (
                CharucoBoard(rows=rows, cols=cols, square_length=square, marker_size=int(marker))
                if marker else
                ChessBoard(rows=rows, cols=cols, square_length=square)
            )

    # CLI board won
    if cli_file is not None:
        return cli_board, offline.ref_for(cli_file, work_dir)

    # Flags/prompts board won -> save a file for the rig to point at
    board_path = work_dir / DEFAULT_BOARD_FILE
    cli_board.save(board_path)
    print(f'[INFO] Saved board to {board_path}')

    return cli_board, DEFAULT_BOARD_FILE


def _resolve_profile(args, work_dir, existing_ref):
    """
    Resolves the profile to use. Priority is --profile > rig's stored reference > 'generic'.
    Prompts for a corrected path if the chosen one can't be found.

    A preset name is stored as-is, a custom path is stored relative to work_dir (if possible).
    """

    if args.profile:
        ref, from_disk = args.profile, False   # typed -> relative to the current directory
    elif existing_ref:
        ref, from_disk = existing_ref, True    # stored ref -> relative to work_dir
        print(f"[INFO] Using profile already set for this rig: '{existing_ref}'")
    else:
        ref, from_disk = 'generic', False

    while True:
        path = ref if Profile.is_preset(ref) else (offline.resolve_path(work_dir, ref) if from_disk else Path(ref))
        try:
            profile = Profile.load(path)
            stored_ref = ref if Profile.is_preset(ref) else offline.ref_for(path, work_dir)
            return profile, stored_ref

        except FileNotFoundError:
            print(f"[WARN] Profile '{ref}' not found.")
            answer = _ask_path("Where is it? (path, or a preset name like 'generic')")
            ref, from_disk = (answer or 'generic'), False


def main():

    parser = argparse.ArgumentParser(description="Offline camera calibration from pre-recorded videos.")

    parser.add_argument("videos", help="Folder (or file) containing calibration videos, or images")
    parser.add_argument("--mode", choices=["intrinsics", "extrinsics", "both"], default="both")
    parser.add_argument("--keep-intrinsics", action="store_true",
                        help="Keep the rig's intrinsics as they are: no intrinsics pass, and not refined with the extrinsics")
    parser.add_argument("--profile", default=None,
                         help="Profile name or TOML path. Defaults to what this rig was last "
                              "calibrated with, otherwise 'generic'.")
    parser.add_argument("--anchor", default=None, help="Camera to anchor extrinsics to")
    parser.add_argument("--level", action="store_true", help="Level the calibrated scene: Z up, lowest points at Z = 0")
    parser.add_argument("--step", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--max-offset", type=int, default=0, metavar="FRAMES",
                        help="For non synchronised cameras: How many FRAMES apart they may be (default: 0, already synchronised)")
    parser.add_argument("--timestamps", action="store_true",
                        help="Use timestamps files next to the videos, for cameras with different or irregular framerates "
                             "(mokap's files, or a CSV / TXT / NPY per camera, or one CSV for all)")
    parser.add_argument("--samples", type=int, default=None,
                         help="Min samples required (overrides the profile's [monocular] and [multiview] min_samples)")
    parser.add_argument("--coverage", type=float, default=None,
                        help="Min frame coverage percent for the extrinsics pass (overrides the profile's [multiview] min_coverage)")
    parser.add_argument("--mono-coverage", type=float, default=None,
                        help="Min frame coverage percent for the intrinsics pass (overrides the profile's [monocular] min_coverage)")
    parser.add_argument("--yes", action="store_true", help="Never prompt, take the best inferable default")
    parser.add_argument("--refine", choices=["edges", "subpix", "none"], default="edges",
                        help="Corner refinement: edges (fit of the squares' edges, most accurate but slowest), subpix "
                             "(OpenCV cornerSubPix, less accurate but a bit faster), none (the detector's corners, fastest but least accurate).")

    robot = parser.add_argument_group("robot (board or cameras carried by a robot arm)")
    robot.add_argument("--robot", default=None, metavar="POSES",
                       help="Pose of the robot's end effector at each frame or image (CSV, TXT or NPY), in the units of the board. "
                            "The rig ends up in the robot's base frame.")
    robot.add_argument("--in-hand", action="store_true",
                       help="The robot carries the cameras, and the board is fixed. The rig ends up in the end effector's frame.")
    robot.add_argument("--robot-std", type=float, nargs=2, default=None, metavar=("DEG", "DISTANCE"),
                       help="Accuracy of these poses (default: 0.1 deg, and 0.1%% of the distance to the cameras)")

    board = parser.add_argument_group("board (no defaults -- your board is your board)")
    board.add_argument("--board", default=None, help="Path to a saved board TOML")
    board.add_argument("--rows", type=int, default=None)
    board.add_argument("--cols", type=int, default=None)
    board.add_argument("--square", type=float, default=None, help="Square size (scene units)")
    board.add_argument("--marker", type=int, default=None,
                        help="ArUco marker bit-grid size for Charuco boards (leave blank for plain chessboard)")

    new_rig = parser.add_argument_group("new rig (only asked once, when camera_rig.toml doesn't exist)")
    new_rig.add_argument("--names", default=None, help="Comma-separated camera names, one per video (default: ask)")
    new_rig.add_argument("--image-size", default=None, help="Width x Height, shared by every camera (default: from the videos)")
    new_rig.add_argument("--distortion-model", default="standard")

    lens = parser.add_argument_group("lens (shared by every camera)")
    lens.add_argument("--focal", type=float, default=None, help="Nominal focal length on the lenses (mm). Used as starting guess.")
    lens.add_argument("--pixel-pitch", type=float, default=None, help="Sensor pixel pitch (um)")

    args = parser.parse_args()
    ensure_printable_output()

    clash = [flag for flag, given in (('--anchor', args.anchor), ('--level', args.level), ('--max-offset', args.max_offset),
                                      ('--timestamps', args.timestamps), ('--mode intrinsics', args.mode == 'intrinsics')) if given]
    if args.robot and clash:
        print(f"[ERROR] --robot can't be used with {', '.join(clash)}.")
        sys.exit(1)

    if args.in_hand and not args.robot:
        print('[ERROR] --in-hand needs --robot.')
        sys.exit(1)

    if args.robot_std and (not args.robot or min(args.robot_std) <= 0):
        print('[ERROR] --robot-std needs --robot and positive values.')
        sys.exit(1)

    if args.keep_intrinsics and args.mode == 'intrinsics':
        print("[ERROR] --keep-intrinsics can't be used with --mode intrinsics.")
        sys.exit(1)

    target = Path(args.videos)

    if not target.exists():
        print(f"[ERROR] {target} not found.")
        sys.exit(1)

    work_dir, rig_file = offline.resolve_work_dir(target)

    bootstrapped = False
    if not rig_file.is_file():
        _bootstrap_rig(args, work_dir, rig_file)
        bootstrapped = True

    rig, work_dir, videos, existing_board_ref, existing_profile_ref = offline.init_session(target)
    if not bootstrapped:
        print(f"[INFO] Using existing rig: {', '.join(rig.names)}")

    try:
        times, common_clock = load_timestamps(videos) if args.timestamps else (None, True)
    except ValueError as e:
        print(f'[ERROR] {e}.')
        sys.exit(1)

    if (args.keep_intrinsics or args.mode == 'extrinsics') and not all(c.intrinsics.is_set for c in rig):
        print('[ERROR] The rig has no intrinsics.')
        sys.exit(1)

    if args.robot:
        images = match_images(videos) if is_images(videos[0]) else None
        lengths = {len(images[0])} if images else {probe_video(v)['num_frames'] for v in videos}

        if len(lengths) > 1:
            print('[ERROR] --robot needs videos of the same length.')
            sys.exit(1)

        try:
            robot_poses = load_robot_poses(args.robot, lengths.pop(), images)
        except (OSError, ValueError) as e:
            print(f'[ERROR] {e}.')
            sys.exit(1)

    max_offset = args.max_offset
    if not common_clock and not max_offset:
        max_offset = 30
        print(f'[INFO] The cameras have separate clocks: aligning them from the motion (up to {max_offset} frames).')

    if times is not None and not max_offset and all(np.array_equal(t, times[0]) for t in times):
        print('[INFO] The videos are already synchronised.')
        times = None

    board_obj, board_ref = _resolve_board(args, work_dir, existing_board_ref)
    profile, profile_ref = _resolve_profile(args, work_dir, existing_profile_ref)
    refine = False if args.refine == 'none' else args.refine

    for cam in rig:
        if args.focal is not None:
            cam.intrinsics.metadata['lens_focal'] = args.focal

        if args.pixel_pitch is not None:
            cam.intrinsics.metadata['pixel_pitch'] = args.pixel_pitch

    if args.focal is not None and any('pixel_pitch' not in cam.intrinsics.metadata for cam in rig):
        print('[ERROR] --focal needs --pixel-pitch.')
        sys.exit(1)

    rig.metadata['board'] = board_ref
    rig.metadata['profile'] = profile_ref

    rig.save(work_dir / RIG_FILE)  # checkpoint the choice now so a failed run doesn't lose it

    if args.mode in ('intrinsics', 'both') and not args.keep_intrinsics:

        print('[INFO] Collecting intrinsics...')

        with alive_bar(title='Intrinsics', unknown='waves') as bar:
            ok = offline.calibrate_intrinsics(
                rig, board_obj, videos,
                min_samples=args.samples, min_coverage=args.mono_coverage, step=args.step,
                profile=profile, refine=refine, on_progress=_bar_progress(bar)
            )

        if not ok:
            missing = [c.name for c in rig if 'rms_per_view' not in c.intrinsics.stats]

            if args.mode == 'both' and not args.robot and all(c.intrinsics.is_set for c in rig):
                # Extrinsics pass can still estimate the intrinsics from the initial values
                print(f"[WARNING] No usable intrinsics for: {', '.join(missing)}. "
                      f"They will be estimated together with the extrinsics.")
            else:
                print(f"[INFO] Intrinsics computation failed ({', '.join(missing)}). Aborting.")
                return

        errors = {
            c.name: float(np.mean(c.intrinsics.stats['rms_per_view']))
                if c.intrinsics.is_set and 'rms_per_view' in c.intrinsics.stats else np.inf for c in rig
        }

        print(format_report('Monocular RMS results', {
            name: [f'{err:.4f} px' if np.isfinite(err) else 'Incomplete']
                for name, err in errors.items()
        }))

        print(format_intrinsics_report(rig))

        if args.yes or _confirm(f'Save results to {RIG_FILE}?'):
            rig.save(work_dir / RIG_FILE)
            print(f'[INFO] Rig saved to {work_dir / RIG_FILE}')

        elif args.mode == 'both':
            print('[INFO] Intrinsics not saved. Aborting extrinsics.')
            return

    if args.mode in ('extrinsics', 'both'):

        print('[INFO] Collecting extrinsics...')

        with alive_bar(title='Extrinsics', unknown='waves') as bar:

            if args.robot:
                ok, observed = offline.calibrate_hand_eye(
                    rig, board_obj, videos, robot_poses,
                    robot_std=args.robot_std,
                    in_hand=args.in_hand,
                    step=args.step,
                    profile=profile,
                    refine=refine,
                    refine_intrinsics=not args.keep_intrinsics,
                    on_progress=_bar_progress(bar)
                )
            else:
                ok, observed = offline.calibrate_extrinsics(
                    rig, board_obj, videos,
                    anchor=args.anchor,
                    min_samples=args.samples,
                    min_coverage=args.coverage,
                    step=args.step,
                    profile=profile,
                    refine=refine,
                    on_progress=_bar_progress(bar),
                    max_offset=max_offset,
                    times=times,
                    refine_intrinsics=not args.keep_intrinsics
                )

        if not ok:
            print('[INFO] Bundle adjustment failed. Rig file left unchanged.')
            return

        if args.level and rig.level(rig.triangulate(observed.reshape(len(rig), -1, 2))) is not None:
            print('[INFO] Scene levelled (Z up).')

        print(format_intrinsics_report(rig))
        print(format_extrinsics_report(rig))

        if args.robot:
            print(f"[INFO] Robot off by {rig.stats['robot_rotation_rms']:.3f} deg, {rig.stats['robot_translation_rms']:.3g}.")

        lens = format_lens_report(rig)
        if lens:
            print(lens)

        if args.yes or _confirm('Update rig file with optimised extrinsics?'):
            rig.save(work_dir / RIG_FILE)
            np.savez(work_dir / 'detections.npz', observed)
            print('[INFO] Rig file updated.')

            if not board_obj.is_grid:
                board_path = offline.resolve_path(work_dir, board_ref)
                board_obj.save(board_path)
                print(f'[INFO] Refined board points saved to {board_path}.')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'[ERROR] {e}')
        sys.exit(1)
