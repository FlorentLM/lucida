<p align="center">
  <img src="assets/logo.svg" width="90" alt="Lucida logo">
</p>

# Lucida

Camera geometry and calibration in Python: camera models, single-camera (intrinsics) calibration, and multi-camera
calibration with bundle adjustment, from a board or from tracked points.

<p align="center">
  <img src="assets/mcalib_rig.png" width="62%" alt="Calibrated room-scale rig: 7 cameras around a volume of a few metres">
  <img src="assets/macro_rig.png" width="36%" alt="Calibrated macro rig: 5 cameras around a volume of about 2 cm">
</p>

*Two rigs calibrated with Lucida: 7 cameras around a room ([MCalib dataset](https://doi.org/10.3390/s24237416)), and 5 macro
cameras around a volume of ~2 cm. Green: calibrated volume. Orange: uncertainty of the camera positions (enlarged).*

## Install

```bash
pip install "lucida @ git+https://github.com/FlorentLM/lucida"
```

## Using it as a library

### tldr

In short, the `lucida-calibrate` command does more or less this:

```python
from lucida.calibration import (CharucoBoard, Profile, init_session,
                                calibrate_intrinsics, calibrate_extrinsics, report)

rig, work_dir, videos, _, _ = init_session('my_rig')    # loads or builds the rig, matches cameras to videos

board = CharucoBoard.load('board.toml')
profile = Profile.load('generic')

calibrate_intrinsics(rig, board, videos, profile=profile)
ok, points2d = calibrate_extrinsics(rig, board, videos, profile=profile)

rig.save(work_dir / 'camera_rig.toml')
report(rig, points2d)
```

### Camera models

```python
import numpy as np
from lucida import CameraModel, CameraRig, Intrinsics, Extrinsics

intrinsics = Intrinsics.from_specs(image_size=(1920, 1080), focal=35.0, sensor='Full frame')
cam = CameraModel(intrinsics, Extrinsics(rvec=[0, 0, 0], tvec=[0, 0, 0]), name='cam_01')

pixels = cam.project(np.array([[0, 0, 1000], [500, 200, 2000]]))
origins, directions = cam.raycast(pixels)

cam.save('cam_01.toml')
rig = CameraRig(cameras=[cam, CameraModel.load('cam_02.toml')])
rig.save('camera_rig.toml')
```

> [!NOTE]
> `Extrinsics` defaults to world-to-camera, pass `convention='c2w'` for camera-to-world.

### Boards

```python
from lucida.calibration import CharucoBoard

board = CharucoBoard(rows=6, cols=5, square_length=20.0, marker_size=4)   # square_length in mm
# or ChessBoard if you use a board without markers
board.save('board.toml')
open('board.svg', 'w').write(board.to_svg())
```

### Single camera (intrinsics)

The tools take detections one at a time, so they work the same with a live camera, a video, or a folder of images.
The camera is updated in place.

```python
import cv2
from lucida.calibration import MonocularCalibrationTool

detector = board.get_detector()
tool = MonocularCalibrationTool(cam, board)

for path in image_paths:
    detection = detector.detect(cv2.imread(path), K=cam.K, D=cam.D)
    if detection.valid:
        tool.register_detection(detection)

if tool.compute_intrinsics():
    print(cam.intrinsics.rms)
```
> [!NOTE]
> Detectors are stateless, so detection can run in worker threads while the tool stays in the main thread.


### Camera rig (extrinsics), from a board

The cameras need some intrinsics to start from (a monocular calibration, or lens specs). Bundle adjustment refines poses
and intrinsics together, along with the board's printed points (see [Imperfect boards](#imperfect-boards)).

```python
from lucida.calibration import MultiviewCalibrationTool

rig = CameraRig.load('camera_rig.toml')
tool = MultiviewCalibrationTool(rig, board, anchor_cam='cam_01')

for frame_idx, frames in enumerate(synchronised_frames):    # one image per camera
    for cam_idx, img in enumerate(frames):
        detection = detector.detect(img, K=rig[cam_idx].K, D=rig[cam_idx].D)
        if detection.valid:
            tool.register_detection(cam_idx, frame_idx, detection)
    tool.flush(frame_idx)     # all cameras done for this frame

if tool.refine():
    rig.save('camera_rig.toml')
```

### Camera rig, from points (no board)

From synchronised 2D observations of anything: a waved known object, tracked features, etc

```python
from lucida.calibration import PointsCalibrationTool

tool = PointsCalibrationTool(rig)

# points2d: (cameras, frames, points per frame, 2), NaN where not seen

tool.calibrate(points2d, distances={(42, 43): 0.5})    # unknown 3D, points 42 and 43 0.5 apart: these set the scale
tool.calibrate(points2d, points3d=points3d)     # known 3D (e.g. motion capture): rig ends up in that frame
tool.calibrate(points2d, distances={(42, 43): 0.5}, refine_intrinsics=False)    # intrinsics kept as they are

print(tool.metrics['rms'])
```

Points that don't move (e.g. clicked on the floor and walls of a room) can be added to tracked elements, with the distances
measured between them, or their absolute positions if known:

|                                           |  3D position unknown | 3D position known                     |
|-------------------------------------------|----------------------|---------------------------------------|
| Moving (one position per frame)           | `points2d`           | `points2d` + `points3d`               |
| Static (same position for all the frames) | `static_points2d`    | `static_points2d` + `static_points3d` |

```python
# static_points2d: (cameras, points, 2)

tool.calibrate(points2d, static_points2d=clicked, static_distances={(0, 1): 0.62, (2, 5): (0.40, 0.002)})    # (distance, std dev)
tool.calibrate(points2d, static_points2d=clicked, static_points3d=positions, points3d_std=0.002)

print(tool.metrics.get('distance_errors'))
```

### Non-synchronised cameras

If the cameras run at the same frame rate but are not triggered exactly together, their time offsets are found from the motion of the points
(so points need to move, and the intrinsics need to be known / already estimated):

```python
from lucida.calibration import find_offsets, shift_tracks

# points2d: (cameras, frames, points, 2), consecutive frames

# max_offset: How many frames apart the cameras may be

offsets = find_offsets(rig, points2d, max_offset=12)    # in frames, e.g. [0, 3.4, -7.8]. None if the motion can't tell
points2d = shift_tracks(points2d, offsets)              # as if triggered with the first camera
```

For board videos: `calibrate_extrinsics(..., max_offset=12)`, or `lucida-calibrate --max-offset 12`.

Cameras with different or irregular framerates (or dropped frames) need timestamps. `lucida-calibrate --timestamps` finds them
next to the videos (or in a `timestamps` subfolder):

- **[Mokap](https://github.com/FlorentLM/mokap)'s** `_frames.csv` files: with a hardware trigger, the trigger count is used (to place dropped frames).
  Without one, the timestamps give a rough alignment and the motion does the rest.
- **A file per video**: `cam_A.csv`, `cam_A_timestamps.txt`, `cam_A.npy`...
- **A table for all cameras** (like [Caliscope](https://github.com/mprib/caliscope)'s `timestamps.csv` for instance)

Times can be in any unit, or dates. If the cameras have separate clocks, the videos are assumed to start within
`--max-offset` frames of each other, and then are aligned from the motion.

From Python:

```python
from lucida.calibration import load_timestamps

times, common_clock = load_timestamps(videos)       # an array per camera, in frames of the first one

# Only needed if common_clock is False, or to correct what remains (e.g. a delay between a frame and its timestamp)
offsets = find_offsets(rig, points2d, max_offset=6, times=times)
points2d = shift_tracks(points2d, offsets, times=times)     # at the frames of the first camera
```

or `calibrate_extrinsics(..., max_offset=6, times=times)`. Without timestamps, videos that drift apart are refused.


### Profiles

A profile holds the thresholds and solver settings used by the tools. Two ship by default, in
`lucida/calibration/presets/`:

- `generic`: most lenses.
- `macro`: high magnification, shallow depth of field. Tighter distortion bounds and sanity checks, and intrinsics
  are re-estimated from scratch during the extrinsics pass instead of being used as a prior.

To tune one, copy the TOML and pass its path to `Profile.load` (or `--profile`).

### Synthetic videos

`lucida.synthetic` renders boards through a camera model, with motion blur, defocus, sensor noise, paper texture and dirt, along
with the true position of each point.

![Real and synthetic macro videos of a ChArUco board, side by side](assets/macro_relief.webp)

![Real and synthetic videos of a ChArUco board carried across a room, side by side](assets/mcalib.webp)

*Top: macro rig. Bottom: MCalib dataset ([Jatesiktat et al. 2024](https://doi.org/10.3390/s24237416)).*

## Command line

Three commands, for calibrating a rig from one video per camera.

```bash
lucida-board board.toml                  # board.svg, to print
lucida-board board.toml --multi-size     # several sizes on one sheet
lucida-calibrate my_rig                  # calibrate
lucida-report my_rig                     # inspect
```

### `lucida-calibrate`

Point it at a folder of videos (or a folder with a `calibration/` subfolder holding them). You will be prompted
for what the tool doesn't know: camera names, lens specs, and the board parameters. These can also be passed as flags:

```bash
lucida-calibrate my_rig --rows 6 --cols 5 --square 20 --marker 4 \
    --image-size 1440x1080 --focal 25 --pixel-pitch 3.45 --profile generic
```

Images work too:

```
my_rig/                                 my_rig/
├── camA_0001.png, camA_0002.png, ...   ├── camA/0001.png, 0002.png, ...
└── camB_0001.png, camB_0003.png, ...   └── camB/0001.png, 0003.png, ...
```

Images taken at the same time must have the same number (the last one in the name). A camera can miss some. All the images of a camera must have the same dimensions.

> [!NOTE]
> 
> - `--focal`: the focal length written on the lens, in mm. Don't add extension rings.
> - `--pixel-pitch`: the size of a sensor pixel, in µm (see the camera's datasheet).
> - `--image-size`: read from the videos if omitted.

On a new rig, `--focal` and `--pixel-pitch` give the initial guess for the focal length, which calibration then refines.

With a very narrow field of view, the calibration board alone can't really determine the focal length well. If the profile
sets `lens_tolerance` (and when the intrinsics are estimated from scratch), the extrinsics
pass will keep it near to the value predicted from the lens specs and the apparent size of the board.

> [!NOTE]
> For this, all the cameras need their specs, and the board dimensions must be in mm.

Use `--board path/to/board.toml` for a board you already have. Leave out `--marker` for a plain chessboard. The lens
flags apply to every camera. For mixed lenses, answer the prompts per camera or write the `camera_rig.toml` yourself.

It then runs two passes:

1. Intrinsics, per camera.
2. Extrinsics, all cameras together, with bundle adjustment refining poses and intrinsics.

Results end up in:

```
my_rig/calibration/
├── cam_A.mp4, cam_B.mp4, ...
├── board.toml          # unless --board points elsewhere
├── camera_rig.toml     # intrinsics, extrinsics, and paths to the board and profile
└── detections.npz      # 2D observations, for lucida-report
```

After that, `lucida-calibrate my_rig` with no flags reruns with the same board and profile.

Other options:

- `--mode intrinsics` / `--mode extrinsics`: one pass only (extrinsics needs intrinsics on disk).
- `--step N`: use every Nth frame.
- `--max-offset FRAMES`: for non-synchronised cameras, this synchronises the videos from the board's motion. FRAMES is how far
  apart they may have started. This is slower (the board is detected in every frame).
- `--timestamps`: for cameras with different or irregular framerates, or dropped frames. Finds the timestamps files next to the
  videos (see [Cameras without a trigger](#cameras-without-a-trigger)). Not for images.
- `--samples`, `--coverage`, `--mono-coverage`: how much data a pass collects before solving.
- `--keep-intrinsics`: use the intrinsics of `camera_rig.toml` as they are (no intrinsics pass, and not refined).
- `--anchor NAME`: camera at the origin.
- `--robot POSES`: for a board carried by a robot arm (see [Hand-eye calibration](#hand-eye-calibration)).
- `--level`: tilts the calibrated scene so that Z is up, with the lowest points at Z = 0. Assumes the cameras are not rolled.
- `--names a,b,c`: camera names, in video order.
- `--yes`: no prompts.

Board and profile paths are stored relative to the rig folder when they are inside it, so the folder can be moved.
Several rigs can share one board file by passing the same `--board`.

### Hand-eye calibration

If a robot arm carries the board in front of fixed cameras, the robot's poses can also be used. The cameras then don't need to see the
board together. The rig ends up in the robot's base frame.

Pass `--in-hand` if the robot carries the camera(s), and the calibration board is fixed. The rig then ends up in the end effector's frame.

```bash
lucida-calibrate my_rig --robot poses.csv
lucida-calibrate my_rig --robot poses.csv --mode extrinsics     # with the intrinsics already in camera_rig.toml
lucida-calibrate my_rig --robot poses.csv --in-hand             # cameras on the arm, fixed board
```

The file has the pose of the end effector in the robot's base frame (also with `--in-hand`), in the units of the board (e.g. both in mm):

- a CSV or TXT with the columns `x, y, z, qx, qy, qz, qw`, and optionally `frame` (the frame of each pose in the videos, other frames are ignored)
- or 3x4 or 4x4 matrices: one per line, written row by row (CSV or TXT, no header), or an NPY of shape (poses, 4, 4)

Without a `frame` column, there must be one pose per frame. The videos must be synchronised, and the robot has to turn
around more than one axis.

With images, `frame` (or `image`) is the name of the image or its number: `0012.png`, `0012` or `12`.

Poses without an image are ignored (and so are images without a pose). Without this column, there must be one pose per image, in the order of the names.

- `--robot-std DEG DISTANCE`: accuracy of the robot's poses (default: 0.1 degree, and 0.1 % of the distance to the cameras).

> [!TIP]
> `robot-std` is worth setting if your robot is very accurate. A value that is too small costs more than one that is too large.

Or in Python (with the board's points already detected):

```python
from lucida.calibration import HandEyeCalibrationTool

tool = HandEyeCalibrationTool(rig, board)
tool.calibrate(points2d, robot_poses)       # (cameras, poses, board points, 2), NaN where not seen, and (poses, 4, 4)
tool.calibrate(points2d, robot_poses, in_hand=True)
tool.hand_eye                               # Board to end effector (if camera in hand: board to robot base)
```

### Focus and aperture

The extrinsics pass also measures how blurred the board's points are. The lens report then shows where each camera is
focused:

```
banana:
  ...
  Aperture: f/4.6
  Focus: 210.3 mm (blur 1.8 px)
  Sharp: 208.7 to 211.9 mm
  Board seen: 206.5 to 213.0 mm
```

Distances are from the camera, in board units. Aperture is given as a diameter, or as an f-number if the rig has the pixel pitch (with the board in mm).

Note: Aperture estimation is approximate. It needs the `edges` corner refinement method (it is the default).

The focus info is saved in the rig file.

```python
from lucida.visualisation import plot_blur

rig.blur(points3d)                                  # Expected blur (px) of 3D points in each camera
rig.triangulate(points2d, use_blur=True)            # Make out-of-focus views count less
plot_blur(rig)                                      # Blur over a slice of the scene
```

> [!NOTE]
> `use_blur` multiplies the `weights` you pass (for example a tracker's confidences). How fast weights drop with blur is 
> measured during the calibration. Other points can suffer more or less from blur. You can set the weights yourself (compute them from `rig.blur`) and pass them directly as `weights`.

### 3D uncertainty

```python
points3d, cov = rig.triangulate(points2d, weights=confidences, return_covariance=True)   # cov: (N, 3, 3)
std = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))     # Along x, y, z (in board units)

rig.point_covariance(points3d)                          # Expected anywhere, without observations
rig.set_working_volume(points2d, max_uncertainty=0.01)  # Only where the std dev is below 0.01
```

This combines the noise of the 2D points and the uncertainty of the calibration.

> [!NOTE]
>
> - Weights count as 1 / noise: a point of weight 0.5 is taken to be twice as noisy.
> - The noise at weight 1.0 is estimated from the reprojection errors of the points you pass, or you can set it with `noise=` (in px).
> - The calibration's working volume ommits points with large uncertainty.
> - It is relative to the scene: errors that move, rotate or scale everything together are not counted.
> - It can't account for systematic errors (wrong square size, wrong lens model, mistracked points, etc).

### `lucida-report`

Prints the intrinsics, extrinsics and reprojection errors, and plots the camera layout, error maps and parameter
correlations. `--frame N` shows a given frame, `--select worst_frame` or `--select worst_point` picks the worst one.
`--flip z` (or `yz`, etc) flips axes of the 3D scene.

<p align="center">
  <img src="assets/plots.png" width="80%" alt="Distortion maps of two cameras, and correlation matrices of the parameters of one">
</p>

*Distortion of a wide-angle and of a macro camera, and correlations between the parameters of the first one.*

## Printing a board

```bash
lucida-board board.toml                    # writes board.svg next to it
lucida-board board.toml -o prints/a4.svg   # custom output path
```

The SVG is an A4 page, with the board at the size given in the TOML. Print it at 100 % (no "fit to page"), then
measure a square with calipers: if it differs from `square_length`, put the measured value in the TOML.

`--multi-size` puts several copies on the sheet: the size given in the TOML, and larger and smaller ones in steps of
`--factor` (default 2), down to the smallest your printer can resolve at `--dpi` (default 1200). A board taller than
1/8 of the page is only printed in its smaller sizes. Cut out the one that fits your field of view,
and set `square_length` to its printed value (markers scale with it).

<p align="center">
  <a href="assets/macro_board_multisize.svg"><img src="assets/macro_board_multisize.svg" width="15%" alt="A4 sheet with seven sizes of the same ChArUco board, squares from 6 mm to 0.094 mm"></a>
</p>

*Multi-size sheet of the board of our macro rig (6x5 squares, 4x4 markers, the one we use is the one with 1.5 mm squares).*

Glue it to something flat and rigid: the calibration treats the board as a plane by default (see below), and a board
that bends while it is filmed cannot be corrected.

## Fixing intrinsics

All the multi-camera calibrations (board, tracked points, robot) refine the intrinsics by default. Their covariance says how much
the current values can be trusted. Without covariance (e.g. lens specs, or values from another tool), they are only a starting guess.

If you know that they are accurate, you can keep them unchanged with `--keep-intrinsics`, or in Python with `refine_intrinsics=False`
(`tool.refine`, `tool.calibrate`, `calibrate_extrinsics`, `calibrate_hand_eye`).

To fix only some of them, use a profile.

Intrinsics that a profile lists in `[fixed]` are not estimated and keep their starting values, for each pass:

```toml
[fixed]
monocular = []          # default
multiview = ["k3"]      # "f", "cx", "cy", "K" (all of these), "k1", "p1", ..., "D" (all the distortion)
```

> [!NOTE]
> The intrinsics pass has OpenCV's limits: `cx` and `cy` are fixed together, and fixed tangential coefficients are 0.

## Sharing intrinsics

Cameras with the same lens can share intrinsics in the extrinsics pass.

Examples:

```toml
[refine.from_scratch]
shared = [
    { params = ["lens_focal", "D"] },                               # All cameras share focal length and distotion 
    { params = ["cx", "cy"], cameras = ["avocado", "coconut"] },    # Only cameras "avocado" and "coconut" share the principal point
]
```

> [!NOTE]
> 
> - `params` takes the same names as `[fixed]` plus `lens_focal`.
> - A camera can't share the same parameter twice.
> - By default nothing is shared.

> [!IMPORTANT]
> 
> `lens_focal` is the physical focal length of the lens in mm (the value usually written on the lens).
>
> `f` is the focal length in pixels in the model which includes magnification etc:
>   Two identical lenses focused at different distances have the same `lens_focal` but different `f` (`f` grows with
>   the magnification, by up to ~30 % at 0.3x).
>
> At low magnification the two are almost the same. But in the macro case, sharing `lens_focal` is better than f.
> Without specs or trusted intrinsics, `lens_focal` falls back to `f` (with a warning).

## Imperfect boards

Printed boards are never exactly the grid in the file. Both passes refine each board point within the
board's plane, limited by the profile's tolerance (std dev, in % of a square).

`tolerance` corrects for printing errors/scale/offsets in the pattern
`flatness` corrects for board twist/bend

```toml
[board]
tolerance = 1.0    # default (0 treats the board as exact)
flatness = 0.0     # default: flat (1.0 in the macro profile)
```

The refined points are saved in the board TOML and used by later calibrations with it. From Python, `tool.refine()`
updates `tool.calibration_board` in place; call `board.save()` to keep them.

The shape is recovered from the views, the scale is not: `square_length` still has to be measured. Around 1 % suits a
printed board, much larger values let the board absorb errors that belong to the cameras.

## About

The name Lucida is a nod to the [camera lucida](https://en.wikipedia.org/wiki/Camera_lucida), an optical drawing aid designed by George Dollond in 1830.
The logo is also inspired by its eyepiece, as depicted in Fig. 2.b of Dollond's paper
[*Description of the Camera Lucida*](https://collections.library.yale.edu/catalog/2012328).
