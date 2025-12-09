# Lucida

**Lucida** is a Python toolkit for precision camera geometry, single-view calibration, and multi-view rig calibration. It features a backend-agnostic geometry kernel (NumPy/JAX) and supports robust Bundle Adjustment (JAX only).

## Ultra basic usage examples

### 1. Camera models and geometry

Create a camera model from specifications, project 3D points, and visualise rays.

```python
import numpy as np
from lucida import CameraModel, Intrinsics, Extrinsics

# Define Intrinsics (from physical specs)
intrinsics = Intrinsics.from_specs(
    image_size=(1920, 1080),
    focal=35.0,             # 35mm lens
    sensor='Full frame',    # 36x24mm sensor
    distortion_model='standard'
)

# Define Extrinsics (Camera at origin, looking forward)
extrinsics = Extrinsics(
    tvec=[0, 0, 0],
    rvec=[0, 0, 0], 
    convention='c2w' # Camera-to-World
)

# Create camera model
cam = CameraModel(intrinsics, extrinsics, name="cam_01")

# Project 3D points
points_3d = np.array([
    [0, 0, 1000],  # 1m in front
    [500, 200, 2000]
])

pixels, valid_mask = cam.project(points_3d)
print(f"Projected Pixels:\n{pixels}")

# Raycast (back-projection)
origins, directions = cam.raycast(pixels)
```

### 2. Creating calibration boards
Generate SVG files for Charuco or Chessboards to print.

```python
from lucida.calibration import CharucoBoard

# Define a 5x7 Charuco board with 30mm squares
board = CharucoBoard(
    rows=5, 
    cols=7, 
    square_length=30.0, # in millimetres
    marker_size=4       # Aruco marker size (in squares)
)

# Generate SVG for printing
svg_content = board.to_svg()
with open("calibration_target.svg", "w") as f:
    f.write(svg_content)
```

### 3. Monocular calibration
Calibrate a single camera using the calibration board.

```python
import cv2
from lucida import CameraModel, Intrinsics, Extrinsics
from lucida.calibration import MonocularCalibrationTool, CharucoBoard

# Setup camera (with a guess), and the board
cam = CameraModel(
    Intrinsics.from_specs((1920, 1080), focal=50, sensor='APS-C'),
    Extrinsics()
)

board = CharucoBoard(rows=10, cols=7, square_length=25.0)

# Init tool
tool = MonocularCalibrationTool(cam, board)

# Feed it frames
# (mock loop, in reality, read from cv2.VideoCapture)
for i in range(50):
    frame = cv2.imread(f"data/calib_img_{i}.jpg")
    
    # Tool automatically detects and decides if frame is useful
    added = tool.process_frame(frame)
    if added:
        print(f"Frame {i} added. Current coverage: {tool.current_coverage:.1f}%")

# Run calibration
if tool.compute_intrinsics():
    print(f"Calibration successful! RMS: {cam.intrinsics.rms:.4f}")
    cam.save("calibrated_camera.toml")
```

### 4. Multi-camera calibration
Calibrate relative poses between multiple cameras.

```python
from lucida import CameraRig
from lucida.calibration import MultiviewCalibrationTool

# Load a rig with rough initial guesses
rig = CameraRig.load("initial_rig.toml")

# Init tool
tool = MultiviewCalibrationTool(rig, board, origin_cam="cam_01")

# Feed synchronized frames
# (mock example with a frame_dict = { 'cam_01': img1, 'cam_02': img2 ... } )
for idx, frame_dict in enumerate(synchronized_stream):
    for cam_name, img in frame_dict.items():
        tool.process_frame(cam_name, idx, img)

# Optimize geometry
success = tool.refine()

if success:
    print("Bundle Adjustment complete.")
    rig.save("optimized_rig.toml")
```