import warnings
import threading
import time
import tempfile
import os
from pathlib import Path
import numpy as np

from lucida.calibration import CharucoBoard, ChessBoard, MultiviewCalibrationTool, Detection
from lucida.calibration.multiview import Observation
from lucida.core.commons import SensorConverter
from lucida.geometry.backend import xp
from lucida.geometry.projective import (
    undistort_to_norm,
    apply_distortion,
    norm_to_px,
    world_to_norm,
    triangulate_linear,
)
from lucida.geometry import (
    lookat_matrix,
    rotation_matrix,
    compose_transform_matrix,
    invert_transform,
    project_object_to_views,
)
from lucida.calibration import run_bundle_adjustment
from lucida import Intrinsics, Extrinsics, CameraModel, CameraRig


## Projective geometry validation

def test_geometry_contract_normalised_roundtrip():
    """
    Geometry roundtrip to test conventions contract.

    Verifies:
        pixel (distorted)
            -> normalised (undistort_to_norm)
            -> triangulate (triangulate_linear)
            -> project (world_to_norm)
        is self-consistent.

    This should pass with error ~ floating-point error in normalised space.
    """

    K = np.array([
        [800.0, 0.0, 640.0],
        [0.0, 800.0, 360.0],
        [0.0, 0.0, 1.0],
    ])

    # Mild but non-zero distortion
    D = np.array([0.05, -0.02, 0.001, 0.001, 0.0])

    # Two-view baseline (as 4x4 world-to-camera transforms)
    T1 = np.eye(4)  # world-to-camera 1

    T2 = np.eye(4)  # world-to-camera 2
    T2[0, 3] = 0.2  # baseline along X

    # Ground-truth 3D points (world frame)
    X_gt = np.array([
        [0.0, 0.0, 3.0],
        [0.2, 0.1, 4.0],
        [-0.1, 0.2, 5.0],
        [0.3, -0.2, 6.0],
    ])

    # Forward projection to normalised
    x1_norm_gt = world_to_norm(X_gt, T1)
    x2_norm_gt = world_to_norm(X_gt, T2)

    # Distort and convert to pixels (simulating camera output)
    x1_dist = apply_distortion(x1_norm_gt, D, distortion_model='standard')
    x2_dist = apply_distortion(x2_norm_gt, D, distortion_model='standard')

    uv1_px = norm_to_px(x1_dist, K)
    uv2_px = norm_to_px(x2_dist, K)

    # Distorted pixels -> undistorted normalised
    x1_norm = undistort_to_norm(uv1_px, K, D, distortion_model='standard')
    x2_norm = undistort_to_norm(uv2_px, K, D, distortion_model='standard')

    # Triangulate from normalised coordinates
    points_norm = np.stack([x1_norm, x2_norm], axis=0)  # (C, N, 2)
    T_stack = np.stack([T1, T2], axis=0)  # (C, 4, 4)

    X_est = triangulate_linear(points_norm, T_stack)

    # All points must be in front of both cameras
    X1_cam = (T1 @ np.hstack([X_est, np.ones((len(X_est), 1))]).T).T
    X2_cam = (T2 @ np.hstack([X_est, np.ones((len(X_est), 1))]).T).T

    assert np.all(X1_cam[:, 2] > 0)
    assert np.all(X2_cam[:, 2] > 0)

    # Reproject to normalised space
    x1_reproj = world_to_norm(X_est, T1)
    x2_reproj = world_to_norm(X_est, T2)

    err1 = np.linalg.norm(x1_reproj - x1_norm, axis=1)
    err2 = np.linalg.norm(x2_reproj - x2_norm, axis=1)

    max_err = max(err1.max(), err2.max())

    assert max_err < 3e-4, (
        f"Geometry contract violated: "
        f"max normalised reprojection error = {max_err:.2e}"
    )

    print(f"✓ test_geometry_contract_normalised_roundtrip passed: max normalised reprojection error = {max_err:.2e}")


def test_geometry_contract_normalised_roundtrip_3cam_imperfect():
    """
    Geometry roundtrip to test conventions contract with 3 cameras, imperfect lenses.
    Simulates realistic per-camera variations in intrinsics and distortion.

    Verifies:
        pixel (distorted)
            -> normalised (undistort_to_norm)
            -> triangulate (triangulate_linear)
            -> project (world_to_norm)
        is self-consistent.

    This should pass with error ~ floating-point error in normalised space.
    """

    rng = np.random.default_rng(42)

    # Per-camera intrinsics (K_i)
    K_base = np.array([
        [800.0, 0.0, 640.0],
        [0.0, 800.0, 360.0],
        [0.0, 0.0, 1.0],
    ])

    K_stack = np.stack([
        K_base + np.array([
            [rng.normal(0, 5.0), 0.0, rng.normal(0, 2.0)],
            [0.0, rng.normal(0, 5.0), rng.normal(0, 2.0)],
            [0.0, 0.0, 0.0],
        ])
        for _ in range(3)
    ], axis=0)  # (C, 3, 3)

    # Per-camera distortion (D_i)
    D_base = np.array([0.05, -0.02, 0.001, 0.001, 0.0])

    D_stack = np.stack([
        D_base + rng.normal(0, [0.005, 0.005, 0.0002, 0.0002, 0.002])
        for _ in range(3)
    ], axis=0)  # (C, 5)

    # Extrinsics (world -> camera)
    T1 = np.eye(4)
    T2 = np.eye(4)
    T3 = np.eye(4)

    T2[0, 3] = 0.2
    T3[0, 3] = 0.4

    T_stack = np.stack([T1, T2, T3], axis=0)  # (C, 4, 4)

    # Ground-truth 3D points
    X_gt = np.array([
        [0.0, 0.0, 3.0],
        [0.2, 0.1, 4.0],
        [-0.1, 0.2, 5.0],
        [0.3, -0.2, 6.0],
        [0.1, 0.3, 4.5],
    ])

    # Forward projection (GT)
    x_norm_gt = np.stack(
        [world_to_norm(X_gt, T) for T in T_stack],
        axis=0
    )  # (C, N, 2)

    # Apply per-camera distortion and intrinsics
    uv_px = []
    for i in range(3):
        x_dist = apply_distortion(
            x_norm_gt[i], D_stack[i], distortion_model='standard'
        )
        uv_px.append(norm_to_px(x_dist, K_stack[i]))

    uv_px = np.stack(uv_px, axis=0)  # (C, N, 2)

    x_norm = []
    for i in range(3):
        x_norm.append(
            undistort_to_norm(
                uv_px[i],
                K_stack[i],
                D_stack[i],
                distortion_model='standard'
            )
        )

    x_norm = np.stack(x_norm, axis=0)  # (C, N, 2)

    # Triangulate (multi-view)
    X_est = triangulate_linear(x_norm, T_stack)

    # Reproject to normalised
    x_reproj = np.stack(
        [world_to_norm(X_est, T) for T in T_stack],
        axis=0
    )

    reproj_err = np.linalg.norm(x_reproj - x_norm, axis=2)
    max_err = reproj_err.max()

    assert max_err < 1e-3, (
        f"3-camera imperfect geometry contract violated: "
        f"max normalised reprojection error = {max_err:.2e}"
    )

    # Chirality check
    X_h = np.hstack([X_est, np.ones((len(X_est), 1))])

    for i, T in enumerate(T_stack):
        X_cam = (T @ X_h.T).T
        assert np.all(X_cam[:, 2] > 0), f"Negative depth in camera {i}"

    print(
        "✓ test_geometry_contract_normalised_roundtrip_3cam_imperfect passed: "
        f"max normalised reprojection error = {max_err:.2e}"
    )


## Basic geometry & Rig mechanics

def test_sensor_lookup():
    """Test the sensor database lookup and fuzzy matching."""

    # Exact match
    w, h, d = SensorConverter.get_dims('Full frame')
    assert w == 36.0 and h == 24.0

    # Close string match
    w, h, d = SensorConverter.get_dims('medium format')
    assert w == 44.0 and h == 33.0 and d == 55.0

    # Error handling: Unknown
    try:
        SensorConverter.get_dims('Nonexistent Sensor 12345')
        assert False, "Should raise ValueError for unknown sensor"
    except ValueError:
        pass

    # Error handling: Vidicon tube calculation
    # '1/2.45"' does not exist in the dict,
    # but it should be computed and fit between '1/2.4"' and '1/2.5"' (which do exist)
    w_24, h_24, d_24 = SensorConverter.get_dims('1/2.4"')
    w_calc, h_calc, d_calc = SensorConverter.get_dims('1/2.45"')
    w_25, h_25, d_25 = SensorConverter.get_dims('1/2.5"')

    assert w_25 < w_calc < w_24 and h_25 < h_calc < h_24 and d_25 < d_calc < d_24

    print("✓ test_sensor_lookup passed")


def test_basic_rig_mechanics():
    """
    Tests fundamental matrix calculation, rig synchronization, and origin checks.
    """

    shared_intrinsics = Intrinsics.from_specs(
        image_size=(1440, 1080),
        focal=60.0,
        pixel_pitch=3.45,
        distortion_model="standard"
    )

    # Current file stores cam-to-world extrinsics
    extrinsics_avocado = Extrinsics(
        rvec=[0.4301203489303589, 0.920303463935852, 2.230408191680908],
        tvec=[-111.87787628173828, -106.43875122070312, 48.31977081298828],
        convention='c2w')

    extrinsics_coconut = Extrinsics(
        rvec=[0.48679471015930176, -0.44396138191223145, -1.7576388120651245],
        tvec=[120.30355834960938, -11.070271492004395, 6.551997661590576],
        convention='c2w')

    extrinsics_strawberry = Extrinsics(
        rvec=[-2.48364685830893e-5, 0.00034166444675065577, 6.721718818880618e-5],
        tvec=[-0.036819376051425934, 0.023331880569458008, 0.01705770753324032],
        convention='c2w')

    extrinsics_banana = Extrinsics(
        rvec=[0.8404622673988342, 0.8451748490333557, 1.474045753479004],
        tvec=[-173.1128692626953, -7.129753112792969, 101.61475372314453],
        convention='c2w')

    extrinsics_blueberry = Extrinsics(
        rvec=[0.668026328086853, 0.29980602860450745, 0.9574823379516602],
        tvec=[-104.19528198242188, 76.50973510742188, 41.022178649902344],
        convention='c2w')

    avocado = CameraModel(shared_intrinsics.copy(), extrinsics_avocado, name='avocado')
    coconut = CameraModel(shared_intrinsics.copy(), extrinsics_coconut, name='coconut')
    strawberry = CameraModel(shared_intrinsics.copy(), extrinsics_strawberry, name='strawberry')
    banana = CameraModel(shared_intrinsics.copy(), extrinsics_banana, name='banana')
    blueberry = CameraModel(shared_intrinsics.copy(), extrinsics_blueberry, name='blueberry')

    # Fundamental matrix consistency
    # F_ab should be transpose of F_ba
    # x_b.T @ F_ab @ x_a = 0
    assert xp.allclose(avocado.F_with(coconut), coconut.F_with(avocado).T)

    # Origin check
    # Strawberry was defined with essentially 0 translation/rotation
    origin = strawberry
    assert np.all(np.abs(origin.pos - [0.0, 0.0, 0.0]) < 0.05)
    assert np.all(np.degrees(np.abs(origin.rvec - [0.0, 0.0, 0.0])) < 0.05)

    # Rig sync
    rig = CameraRig([avocado, coconut, strawberry, banana, blueberry])

    rig.save('example.toml')

    # These should be pass through
    name_key = 'avocado'
    idx_key = 2
    idx_returned = rig.get_index(idx_key)
    name_returned = rig.get_name(name_key)

    assert name_key == name_returned and idx_key == idx_returned

    # Round trip of camera name / index
    idx = rig.get_index('avocado')

    assert(rig.get_name(idx) == 'avocado' and rig[idx].name == 'avocado')

    # Save test using tempfile
    with tempfile.NamedTemporaryFile(suffix='.toml', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        rig.save(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Check sync functionality: modifying the rig wrapper should update underlying cameras
    for cam in rig:
        cam.f = 1000.0

    assert (avocado.f == 1000 and blueberry.fy == 1000)

    # Independence check: modifying a copy of one camera should not touch the rig
    strawberry_clone = strawberry.copy()
    strawberry_clone.intrinsics = shared_intrinsics.copy()  # reset intrinsics

    # The rig should still have the old value (1000.0)
    assert (rig['strawberry'].K[0, 0] == 1000.0)

    # The clone should have the new value
    assert (strawberry_clone.K[0, 0] > 17000.0)

    # Now modifying a camera directly *should* update the rig
    strawberry.intrinsics = shared_intrinsics.copy()
    assert (rig['strawberry'].K[0, 0] == shared_intrinsics.K[0, 0])

    print("✓ test_basic_rig_mechanics passed")


# Some math and coordinates tests

def test_operator_matmul_extrinsics():
    """Test @ operator for Extrinsics composition and point transformation."""

    # Composition (T_total = T_2 @ T_1)
    # T1: Shift X by 10
    T1 = Extrinsics(tvec=[10, 0, 0])
    # T2: Shift Y by 20
    T2 = Extrinsics(tvec=[0, 20, 0])

    T_composed = T2 @ T1

    # Apply T1 (move frame right), then T2 (move frame down)
    expected_t = xp.array([10.0, 20.0, 0.0])
    assert xp.allclose(T_composed.tvec, expected_t), "Extrinsics composition failed"

    # Non-commutative check
    # Rotation 90 deg Z
    R_90 = Extrinsics(rvec=[0, 0, np.pi / 2])
    # Translation X 10
    T_x = Extrinsics(tvec=[10, 0, 0])

    # Rotate then Translate vs Translate then Rotate
    res1 = T_x @ R_90
    res2 = R_90 @ T_x

    assert not xp.allclose(res1.T, res2.T), "Extrinsics composition should be non-commutative"

    # Composition with raw matrix
    mat_shift_z = xp.eye(4)
    mat_shift_z[2, 3] = 50.0
    T_composed_mat = T1 @ mat_shift_z
    assert xp.allclose(T_composed_mat.tvec, [10, 0, 50]), "Extrinsics @ Matrix failed"

    # Point transformation (P_cam = T @ P_world)
    # Camera is at x=10 (tvec = [-10, 0, 0] for w2c)
    cam_ex = Extrinsics(tvec=[-10, 0, 0])
    point_world = xp.array([10.0, 5.0, 2.0])
    point_cam = cam_ex @ point_world
    assert xp.allclose(point_cam, [0.0, 5.0, 2.0]), "Point transformation failed"

    print("✓ test_operator_matmul_extrinsics passed")


def test_operator_matmul_cameramodel():
    """Test @ operator for CameraModel (Projection and Transformation)."""

    K = [
        [100.0, 0.0, 500.0],
        [0.0, 100.0, 500.0],
        [0.0, 0.0, 1.0]
    ]
    intr = Intrinsics(K=K, image_size=(1000, 1000))

    # Camera at origin looking down +Z (OpenCV convention)
    cam = CameraModel(intr, Extrinsics(tvec=[0, 0, 0]))

    # Projection (cam @ point)
    # Point at (0, 0, 100). Should project to principal point (500, 500)
    p_center = xp.array([0.0, 0.0, 100.0])
    uv_center = cam @ p_center
    assert xp.allclose(uv_center, [500, 500]), "Projection to center failed"

    # Point at (100, 100, 100). x/z = 1. u = f*1 + cx = 100+500 = 600
    p_corner = xp.array([100.0, 100.0, 100.0])
    uv_corner = cam @ p_corner
    assert xp.allclose(uv_corner, [600, 600]), f"Projection to corner failed. Got {uv_corner}"

    # NaN masking
    # Point behind camera (z = -100)
    p_behind = xp.array([0.0, 0.0, -100.0])
    uv_behind = cam @ p_behind
    assert xp.all(xp.isnan(uv_behind)), "Points behind camera should be NaN"

    # Transformation (cam @ T)
    # Move camera to x=50.
    shift = Extrinsics(tvec=[-50, 0, 0])  # w2c shift means camera moves +50 in world
    moved_cam = cam @ shift

    assert xp.allclose(moved_cam.tvec, [-50, 0, 0])

    print("✓ test_operator_matmul_cameramodel passed")


def test_extrinsics_math():
    """Test mathematical properties like Inverse."""

    # Create random transform
    T = Extrinsics(rvec=[0.1, 0.2, 0.3], tvec=[10, -5, 20])

    # Test Inverse
    T_inv = T.inverse()

    # T @ T_inv should be Identity
    Identity = T @ T_inv
    assert xp.allclose(Identity.T, xp.eye(4), atol=1e-6), "Inverse calculation failed"

    # Double inverse should be original
    assert xp.allclose(T_inv.inverse().T, T.T), "Double inverse failed"

    print("✓ test_extrinsics_math passed")


def test_coordinate_systems():
    """Test OpenGL/NeRF coordinate system conversions."""

    # Identity in OpenCV (X-R, Y-D, Z-F)
    T_cv = xp.eye(4)
    ext = Extrinsics(T=T_cv)

    # Convert to OpenGL (X-R, Y-U, Z-B)
    # This involves a 180 deg rotation around X.
    # Diagonal should become [1, -1, -1, 1]
    new_ext = ext.to_coordinate_system('opengl')

    expected_diag = xp.array([1.0, -1.0, -1.0, 1.0])
    assert xp.allclose(xp.diag(new_ext.T), expected_diag), "Conversion to OpenGL incorrect"

    # Load from OpenGL
    # If we load that matrix back specifying it is opengl, we should get identity internal
    ext_loaded = Extrinsics.from_coordinate_system(new_ext.T, source='opengl')
    assert xp.allclose(ext_loaded.T, xp.eye(4)), "Round trip from_format(opengl) failed"

    # NeRF/Blender c2w Handling
    # NeRF usually gives c2w matrices
    # Let's say camera is at [10, 0, 0] in world coords
    # In OpenGL c2w: R=identity (looking down -Z), t=[10, 0, 0]
    c2w_gl = xp.eye(4)
    c2w_gl[0, 3] = 10.0

    # Load this specifying it is 'c2w' convention
    ext_nerf = Extrinsics.from_coordinate_system(c2w_gl, source='nerf', convention='c2w')

    # Internally (OpenCV w2c), this should be:
    # - Invert c2w_gl -> w2c_gl (pos becomes [-10, 0, 0])
    # - Convert w2c_gl -> w2c_cv (flip Y/Z axes)

    # Check position: internal position (camera center) should be [10, 0, 0]
    assert xp.allclose(ext_nerf.tvec_c2w, [10, 0, 0]), "NeRF c2w position loading failed"

    # Check internal w2c matrix logic
    # w2c_gl would be [I | -10]
    # Flip Y/Z -> [1, -1, -1] scaling on rows
    # Result tvec should be [-10, 0, 0]
    assert xp.allclose(ext_nerf.tvec, [-10, 0, 0])

    # R internal should be diag(1, -1, -1) relative to identity
    assert xp.allclose(xp.diag(ext_nerf.R), [1, -1, -1]), "NeRF c2w rotation loading failed"

    print("✓ test_coordinate_systems passed")


def test_resolution_scaling():
    """Test scaling and resizing of intrinsics."""

    # 1000x500 image, f=1000, cx=500, cy=250
    intr = Intrinsics.from_specs((1000, 500), focal=50, sensor=(50, 25))
    # Note: focal=50mm, sensor width=50mm -> fx = 1000px
    assert intr.fx == 1000.0

    # Scale factor (downsample by half)
    scaled = intr.rescale(0.5)

    assert scaled.width == 500
    assert scaled.height == 250
    assert scaled.fx == 500.0
    assert scaled.cx == 250.0
    assert scaled.cy == 125.0
    # Distortion should be identical
    assert xp.allclose(scaled.D, intr.D)

    # Resize (stretch)
    # Resize 1000x500 -> 1000x1000 (stretch Y by 2x)
    resized = intr.resize((1000, 1000))

    assert resized.width == 1000
    assert resized.height == 1000

    # X should be same
    assert resized.fx == 1000.0
    assert resized.cx == 500.0

    # Y should be doubled
    assert resized.fy == 2000.0
    assert resized.cy == 500.0

    # CameraModel Wrapper
    cam = CameraModel(intr, Extrinsics())
    cam_small = cam.rescale(0.1)
    assert cam_small.width == 100

    print("✓ test_resolution_scaling passed")


## Thread safety tests

def test_concurrent_camera_modifications():
    """Test that concurrent writes to a single CameraModel don't corrupt state."""

    intrinsics = Intrinsics.from_specs(
        image_size=(1920, 1080),
        focal=50.0,
        pixel_pitch=3.45,
    )
    extrinsics = Extrinsics(rvec=[0, 0, 0], tvec=[0, 0, 100])
    cam = CameraModel(intrinsics, extrinsics, name='test_cam')

    n_iterations = 500
    errors = []

    def writer_fx(thread_id):
        for i in range(n_iterations):
            try:
                cam.fx = 500 + thread_id * 100 + i * 0.1
            except Exception as e:
                errors.append(f"writer_fx {thread_id}: {e}")

    def writer_fy(thread_id):
        for i in range(n_iterations):
            try:
                cam.fy = 600 + thread_id * 100 + i * 0.1
            except Exception as e:
                errors.append(f"writer_fy {thread_id}: {e}")

    def writer_tvec(thread_id):
        for i in range(n_iterations):
            try:
                cam.tvec = [i, thread_id, 100]
            except Exception as e:
                errors.append(f"writer_tvec {thread_id}: {e}")

    def reader():
        for _ in range(n_iterations):
            try:
                _ = cam.P  # Triggers _check_updates
                _ = cam.K
                _ = cam.T
            except Exception as e:
                errors.append(f"reader: {e}")

    threads = [
        threading.Thread(target=writer_fx, args=(0,)),
        threading.Thread(target=writer_fx, args=(1,)),
        threading.Thread(target=writer_fy, args=(0,)),
        threading.Thread(target=writer_tvec, args=(0,)),
        threading.Thread(target=reader),
        threading.Thread(target=reader),
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0, f"Errors during concurrent access: {errors}"

    # Verify K matrix is still valid (3x3, reasonable values)
    K = cam.K
    assert K.shape == (3, 3)
    assert K[2, 2] == 1.0

    print("✓ test_concurrent_camera_modifications passed")


def test_concurrent_rig_access():
    """Test concurrent reads and writes to CameraRig."""

    def make_cam(name, tx):
        intr = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)
        extr = Extrinsics(rvec=[0, 0, 0], tvec=[tx, 0, 100])
        return CameraModel(intr, extr, name=name)

    rig = CameraRig([make_cam(f'cam_{i}', i * 10) for i in range(5)])

    n_iterations = 200
    errors = []

    def modifier(thread_id):
        for i in range(n_iterations):
            try:
                idx = i % len(rig)
                rig[idx].fx = 500 + thread_id + i
            except Exception as e:
                errors.append(f"modifier {thread_id}: {e}")

    def reader(thread_id):
        for i in range(n_iterations):
            try:
                _ = rig.K
                _ = rig.T
                _ = rig.centers
                for cam in rig:
                    _ = cam.name
            except Exception as e:
                errors.append(f"reader {thread_id}: {e}")

    def adder_remover():
        for i in range(50):
            try:
                new_cam = make_cam(f'dynamic_{i}', 1000 + i)
                rig.add_camera(new_cam)
                time.sleep(0.001)
                rig.remove_camera(f'dynamic_{i}')
            except Exception as e:
                errors.append(f"adder_remover: {e}")

    threads = [
        threading.Thread(target=modifier, args=(0,)),
        threading.Thread(target=modifier, args=(1,)),
        threading.Thread(target=reader, args=(0,)),
        threading.Thread(target=reader, args=(1,)),
        threading.Thread(target=adder_remover),
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0, f"Errors during concurrent rig access: {errors}"
    assert len(rig) == 5  # Should be back to original count

    print("✓ test_concurrent_rig_access passed")


def test_batch_operations_with_locked():
    """Test that the locked() context manager provides atomic batch updates."""

    intrinsics = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)
    extrinsics = Extrinsics(rvec=[0, 0, 0], tvec=[0, 0, 100])
    cam = CameraModel(intrinsics, extrinsics, name='batch_test')

    results = []

    def batch_writer():
        with cam.locked():
            cam.fx = 1000
            cam.fy = 1000
            cam.cx = 960
            cam.cy = 540
            time.sleep(0.01)  # Simulate some work while holding lock

    def reader():
        # Try to read multiple times during the batch write
        for _ in range(20):
            fx = cam.fx
            fy = cam.fy
            # If locked() works, we should never see fx=1000 with fy!=1000
            if fx == 1000:
                results.append(fy == 1000)
            time.sleep(0.001)

    t_writer = threading.Thread(target=batch_writer)
    t_reader = threading.Thread(target=reader)

    t_writer.start()
    t_reader.start()

    t_writer.join()
    t_reader.join()

    # All reads where fx==1000 should also have fy==1000 (atomic batch)
    if results:
        assert all(results), "Batch operation was not atomic"

    print("✓ test_batch_operations_with_locked passed")


def test_version_increments_thread_safe():
    """Test that version increments correctly under concurrent modifications."""

    intrinsics = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)

    n_threads = 4
    n_iterations = 250

    def modifier(thread_id):
        for i in range(n_iterations):
            intrinsics.fx = 500 + thread_id + i

    initial_version = intrinsics.version

    threads = [threading.Thread(target=modifier, args=(i,)) for i in range(n_threads)]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    final_version = intrinsics.version
    expected_increments = n_threads * n_iterations
    actual_increments = final_version - initial_version

    # With proper locking, we should have exactly the expected number of increments
    assert actual_increments == expected_increments, \
        f"Version mismatch: expected {expected_increments} increments, got {actual_increments}"

    print("✓ test_version_increments_thread_safe passed")


def test_no_deadlock_nested_access():
    """Test that nested CameraModel -> Intrinsics/Extrinsics access doesn't deadlock."""

    intrinsics = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)
    extrinsics = Extrinsics(rvec=[0, 0, 0], tvec=[0, 0, 100])
    cam = CameraModel(intrinsics, extrinsics, name='deadlock_test')

    completed = []

    def nested_operations(thread_id):
        for _ in range(100):
            # These operations acquire CameraModel lock, then Intrinsics/Extrinsics lock
            cam.fx = 500 + thread_id
            cam.tvec = [thread_id, 0, 100]
            _ = cam.P
            _ = cam.intrinsics.K
            _ = cam.extrinsics.T
        completed.append(thread_id)

    threads = [threading.Thread(target=nested_operations, args=(i,)) for i in range(4)]

    for t in threads:
        t.start()

    # Use timeout to detect deadlock
    for t in threads:
        t.join(timeout=5.0)
        if t.is_alive():
            raise AssertionError("Deadlock detected - thread did not complete within timeout")

    assert len(completed) == 4

    print("✓ test_no_deadlock_nested_access passed")


## Version tracking tests

def test_granular_version_tracking_intrinsics():
    """Test that Intrinsics tracks K and D versions separately."""

    intrinsics = Intrinsics.from_specs(
        image_size=(1920, 1080),
        focal=50.0,
        pixel_pitch=3.45,
    )

    initial_K_ver = intrinsics._K_version
    initial_D_ver = intrinsics._D_version

    # Modify K only
    intrinsics.fx = 1000
    assert intrinsics._K_version == initial_K_ver + 1, "_K_version should increment when fx changes"
    assert intrinsics._D_version == initial_D_ver, "_D_version should not change when fx changes"

    intrinsics.fy = 1000
    assert intrinsics._K_version == initial_K_ver + 2, "_K_version should increment when fy changes"
    assert intrinsics._D_version == initial_D_ver, "_D_version should not change when fy changes"

    intrinsics.cx = 960
    assert intrinsics._K_version == initial_K_ver + 3, "_K_version should increment when cx changes"

    intrinsics.cy = 540
    assert intrinsics._K_version == initial_K_ver + 4, "_K_version should increment when cy changes"

    # Modify D only
    K_ver_before_D = intrinsics._K_version
    intrinsics.D = [0.1, 0.2, 0.0, 0.0, 0.01]
    assert intrinsics._D_version == initial_D_ver + 1, "_D_version should increment when D changes"
    assert intrinsics._K_version == K_ver_before_D, "_K_version should not change when D changes"

    print("✓ test_granular_version_tracking_intrinsics passed")


def test_granular_version_tracking_camera_model():
    """Test that CameraModel detects changes correctly via version tracking."""

    intrinsics = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)
    extrinsics = Extrinsics(rvec=[0, 0, 0], tvec=[0, 0, 100])
    cam = CameraModel(intrinsics, extrinsics, name='test')

    # Initial sync
    _ = cam.P

    # Modify K via intrinsics directly (bypasses CameraModel's auto-sync)
    cam.intrinsics.fx = 1000
    K_changed, D_changed, T_changed = cam._check_updates()
    assert K_changed, "K_changed should be True after fx modification"
    assert not D_changed, "D_changed should be False after fx modification"
    assert not T_changed, "T_changed should be False after fx modification"

    # Modify D via intrinsics directly
    cam.intrinsics.D = [0.1, 0.2, 0.0, 0.0, 0.01]
    K_changed, D_changed, T_changed = cam._check_updates()
    assert not K_changed, "K_changed should be False after D modification"
    assert D_changed, "D_changed should be True after D modification"
    assert not T_changed, "T_changed should be False after D modification"

    # Modify T via extrinsics directly
    cam.extrinsics.tvec = [10, 20, 100]
    K_changed, D_changed, T_changed = cam._check_updates()
    assert not K_changed, "K_changed should be False after tvec modification"
    assert not D_changed, "D_changed should be False after tvec modification"
    assert T_changed, "T_changed should be True after tvec modification"

    print("✓ test_granular_version_tracking_camera_model passed")


def test_rig_selective_cache_update():
    """Test that CameraRig only updates relevant caches when specific properties change."""

    def make_cam(name, tx):
        intr = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)
        extr = Extrinsics(rvec=[0, 0, 0], tvec=[tx, 0, 100])
        return CameraModel(intr, extr, name=name)

    rig = CameraRig([make_cam(f'cam_{i}', i * 10) for i in range(3)])

    # Force initial sync
    _ = rig.K
    _ = rig.F

    # Capture initial F matrix
    F_before = xp.copy(rig.F)
    K_before = xp.copy(rig.K)
    T_before = xp.copy(rig.T)

    # Change only D on camera 0
    rig[0].intrinsics.D = [0.5, -0.2, 0.0, 0.0, 0.1]

    # Trigger sync
    _ = rig.D

    # F should NOT have changed (D doesn't affect F)
    assert xp.allclose(rig.F, F_before), "F matrix should not change when only D changes"

    # K should NOT have changed
    assert xp.allclose(rig.K, K_before), "K stack should not change when only D changes"

    # T should NOT have changed
    assert xp.allclose(rig.T, T_before), "T stack should not change when only D changes"

    print("✓ test_rig_selective_cache_update passed")


def test_rig_F_updates_on_K_change():
    """Test that F matrix updates when K changes."""

    def make_cam(name, tx, ty=0):
        intr = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)
        extr = Extrinsics(rvec=[0, 0, 0], tvec=[tx, ty, 100])
        return CameraModel(intr, extr, name=name)

    # Add Y offset to cam_1 to ensure F depends on all K components
    rig = CameraRig([
        make_cam('cam_0', tx=0, ty=0),
        make_cam('cam_1', tx=50, ty=20),
        make_cam('cam_2', tx=100, ty=0),
    ])

    # Force initial sync
    F_before = xp.copy(rig.F)

    # Change K on camera 1
    rig[1].fx = 2000

    # Trigger sync and get new F
    F_after = rig.F

    # F should have changed
    assert not xp.allclose(F_after, F_before), "F matrix should change when K changes"

    # Only rows/cols involving camera 1 should differ
    # F[0,0] is self-relation, should still be zeros
    assert xp.allclose(F_after[0, 0], F_before[0, 0]), "F[0,0] should not change"
    assert xp.allclose(F_after[2, 2], F_before[2, 2]), "F[2,2] should not change"

    # F[0,2] and F[2,0] don't involve camera 1, should not change
    assert xp.allclose(F_after[0, 2], F_before[0, 2]), "F[0,2] should not change (doesn't involve cam 1)"
    assert xp.allclose(F_after[2, 0], F_before[2, 0]), "F[2,0] should not change (doesn't involve cam 1)"

    # F[1,:] and F[:,1] should have changed
    assert not xp.allclose(F_after[1, 0], F_before[1, 0]), "F[1,0] should change"
    assert not xp.allclose(F_after[0, 1], F_before[0, 1]), "F[0,1] should change"

    print("✓ test_rig_F_updates_on_K_change passed")


def test_rig_F_updates_on_T_change():
    """Test that F matrix updates when T changes."""

    def make_cam(name, tx):
        intr = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)
        extr = Extrinsics(rvec=[0, 0, 0], tvec=[tx, 0, 100])
        return CameraModel(intr, extr, name=name)

    rig = CameraRig([make_cam(f'cam_{i}', i * 50) for i in range(3)])

    F_before = xp.copy(rig.F)

    # Change T on camera 2
    rig[2].tvec = [200, 50, 150]

    F_after = rig.F

    assert not xp.allclose(F_after, F_before), "F matrix should change when T changes"

    # F[0,1] and F[1,0] don't involve camera 2, should not change
    assert xp.allclose(F_after[0, 1], F_before[0, 1]), "F[0,1] should not change (doesn't involve cam 2)"
    assert xp.allclose(F_after[1, 0], F_before[1, 0]), "F[1,0] should not change (doesn't involve cam 2)"

    print("✓ test_rig_F_updates_on_T_change passed")


def test_rig_init_duplicate_instances():
    """
    Test that initializing a rig with the exact same object twice
    results in a warning and the duplicate being ignored.
    """
    intr = Intrinsics.from_specs((100, 100), focal=10, sensor='Full frame')
    ext = Extrinsics()
    cam = CameraModel(intr, ext, name="unique_cam")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        # Pass the same instance twice
        rig = CameraRig([cam, cam])

        # Check that a warning was issued
        assert len(w) > 0, "No warning issued for duplicate camera in init"
        assert "Duplicate camera instance" in str(w[0].message)

        # Check that the rig only accepted one
        assert len(rig) == 1, f"Rig should have 1 camera, got {len(rig)}"
        assert rig[0] is cam

    print("✓ test_rig_init_duplicate_instances passed")


def test_rig_add_duplicate_instance():
    """
    Test that adding a camera instance that is already in the rig
    results in a warning and no change.
    """
    intr = Intrinsics.from_specs((100, 100), focal=10, sensor='Full frame')
    ext = Extrinsics()
    cam = CameraModel(intr, ext, name="unique_cam")

    rig = CameraRig([cam])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        # Try to add the same instance again
        rig.add_camera(cam)

        # Check warning
        assert len(w) > 0, "No warning issued for duplicate camera in add_camera"
        assert "already in the rig" in str(w[0].message)

        # Check length
        assert len(rig) == 1

    print("✓ test_rig_add_duplicate_instance passed")


def test_rig_name_collision_renaming():
    """
    Test that distinct camera objects with the same name are automatically renamed.
    """
    intr = Intrinsics.from_specs((100, 100), focal=10, sensor='Full frame')
    ext = Extrinsics()

    # Two distinct objects, same name
    c1 = CameraModel(intr.copy(), ext.copy(), name="stereo_cam")
    c2 = CameraModel(intr.copy(), ext.copy(), name="stereo_cam")

    # Test via __init__
    rig = CameraRig([c1, c2])

    assert len(rig) == 2
    # The first one usually keeps the name, the second gets a suffix
    assert rig[0].name == "stereo_cam"
    assert rig[1].name != "stereo_cam"
    assert "stereo_cam" in rig[1].name  # Should be something like stereo_cam_1

    # Test via add_camera
    c3 = CameraModel(intr.copy(), ext.copy(), name="stereo_cam")
    rig.add_camera(c3)

    assert len(rig) == 3
    assert rig[2].name != "stereo_cam"
    assert rig[2].name != rig[1].name  # Should ensure uniqueness against all existing

    print("✓ test_rig_name_collision_renaming passed")


def test_transform_logic():
    """
    Test the rigid transformation logic: T_new = T_old @ M.
    Interpretation: M is the transform from *new* 'world' to old 'world'.
    """

    # Initial state: Camera at World (0, 0, 0) facing +Z (OpenCV style)
    # T_w2c is Identity
    cam = CameraModel(
        Intrinsics.from_specs((100, 100), 10, sensor='Full frame'),
        Extrinsics(tvec=[0, 0, 0])
    )

    # We want to move the origin to X=10
    # So the 'old origin' (where the camera is) is now at X=-10 in the new frame
    # M (new -> old) must represent a translation of +10 along X
    # P_old = P_new + 10  =>  P_new = P_old - 10

    M = xp.eye(4)
    M[0, 3] = 10.0  # translation +10 X

    # Test in-place transform
    cam.transform(M)

    # Camera was at 0. Now it should be at -10 relative to new origin.
    # T_w2c acts on points: P_cam = T * P_new.
    # P_new(0) = -10. T * (-10) should be 0 (since camera is physically there).
    # Check tvec_c2w (Camera Center in World coords)
    assert xp.allclose(cam.tvec_c2w, [-10, 0, 0])

    # Test __matmul__ operator (new object)
    # Reset
    cam = CameraModel(
        Intrinsics.from_specs((100, 100), 10, sensor='Full frame'),
        Extrinsics(tvec=[0, 0, 0])
    )

    # Apply same transform via operator
    new_cam = cam @ M

    assert xp.allclose(new_cam.tvec_c2w, [-10, 0, 0])
    # Original should be untouched
    assert xp.allclose(cam.tvec_c2w, [0, 0, 0])

    print("✓ test_transform_logic passed")


def test_rig_convergent_vs_divergent():
    """Verify that is_convergent and depths adapt to rig geometry."""
    intr = Intrinsics.from_specs((640, 480), 50, sensor='Full frame')

    # Convergent: two cameras facing each other (inward)
    c1 = CameraModel(intr.copy(), Extrinsics(tvec=[0, 0, 100]))  # at Z=-100, looking +Z
    R_180_Y = xp.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    c2 = CameraModel(intr.copy(), Extrinsics(R=R_180_Y.T, tvec=[0, 0, 100]))  # at Z=+100, looking -Z
    rig_in = CameraRig([c1, c2])

    assert rig_in.is_convergent is True
    # Depth should be 100 (distance to intersection at 0,0,0)
    assert xp.allclose(rig_in.depths, 100.0, atol=1e-3)

    # Divergent: two cameras facing away from each other
    c3 = CameraModel(intr.copy(), Extrinsics(tvec=[0, 0, -100]))  # at Z=+100, looking +Z
    c4 = CameraModel(intr.copy(), Extrinsics(R=R_180_Y.T, tvec=[0, 0, -100]))  # at Z=-100, looking -Z
    rig_out = CameraRig([c3, c4])

    assert rig_out.is_convergent is False

    print("✓ test_rig_convergent_vs_divergent passed")


def test_rig_set_origin():
    """
    Test setting the rig origin to a camera, a coordinate, or the scene center.
    Also verifies that the Rig lazy-sync mechanism works after transforms.
    """

    intr = Intrinsics.from_specs((1000, 1000), 10.0, sensor='Full frame')

    # Cam A at [10, 0, 0]
    # Cam B at [20, 0, 0]
    # Look-at point (intersection) at [15, 0, 100]

    # To look at [15, 0, 100], cams need rotation.
    # For simplicity, let's keep rotation identity (looking +Z)
    # and just place "scene center" at [15, 0, 100] manually for the test logic.

    cA = CameraModel(intr.copy(), Extrinsics(tvec=[10, 0, 0], convention='c2w'), name="A")  # x=10 in world coords
    cB = CameraModel(intr.copy(), Extrinsics(tvec=[20, 0, 0], convention='c2w'), name="B")  # x=20 in world coords

    rig = CameraRig([cA, cB])

    # Set origin to Camera A (anchor mode)
    rig.set_origin("A")

    # Cam A should now be at [0, 0, 0] (Identity)
    assert xp.allclose(rig['A'].tvec_c2w, [0, 0, 0])
    assert xp.allclose(rig['A'].T, xp.eye(4))

    assert rig.metadata['origin'] == 'camera:A'

    # Cam B should maintain relative distance (was +10 from A, should still be +10)
    assert xp.allclose(rig['B'].tvec_c2w, [10, 0, 0])

    # Verify stack sync: rig.T should reflect the new values immediately
    assert xp.allclose(rig.T[0], xp.eye(4))

    # Set origin to scene center
    # Since these cameras are parallel, it should fallback to the centroid
    rig.set_origin()
    assert rig.metadata['origin'] == 'centroid'

    # Rig should be centered (A at -5, B at +5)
    assert xp.allclose(rig['A'].x + rig['B'].x, 0, atol=1e-5)

    # Verify centers are still symmetric
    c1 = rig['A'].tvec_c2w
    c2 = rig['B'].tvec_c2w
    assert xp.allclose(c1 + c2, [0, 0, 0], atol=1e-5)  # sum should be 0 if symmetric

    # Set origin to vector
    cA = CameraModel(intr.copy(), Extrinsics(tvec=[10, 0, 0], convention='c2w'), name="A")
    cB = CameraModel(intr.copy(), Extrinsics(tvec=[20, 0, 0], convention='c2w'), name="B")
    rig = CameraRig([cA, cB])

    # Move origin to [10, 0, 0]
    # A is at [10, 0, 0], so should become [0, 0, 0]
    rig.set_origin([10, 0, 0])

    assert xp.allclose(rig['A'].tvec_c2w, [0, 0, 0], atol=1e-6)
    assert xp.allclose(rig['B'].tvec_c2w, [10, 0, 0], atol=1e-6)

    print("✓ test_rig_set_origin passed")


def test_no_unnecessary_P_recomputation():
    """Test that P matrix is not recomputed when only D changes."""

    intrinsics = Intrinsics.from_specs(image_size=(1920, 1080), focal=50.0, pixel_pitch=3.45)
    extrinsics = Extrinsics(rvec=[0, 0, 0], tvec=[0, 0, 100])
    cam = CameraModel(intrinsics, extrinsics, name='test')

    # Get initial P
    P_before = cam.P
    P_id_before = id(cam._P)

    # Change D
    cam.intrinsics.D = [0.1, 0.2, 0.0, 0.0, 0.01]

    # Access P again
    P_after = cam.P
    P_id_after = id(cam._P)

    # P should be the exact same object (not recomputed)
    assert P_id_before == P_id_after, "P should not be recomputed when only D changes"
    assert xp.array_equal(P_before, P_after), "P values should be identical"

    print("✓ test_no_unnecessary_P_recomputation passed")


## IO Tests

def test_io_intrinsics_simple():
    """Test saving and loading a standalone Intrinsics object."""

    intr = Intrinsics.from_specs(
        image_size=(1920, 1080),
        focal=50.0,
        pixel_pitch=3.45,
        metadata={'sensor': 'IMX219'}
    )

    with tempfile.NamedTemporaryFile(suffix='.toml', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        intr.save(tmp_path)

        # Load back
        loaded = Intrinsics.load(tmp_path)

        assert xp.allclose(intr.K, loaded.K), "Intrinsics K mismatch after IO"
        assert intr.width == loaded.width, "Width mismatch"
        assert intr.height == loaded.height, "Height mismatch"
        assert loaded.metadata['sensor'] == 'IMX219', "Metadata mismatch"

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print("✓ test_io_intrinsics_simple passed")


def test_io_cameramodel_nested():
    """Test saving a CameraModel (which nests intrinsics/extrinsics)."""

    intr = Intrinsics.from_specs(image_size=(640, 480), sensor='Full frame', focal=35.0)
    extr = Extrinsics(rvec=[0.1, 0.2, 0.3], tvec=[10, 20, 30])
    cam = CameraModel(intr, extr, name="io_test_cam", metadata={"type": "thermal"})

    with tempfile.NamedTemporaryFile(suffix='.toml', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        cam.save(tmp_path)

        loaded = CameraModel.load(tmp_path)

        assert loaded.name == "io_test_cam"
        assert xp.allclose(loaded.tvec, [10, 20, 30])
        assert xp.allclose(loaded.rvec, [0.1, 0.2, 0.3])
        assert loaded.width == 640
        assert loaded.metadata['type'] == 'thermal'

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print("✓ test_io_cameramodel_nested passed")


def test_io_rig_full():
    """Test saving and loading a full CameraRig."""

    c1 = CameraModel(
        Intrinsics.from_specs((100, 100), 10, sensor='Full frame'),
        Extrinsics(tvec=[0, 0, 0]),
        name="left"
    )
    c2 = CameraModel(
        Intrinsics.from_specs((100, 100), 10, sensor='Full frame'),
        Extrinsics(tvec=[10, 0, 0]),
        name="right"
    )

    rig = CameraRig([c1, c2], metadata={"baseline": 10.0})

    with tempfile.NamedTemporaryFile(suffix='.toml', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        rig.save(tmp_path)

        loaded_rig = CameraRig.load(tmp_path)

        assert len(loaded_rig) == 2
        assert loaded_rig['left'].name == 'left'
        assert loaded_rig['right'].name == 'right'
        assert xp.allclose(loaded_rig['right'].tvec, [10, 0, 0])
        assert loaded_rig.metadata['baseline'] == 10.0

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print("✓ test_io_rig_full passed")


def test_io_partial_loading():
    """Test loading just one component from a full Rig file."""

    c1 = CameraModel(Intrinsics.from_specs((100, 100), 10, sensor='Full frame'), Extrinsics(tvec=[0, 0, 0]), name="cam_1")
    c2 = CameraModel(Intrinsics.from_specs((200, 200), 20, sensor='Full frame'), Extrinsics(tvec=[1, 0, 0]), name="cam_2")
    rig = CameraRig([c1, c2])

    with tempfile.NamedTemporaryFile(suffix='.toml', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        rig.save(tmp_path)

        # Try loading just 'cam_2' as a CameraModel
        cam_2 = CameraModel.load(tmp_path, camera_name="cam_2")
        assert cam_2.name == "cam_2"
        assert cam_2.width == 200

        # Try loading just intrinsics of 'cam_2'
        intr_2 = Intrinsics.load(tmp_path, camera_name="cam_2")
        assert np.allclose(intr_2.fx, c2.fx)

        # Error handling
        try:
            CameraModel.load(tmp_path, camera_name="non_existent")
            assert False, "Should have raised KeyError"
        except KeyError:
            pass

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print("✓ test_io_partial_loading passed")


## Geometry & Projection Tests

def test_cameramodel_projection_roundtrip():
    """Test project() and unproject() consistency on a single camera."""

    # Setup Camera: 1000x1000, f=500, cx=500, cy=500
    # Located at origin, looking down +Z
    intr = Intrinsics.from_specs((1000, 1000), focal=50.0, sensor=(100, 100))  # 1px = 1mm for simple math
    # f_px = 50 / (100/1000) = 500
    assert intr.fx == 500.0

    cam = CameraModel(intr, Extrinsics())  # Identity pose

    # Define 3D point directly in front
    P_world = xp.array([0.0, 0.0, 10.0])  # 10 units away on Z axis

    # Project
    uv = cam.project(P_world)

    assert xp.all(xp.isfinite(uv)), "Point should be visible"
    assert xp.allclose(uv, [500.0, 500.0]), f"Center projection failed. Got {uv}"

    # Define 3D point off-center
    # X=10, Z=10 -> x/z = 1 -> u = 500*1 + 500 = 1000
    P_corner = xp.array([10.0, 10.0, 10.0])
    uv_corner = cam.project(P_corner)

    assert xp.allclose(uv_corner, [1000.0, 1000.0]), f"Corner projection failed. Got {uv_corner}"

    # Unproject (Back-projection)
    # need the depth of the point to unproject correctly
    P_recovered = cam.unproject(uv_corner, depth=10.0)

    assert xp.allclose(P_recovered, P_corner), f"Round trip failed. Orig: {P_corner}, Rec: {P_recovered}"

    print("✓ test_cameramodel_projection_roundtrip passed")


def test_cameramodel_raycasting():
    """Test generation of rays from pixel coordinates."""

    intr = Intrinsics.from_specs((1000, 1000), focal=10.0, sensor=(20, 20))  # fx=500

    # Camera rotated 90 deg around Y-axis
    # in World: Camera looks towards +X
    # Cam Z-axis (forward) = World X-axis
    R_90_Y = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    ext = Extrinsics(R=R_90_Y, convention='c2w')  # Camera is rotated

    cam = CameraModel(intr, ext)

    # Raycast principal point (500, 500)
    pixels = xp.array([[500.0, 500.0]])
    origins, dirs = cam.raycast(pixels)

    # Origin should be [0,0,0] (default tvec)
    assert xp.allclose(origins, [0, 0, 0])

    # Direction:
    # Camera frame: [0, 0, 1] (forward)
    # World frame: Rotated 90 deg Y -> [1, 0, 0]
    expected_dir = [1.0, 0.0, 0.0]

    assert xp.allclose(dirs[0], expected_dir, atol=1e-6), f"Ray direction incorrect. Got {dirs[0]}"

    print("✓ test_cameramodel_raycasting passed")


def test_stereo_triangulation():
    """Test triangulation between two cameras."""

    intr = Intrinsics.from_specs((1000, 1000), focal=50, sensor=(36, 24))

    # Cam A at origin
    cam_a = CameraModel(intr.copy(), Extrinsics(tvec=[0, 0, 0]), name='left')

    # Cam B at X=100 (stereo baseline)
    # If cam is at world [100, 0, 0], then w2c tvec is [-100, 0, 0] (assuming no rotation)
    cam_b = CameraModel(intr.copy(), Extrinsics(tvec=[-100, 0, 0]), name='right')

    # True Point at [50, 0, 100] (between cams, 100 units forward)
    P_true = xp.array([50.0, 0.0, 100.0])

    # Project to both
    uv_a = cam_a.project(P_true)
    uv_b = cam_b.project(P_true)

    # Triangulate
    P_calc = cam_a.triangulate_with(cam_b, uv_a, uv_b)

    assert xp.allclose(P_true, P_calc, atol=1e-4), f"Triangulation failed. Got {P_calc}, expected {P_true}"

    print("✓ test_stereo_triangulation passed")


def test_rig_batch_projection_and_triangulation():
    """Test vectorized project and triangulation on a Rig."""

    # Create a circular rig looking at 0, 0, 0
    cams = []
    for i in range(4):

        # Parallel rig: All cameras at z=0, x varying. Looking +Z.
        # Cam i at X = i*100
        tvec_w2c = [-i * 100.0, 0, 0]

        intr = Intrinsics.from_specs((1000, 1000), focal=50, sensor=(50, 50))
        ext = Extrinsics(tvec=tvec_w2c)
        cams.append(CameraModel(intr, ext, name=f'cam_{i}'))

    rig = CameraRig(cams)

    # Create N random points in front of cameras (Z > 0)
    N = 10
    points_3d = xp.random.rand(N, 3) * 100
    points_3d[:, 2] += 200.0  # Push to Z=200 to be safe

    # Project
    uvs = rig.project(points_3d)

    # Check validity
    valid = xp.isfinite(uvs[..., 0])

    assert uvs.shape == (4, N, 2)
    assert valid.shape == (4, N)
    assert xp.all(valid), "All points should be visible in this setup"

    # Triangulate back
    points_3d_rec = rig.triangulate(uvs)

    assert points_3d_rec.shape == (N, 3)

    # Check accuracy
    err = xp.linalg.norm(points_3d - points_3d_rec, axis=1).mean()
    assert err < 1e-3, f"Batch triangulation error too high: {err}"

    print("✓ test_rig_batch_projection_and_triangulation passed")


def test_rig_raycasting_bounds():
    """Test rig raycasting and scene bounds estimation."""

    # Setup Rig: 2 cameras looking at a point
    intr = Intrinsics.from_specs((800, 600), 50.0, sensor='Full frame')

    # Cam 1 at [0, 0, -100] looking at [0, 0, 0] -> Looking +Z
    c1 = CameraModel(intr.copy(), Extrinsics(tvec=[0, 0, 100]), name='c1')

    # Cam 2 at [0, 0, 100] looking at [0, 0, 0] -> Looking -Z (needs rotation 180 Y)
    # Rotate 180 Y: [-1, 0, 0; 0, 1, 0; 0, 0, -1]
    R_180_Y = xp.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=float)
    t_c2w = xp.array([0, 0, 100], dtype=float)
    t_w2c = -R_180_Y.T @ t_c2w
    c2 = CameraModel(intr.copy(), Extrinsics(R=R_180_Y.T, tvec=t_w2c), name='c2')

    rig = CameraRig([c1, c2])

    # Raycast centers
    # UV centers (400, 300)
    uvs = xp.zeros((2, 1, 2))
    uvs[:, :, 0] = 400
    uvs[:, :, 1] = 300

    origins, dirs = rig.raycast(uvs)

    # Cam 1 origin: [0, 0, -100], Dir: [0, 0, 1]
    assert xp.allclose(origins[0], [0, 0, -100])
    assert xp.allclose(dirs[0, 0], [0, 0, 1])

    # Cam 2 origin: [0,0,100], Dir: [0,0,-1]
    assert xp.allclose(origins[1], [0, 0, 100])
    assert xp.allclose(dirs[1, 0], [0, 0, -1])

    # Intersect Rays (should meet at 0, 0, 0)
    uv_flat = uvs[:, 0, :]
    intersection = rig.intersect_rays(uv_flat)
    assert xp.allclose(intersection, [0, 0, 0], atol=1e-3)

    # Scene Bounds
    # Should encompass the intersection point
    bounds = rig.scene_bounds()

    # The center [0, 0, 0] should be within bounds x, y, z
    assert bounds['z'][0] <= 0 <= bounds['z'][1]

    print("✓ test_rig_raycasting_bounds passed")


def test_distortion_handling():
    """Verify that distortion model affects projection."""

    intr_linear = Intrinsics.from_specs((1000, 1000), 50, sensor=(50, 50), distortion_model='none')
    intr_distorted = intr_linear.copy()
    intr_distorted.distortion_model = 'standard'
    # Add heavy radial distortion (k1)
    intr_distorted.D = [0.5, 0.0, 0.0, 0.0, 0.0]

    ext = Extrinsics()

    cam_lin = CameraModel(intr_linear, ext)
    cam_dist = CameraModel(intr_distorted, ext)

    P = xp.array([10.0, 10.0, 50.0])

    uv_lin = cam_lin.project(P)
    uv_dist = cam_dist.project(P)

    # Distorted point should differ from linear point
    dist = xp.linalg.norm(uv_lin - uv_dist)
    assert dist > 1.0, "Distortion coefficients did not affect projection"

    # Round trip on distorted camera
    # Unprojecting the *distorted* UV should give back the original point
    P_rec = cam_dist.unproject(uv_dist, depth=50.0)

    assert xp.allclose(P, P_rec), "Distorted round-trip failed"

    print("✓ test_distortion_handling passed")



## Calibration tests
# TODO: Add more

def test_multiview_rebase_and_anchor():
    """Verify tool bootstrapping and the rebase_to_anchor logic."""
    board = CharucoBoard(rows=6, cols=5, square_length=1.5, marker_size=4)
    intr = Intrinsics.from_specs((1440, 1080), 60, pixel_pitch=3.45)
    rig = CameraRig([CameraModel(intr.copy(), Extrinsics(), name=f"c{i}") for i in range(3)])

    tool = MultiviewCalibrationTool(rig, board)

    # Test bootstrap
    # Fake a detection for camera index 1
    points = np.full((board.points_count, 2), np.nan)
    points[:10] = 1.0
    fake_det = Detection(xp.asarray(points), valid=True)
    obs = Observation(frame_idx=0, cam_index=1, T_o2c=xp.eye(4), detection=fake_det, pnp_rms=0.1)

    # Running pose estimation on this single observation should trigger bootstrap
    tool._estimate_poses([obs])

    assert tool._anchor_cam_idx == 1
    assert xp.allclose(rig[1].center, 0)
    assert tool.positioned_mask[1] == True

    # Test re-base
    # Manually add a sample to the stack (at identity relative to c1)
    tool._samples_stack.append(tool._pack_observations([obs]))

    # Re-base to camera 0
    tool.rebase_to_anchor(0)

    assert tool._anchor_cam_idx == 0
    assert xp.allclose(rig[0].center, 0)

    # The sample in the stack should have been transformed
    assert tool._samples_stack[0].cam_indices[0] == 1

    print("✓ test_multiview_rebase_and_anchor passed")




def _wide_angle_rig(nb_cams: int = 4) -> CameraRig:
    """
    Convergent rig of wide-angle cameras with sizeable distortion (k1 ~-0.43, similar to real ~4 mm C-mount lenses).
    """

    D = [-0.424, 0.272, -1e-4, -5e-5, -0.129]
    K = [[1606.0, 0.0, 927.0], [0.0, 1611.0, 588.0], [0.0, 0.0, 1.0]]

    intr = Intrinsics(K=K, D=D, image_size=(1920, 1200), distortion_model='standard')
    rig = CameraRig.from_circular_layout(nb_cams, radius=5.0, target=(0.0, 0.0, 0.0), intrinsics=intr)
    rig._ensure_synced()

    return rig


def test_undistortion_ignores_missing():
    """
    A NaN anywhere in a batch must not stop the iterative undistortion.
    """
    D = xp.asarray([-0.424, 0.272, -1e-4, -5e-5, -0.129])
    K = xp.asarray([[1606.0, 0.0, 927.0], [0.0, 1611.0, 588.0], [0.0, 0.0, 1.0]])

    gx, gy = np.meshgrid(np.linspace(150, 1770, 12), np.linspace(120, 1080, 8))
    pixels = xp.asarray(np.stack([gx.ravel(), gy.ravel()], axis=-1))

    reference = np.asarray(undistort_to_norm(pixels, K, D, 'standard'))

    # Re-distorting should give the pixels back
    redistorted = np.asarray(norm_to_px(apply_distortion(xp.asarray(reference), D, 'standard'), K))
    assert np.abs(redistorted - np.asarray(pixels)).max() < 1e-2, "Undistortion did not converge"

    with_missing = np.array(pixels)
    with_missing[5] = np.nan
    result = np.asarray(undistort_to_norm(xp.asarray(with_missing), K, D, 'standard'))

    assert np.isnan(result[5]).all()
    keep = np.arange(len(result)) != 5
    assert np.abs(result[keep] - reference[keep]).max() < 1e-9, \
        "Undistortion of valid points changed because another point of the batch is NaN"

    print("✓ test_undistortion_ignores_missing passed")


def test_rig_camera_subsets():

    rig = _wide_angle_rig(5)
    rng = np.random.default_rng(1)
    points3d = rng.uniform(-0.5, 0.5, size=(20, 3))
    uvs = np.array(rig.project(points3d))

    assert rig[np.int64(2)].name == rig[2].name
    assert rig.get_index(np.int32(3)) == 3

    subset = np.array([0, 2, 3])  # numpy integers
    from_full = np.asarray(rig.triangulate(uvs, cameras=subset))
    from_subset = np.asarray(rig.triangulate(uvs[subset], cameras=list(subset)))
    by_name = np.asarray(rig.triangulate(uvs, cameras=[rig.names[i] for i in subset]))

    for res in (from_full, from_subset, by_name):
        assert res.shape == (20, 3)
        assert np.linalg.norm(res - points3d, axis=1).max() < 1e-4

    # Weights too
    weights = np.ones(uvs.shape[:2])
    weighted = np.asarray(rig.triangulate(uvs, weights=weights, cameras=subset))
    assert np.linalg.norm(weighted - points3d, axis=1).max() < 1e-4

    # single point (C, 2) -> (3,)
    single = np.asarray(rig.triangulate(uvs[:, 0], cameras=subset))
    assert single.shape == (3,)
    assert np.linalg.norm(single - points3d[0]) < 1e-4

    try:
        rig.triangulate(uvs[:2], cameras=subset)
        assert False, "A wrong number of views should raise"
    except ValueError:
        pass

    print("✓ test_rig_camera_subsets passed")


def test_solve_pnp_general_points():
    """
    World origin can be behind the camera, flip test must never
    prefer a pose that sends points behind the camera.
    """
    from lucida.calibration import solve_pnp
    from lucida.geometry import reprojection_metrics

    empty = reprojection_metrics(np.zeros((5, 2)), np.full((5, 2), np.nan))
    assert not empty['rms'] < 1.0 and not empty['mre'] < 1.0, "No valid reprojection must not score as a low error"

    rig = _wide_angle_rig(4)
    rng = np.random.default_rng(3)
    points3d = rng.uniform(-0.6, 0.6, size=(80, 3))

    T_w2c0 = np.asarray(rig.T)[0]
    points_in_cam0 = points3d @ T_w2c0[:3, :3].T + T_w2c0[:3, 3]

    for c in range(1, 4):
        T_gt = np.asarray(rig.T)[c] @ np.linalg.inv(T_w2c0)   # cam0 frame -> cam c
        uv = np.asarray(rig[c].project(points3d))
        uv = uv[0] if uv.ndim == 3 else uv
        assert np.isfinite(uv).all()

        success, T, metrics = solve_pnp(points_in_cam0, uv, rig[c].K, rig[c].D, refine_method='LM')
        assert success, f"solve_pnp failed for camera {c} (origin depth {T_gt[2, 3]:.2f})"
        assert float(metrics['rms_euclidean']) < 0.05, f"Camera {c}: rms {float(metrics['rms_euclidean']):.3f} px"
        assert np.allclose(np.asarray(T), T_gt, atol=1e-3), f"Camera {c}: wrong pose"

        depths = points_in_cam0 @ np.asarray(T)[2, :3] + np.asarray(T)[2, 3]
        assert (depths > 0).all(), f"Camera {c}: points ended up behind the camera"

    print("✓ test_solve_pnp_general_points passed")


def test_intrinsics_covariance_layouts():
    """
    [fx, fy, cx, cy, d...] (stored in Intrinsics) <-> [f, cx, cy, d...] (optimised when fx == fy).
    """
    from lucida.calibration.covariance import (
        reduce_intrinsics_covariance, expand_intrinsics_covariance,
        has_placeholder_variance, intrinsics_covariance_from_opencv
    )

    rng = np.random.default_rng(0)
    A = rng.normal(size=(2, 7, 7))
    cov_single_f = A @ np.swapaxes(A, -1, -2)   # (2, 7, 7): f, cx, cy + 4 coefficients

    full = expand_intrinsics_covariance(cov_single_f)
    assert full.shape == (2, 8, 8)
    assert np.allclose(full[:, 0, 0], full[:, 1, 1]) and np.allclose(full[:, 0, 0], full[:, 0, 1])   # fx == fy
    assert np.allclose(full[:, 2:, 2:], cov_single_f[:, 1:, 1:])
    assert np.allclose(reduce_intrinsics_covariance(full), cov_single_f)
    assert not has_placeholder_variance(full)

    # A covariance padded by Intrinsics (parameters not estimated) is not a usable prior
    intr = Intrinsics(K=np.array([[1000.0, 0, 500], [0, 1000.0, 400], [0, 0, 1]]), D=np.zeros(4),
                      image_size=(1000, 800), distortion_model='simple')
    intr.covariance = cov_single_f[0]   # one row/column short: padded
    assert has_placeholder_variance(np.asarray(intr.covariance))

    # OpenCV std devs. With a fixed fx/fy ratio it reports 0 for fx
    std = np.array([0.0, 0.4, 0.3, 0.3, 1e-3, 2e-3, 1e-4, 1e-4])
    K = np.array([[1010.0, 0, 500], [0, 1000.0, 400], [0, 0, 1]])
    cov = intrinsics_covariance_from_opencv(std, K=K, inflation=3.0)
    assert np.isclose(np.sqrt(cov[1, 1]), 1.2) and np.isclose(np.sqrt(cov[0, 0]), 1.2 * 1.01)
    assert np.isclose(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]), 1.0)   # fully correlated
    assert np.isclose(np.sqrt(reduce_intrinsics_covariance(cov)[0, 0]), 1.2 * 1.005)

    print("✓ test_intrinsics_covariance_layouts passed")

def test_solve_pnp_rejects_outliers():
    """
    A single very wrong detection must not pull the pose and clean data must lose no point.
    """
    from lucida.calibration import solve_pnp
    from lucida.geometry import project_full

    rng = np.random.default_rng(4)
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 600], [0, 0, 1]])
    D = np.array([-0.4, 0.2, 0.0, 0.0, -0.05])
    T_gt = np.asarray(compose_transform_matrix(xp.asarray([0.2, -0.3, 0.1]), xp.asarray([0.1, -0.05, 2.5])))

    # Non-planar points and a planar board
    for points3d in (rng.uniform(-0.5, 0.5, (150, 3)),
                     np.column_stack([np.mgrid[0:7, 0:5].reshape(2, -1).T * 0.05, np.zeros(35)])):
        uv = np.asarray(project_full(xp.asarray(points3d), xp.asarray(T_gt), xp.asarray(K), xp.asarray(D)))
        uv = uv + rng.normal(0, 0.3, uv.shape)

        ok, T, m = solve_pnp(points3d, uv, K, D, refine_method='LM')
        assert ok and m['nb_outliers'] == 0, f"{m['nb_outliers']} points rejected from clean data"

        bad = uv.copy()
        bad[3] += [300.0, -150.0]
        for robust, max_dt in ((False, None), (True, 2e-3)):
            ok, T, m = solve_pnp(points3d, bad, K, D, refine_method='LM', reject_outliers=robust)
            dt = np.linalg.norm(np.asarray(T)[:3, 3] - T_gt[:3, 3])
            if robust:
                assert m['nb_outliers'] == 1 and not m['inliers'][3]
                assert dt < max_dt, f"pose off by {dt * 1000:.1f} mm despite outlier rejection"
                assert m['rms_euclidean'] < 1.0
            else:
                plain_dt = dt
        assert plain_dt > dt, "the outlier should have pulled the plain least-squares pose"

    print("✓ test_solve_pnp_rejects_outliers passed")


def test_estimate_volume_without_hull():
    """Points with no convex hull (coplanar) should still give a bounding box."""
    from lucida.geometry.estimation import estimate_volume

    rng = np.random.default_rng(0)
    coplanar = np.column_stack([rng.uniform(-1, 1, 50), rng.uniform(-1, 1, 50), np.zeros(50)])
    vertices, hull_equations, aabb = estimate_volume(points3d=xp.asarray(coplanar), method='minmax', padding=0.0)
    assert hull_equations is None
    assert aabb['x'][0] < -0.5 and aabb['x'][1] > 0.5 and aabb['z'] == (0.0, 0.0)

    print("✓ test_estimate_volume_without_hull passed")


if __name__ == '__main__':

    print("\nRunning projective geometry tests...\n")
    test_geometry_contract_normalised_roundtrip()
    test_geometry_contract_normalised_roundtrip_3cam_imperfect()
    print("\n✓ All projective geometry tests passed!")

    print("\nRunning basic functionality tests...\n")
    test_sensor_lookup()
    test_basic_rig_mechanics()
    test_operator_matmul_extrinsics()
    test_operator_matmul_cameramodel()
    test_extrinsics_math()
    test_coordinate_systems()
    test_resolution_scaling()
    test_rig_init_duplicate_instances()
    test_rig_add_duplicate_instance()
    test_rig_name_collision_renaming()
    test_transform_logic()
    test_rig_set_origin()
    test_rig_convergent_vs_divergent()
    print("\n✓ All basic functionality tests passed!")

    print("\nRunning thread safety tests...\n")
    test_concurrent_camera_modifications()
    test_concurrent_rig_access()
    test_batch_operations_with_locked()
    test_version_increments_thread_safe()
    test_no_deadlock_nested_access()
    print("\n✓ All thread safety tests passed!")

    print("\nRunning granular version tracking tests...\n")
    test_granular_version_tracking_intrinsics()
    test_granular_version_tracking_camera_model()
    test_rig_selective_cache_update()
    test_rig_F_updates_on_K_change()
    test_rig_F_updates_on_T_change()
    test_no_unnecessary_P_recomputation()
    print("\n✓ All granular version tracking tests passed!")

    print("\nRunning IO tests...\n")
    test_io_intrinsics_simple()
    test_io_cameramodel_nested()
    test_io_rig_full()
    test_io_partial_loading()
    print("\n✓ All IO tests passed!")

    print("\nRunning Geometry & Projection tests...\n")
    test_cameramodel_projection_roundtrip()
    test_cameramodel_raycasting()
    test_stereo_triangulation()
    test_rig_batch_projection_and_triangulation()
    test_rig_raycasting_bounds()
    test_distortion_handling()
    print("\n✓ All Geometry & Projection tests passed!")

    print("\nRunning calibration tests...\n")
    test_multiview_rebase_and_anchor()
    print("\n✓ All calibration tests passed!")

    # TODO: Detector tests