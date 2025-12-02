from camera_parameters import Intrinsics, Extrinsics, CameraModel, CameraRig, np, xp


## Tests

shared_intrinsics = Intrinsics.from_specs(
    image_size=(1440, 1080),
    focal=65.0,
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

origin = strawberry

# Check if Fundamental matrices work fine
assert xp.allclose(avocado.F_with(coconut), coconut.F_with(avocado).T)

# Check if origin is the origin
assert np.all(np.abs(origin.pos - [0.0, 0.0, 0.0]) < 0.05)  # 0.05 mm tol
assert np.all(np.degrees(np.abs(origin.rvec - [0.0, 0.0, 0.0])) < 0.05)  # 0.05 degrees tol

rig = CameraRig([avocado, coconut, strawberry, banana, blueberry])

# Check sync functionality
for cam in rig:
    cam.f = 1000.0

assert(avocado.f == 1000)

strawberry.intrinsics = shared_intrinsics.copy()

assert(rig['strawberry'].K[0, 0] != 1000)