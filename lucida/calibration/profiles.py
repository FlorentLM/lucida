from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union
import rtoml

from lucida.core.commons import dist_coeffs_names

if TYPE_CHECKING:
    from lucida.core.intrinsics import Intrinsics


PRESETS_DIR = Path(__file__).parent / 'presets'

# With 'auto' pixel ratio: any ratio that close to 1.0 probably means imperfect board rather than non square pixels
SQUARE_TOLERANCE = 0.01


@dataclass
class RefineSettings:
    """
    Bundle adjustment settings for one refine() scenario
    """

    focal_change: float         # % of the focal length
    pp_change: float            # % of the image size (largest side)
    distortion_change: float    # Coefficient values
    rotation_change: float      # Degrees
    position_change: float      # % of the typical camera-to-board distance

    edge_weight: float = 1.0
    edge_falloff: float = 2.0

    # Cauchy loss scale for 1 px of noise: residuals above it count as outliers
    # (rough start scenarios generally need more than this default)
    outlier_scale: float = 2.5

    # Intrinsics shared by more than one camera: [{ params = [...], cameras = [names] }, ...]
    #   'f', 'cx', 'cy', 'K', distortion coefficients ('k1', ...), 'D', and 'lens_focal' (same lens focal length in mm)
    shared: Tuple[Dict, ...] = ()

    # Solver params
    solver_max_evaluations: int = 500
    solver_tolerance: Optional[float] = None  # None = default tolerance

    # Optional label for progress/log output
    label: Optional[str] = None

    def __post_init__(self):
        if not 0.0 < self.edge_weight <= 1.0:
            raise ValueError(f"edge_weight must be in (0, 1], got {self.edge_weight}")
        if not self.edge_falloff > 0.0:
            raise ValueError(f"edge_falloff must be > 0, got {self.edge_falloff}")
        if not self.outlier_scale > 0.0:
            raise ValueError(f"outlier_scale must be > 0, got {self.outlier_scale}")

        known = ['lens_focal', 'f', 'cx', 'cy', 'K', 'D', *dist_coeffs_names('tilted')]

        entries = []

        for entry in self.shared:
            if not isinstance(entry, dict) or 'params' not in entry or set(entry) - {'params', 'cameras'}:
                raise ValueError(
                    f"shared: each entry is {{ params = [...], cameras = [...] }} (cameras optional), got {entry!r}"
                )

            params = (entry['params'],) if isinstance(entry['params'], str) else tuple(entry['params'])

            unknown = [n for n in params if n not in known]
            if unknown:
                raise ValueError(f"shared: unknown parameter(s) {unknown} (expected some of {known})")

            cameras = entry.get('cameras')
            entries.append(dict(
                params=params,
                cameras=None if cameras is None else tuple(str(c) for c in cameras)
            ))

        self.shared = tuple(entries)


@dataclass
class BoardSettings:
    """How far the board's points can be from the ideal grid (both passes refine them)."""

    # Std dev of the positions of the printed points (in the board plane)
    tolerance: float = 1.0    # % of a square. 0 = exact

    # Same for their heights, for a board that is not flat (e.g. bent paper)
    flatness: float = 0.0     # % of a square. 0 = flat

    # Also refine them from all the single-camera views together (slower), for cameras that can't do it alone
    across_cameras: bool = False


@dataclass
class MonocularSettings:
    """Single camera calibration."""

    min_samples: int = 15
    max_samples: int = 100
    min_coverage: float = 60.0      # % of the image to cover before solving
    min_area: float = 0.1           # % of the image a view must add to be kept

    # Store std devs x this factor (used as the intrinsics covariance in multiview tool)
    std_inflation: float = 3.0   # 0 = don't store (extrinsics pass re-estimates intrinsics from scratch)

    # Whether to use MonocularCalibrationTool.fallback_intrinsics if compute fails
    fallback: bool = True


@dataclass
class MultiviewSettings:
    """Multi-camera calibration."""

    min_samples: int = 100
    max_samples: int = 300
    min_coverage: float = 70.0      # % of each image to cover before refining
    min_area: float = 0.1           # % of an image a sample must add to be kept
    min_shared_samples: int = 50    # Min samples shared by linked cameras (0 disables)
    protected_links: int = 10       # A full buffer keeps the samples of camera pairs sharing this many or fewer

    # Online consensus: max disagreement between two estimates of the same pose
    max_rotation_disagreement: float = 10.0   # Degrees
    max_position_disagreement: float = 50.0   # % of the board diagonal

    # Max depth range between the board and all cameras (both directions)
    max_depth_ratio: float = 2.0

    # Max reprojection RMS of a sample for online gate on new samples, and median sample after a BA
    max_sample_rms: float = 5.0     # px

    # Std dev around the focal lengths predicted from the lens specs (--focal, --pixel-pitch, board in mm)
    lens_tolerance: float = 0.0    # % of the focal length. 0 = no prediction


@dataclass
class FixedParameters:
    """
    Parameters that are not estimated by any pass (they keep their starting values):
        'f', 'cx', 'cy', 'K' (all of these), distortion coefficients ('k3', ...), 'D' (all of them)

    Coefficients that the distortion model does not have are ignored.
    """

    monocular: Tuple[str, ...] = ()
    multiview: Tuple[str, ...] = ()

    def __post_init__(self):
        known = ['f', 'cx', 'cy', 'K', 'D', *dist_coeffs_names('tilted')]

        for name in ('monocular', 'multiview'):
            value = getattr(self, name)
            value = (value,) if isinstance(value, str) else tuple(value)
            unknown = [n for n in value if n not in known]
            if unknown:
                raise ValueError(f'[fixed] {name}: unknown parameter(s) {unknown} (expected some of {known})')

            setattr(self, name, value)


@dataclass
class DistortionBounds:
    """Optimiser bounds for the distortion coefficients."""

    k_radial: float = 1.0       # k1, k2, k3
    k_higher: float = 0.05      # k4, k5, k6
    p_tangential: float = 0.05  # p1, p2
    s_prism: float = 0.05       # s1, s2, s3, s4 (thin prism)
    tilt: float = 0.1           # tauX, tauY (tilted sensor), radians


@dataclass
class SanityChecks:
    """Reject a calibration result that ends too far from what it started."""

    max_focal_ratio: float = 2.0    # Max new/reference focal length ratio (both directions)
    max_pp_drift: float = 50.0      # Max principal point drift, % of (largest) image side
    max_focal_std: float = 2.0      # Max std dev of focal length in monocular calibration, % (0 disables)


@dataclass
class RefineScenarios:
    """Bundle adjustment settings for the three refine() scenarios."""

    from_scratch: RefineSettings = field(
        default_factory=lambda: RefineSettings(     # No priors
            focal_change=7.0,
            pp_change=0.05,
            distortion_change=0.1,
            rotation_change=570,
            position_change=100,
            edge_weight=0.5,
            edge_falloff=4.0,
            outlier_scale=5.0,
            solver_tolerance=1e-6,
            label='From scratch'
        )
    )

    trusted_intrinsics: RefineSettings = field(
        default_factory=lambda: RefineSettings(     # With intrinsics prior
            focal_change=0.03,
            pp_change=0.025,
            distortion_change=0.01,
            rotation_change=570,
            position_change=100,
            edge_weight=0.5,
            edge_falloff=4.0,
            solver_tolerance=1e-6,
            label='Pose estimation'
        )
    )

    trusted_all: RefineSettings = field(
        default_factory=lambda: RefineSettings(     # With intrinsics and extrinsics priors
            focal_change=0.03,
            pp_change=0.025,
            distortion_change=0.01,
            rotation_change=0.6,
            position_change=0.05,
            edge_weight=1.0,
            outlier_scale=5.0,
            solver_tolerance=1e-6,
            label='Refinement')
    )


def _from_table(cls, table, where: str):
    try:
        return cls(**table)
    except TypeError as e:
        raise ValueError(f'{where}: {e}') from None


@dataclass
class Profile:
    """All calibration parameters for one kind of rig / lens setup."""

    name: str

    # Pixel aspect ratio (fx / fy):
    #   number:   Known ratio (1.0 = square)
    #   'keep':   Keep ratio of the starting intrinsics (free if there are none)
    #   'free':   Estimated by all passes
    #   'auto':   Assume square, unless the starting intrinsics or the views clearly aren't
    pixel_ratio: Union[str, float] = 'auto'

    board: BoardSettings = field(default_factory=BoardSettings)
    monocular: MonocularSettings = field(default_factory=MonocularSettings)
    multiview: MultiviewSettings = field(default_factory=MultiviewSettings)

    fixed: FixedParameters = field(default_factory=FixedParameters)
    distortion_bounds: DistortionBounds = field(default_factory=DistortionBounds)
    sanity_checks: SanityChecks = field(default_factory=SanityChecks)

    refine: RefineScenarios = field(default_factory=RefineScenarios)

    def __post_init__(self):
        r = self.pixel_ratio
        if r not in ('auto', 'keep', 'free') and (isinstance(r, (str, bool)) or not r > 0):
            raise ValueError(f"pixel_ratio must be 'auto', 'keep', 'free' or a number > 0, got {r!r}")

    def fix_pixel_ratio(self, *intrinsics: 'Intrinsics') -> bool:
        """
        Gives starting intrinsics the pixel aspect ratio that the profile wants (in place).

        Returns True if it must then stay fixed, False if it is to be estimated.
        """
        setting = self.pixel_ratio
        if setting == 'free' or (setting == 'keep' and not all(i.is_set for i in intrinsics)):
            return False

        for i in intrinsics:
            if setting == 'auto' and abs(i.pixel_ratio - 1.0) < SQUARE_TOLERANCE:
                i.pixel_ratio = 1.0
            elif not isinstance(setting, str):
                i.pixel_ratio = setting

        return True

    def pixel_ratio_unknown(self, start: 'Intrinsics') -> bool:
        """Whether fx / fy may differ from the starting intrinsics."""
        return self.pixel_ratio in ('auto', 'free') or (self.pixel_ratio == 'keep' and not start.is_set)

    @staticmethod
    def is_preset(name: str) -> bool:
        """True if 'name' is a preset (i.e. not a path)."""
        return (PRESETS_DIR / f'{name}.toml').is_file()

    @classmethod
    def load(cls, name_or_path: Union[str, Path]) -> 'Profile':
        """
        Loads a calibration profile from a TOML file.

        Args:
            name_or_path: Name of a preset (e.g. 'macro', 'generic'),
                or a path to a custom TOML file.
        """

        path = PRESETS_DIR / f'{name_or_path}.toml'

        if not path.is_file():
            path = Path(name_or_path)

        if not path.is_file():
            available = sorted(p.stem for p in PRESETS_DIR.glob('*.toml'))
            raise FileNotFoundError(f"No such calibration profile '{name_or_path}'. Available presets: {available}")

        data = dict(rtoml.load(path))
        data.setdefault('name', path.stem)

        tables = {
            'board': BoardSettings,
            'monocular': MonocularSettings,
            'multiview': MultiviewSettings,
            'fixed': FixedParameters,
            'distortion_bounds': DistortionBounds,
            'sanity_checks': SanityChecks
        }

        for key, settings_cls in tables.items():
            if key in data:
                data[key] = _from_table(settings_cls, data[key], f"{path} [{key}]")

        if 'refine' in data:
            if not isinstance(data['refine'], dict):
                raise ValueError(f"{path}: 'refine' must be a table")

            scenarios = {
                scenario: _from_table(RefineSettings, table, f"{path} [refine.{scenario}]")
                         for scenario, table in data['refine'].items()
            }
            data['refine'] = _from_table(RefineScenarios, scenarios, f"{path} [refine]")

        return _from_table(cls, data, str(path))
