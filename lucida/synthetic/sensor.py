from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class Sensor:
    """
    Illumination, vignetting, lens blur, defocus, dust, noise, tone curve, compression.
    """

    light: Tuple[float, float] = (0.0, 0.0)  # Illumination gradient: strength, direction (deg)
    vignetting: float = 0.0                  # Exponent of the cos^4 fall-off (1: a simple lens)
    blur: float = 0.0                        # Lens blur at the focus distance (Gaussian sigma, px)
    focus: Optional[float] = None            # Focus distance (camera z, world units). None = no defocus
    aperture: float = 0.0                    # Aperture diameter (world units)
    dust: Optional[np.ndarray] = None        # Light reaching each pixel (h, w), e.g. dust()
    full_well: Optional[float] = None        # Electrons at white: shot and read noise. None = no noise
    read_noise: float = 0.0                  # Electrons rms
    gamma: float = 1.0                       # 2.2: sRGB, 1: linear
    jpeg: Optional[int] = None               # JPEG quality

    def apply(self,
            image: np.ndarray,
            depth: np.ndarray,
            rays: np.ndarray,
            focal: float,
            rng: np.random.Generator
        ) -> np.ndarray:

        h, w = image.shape
        x = np.asarray(image, dtype=np.float32)

        if self.light[0]:
            a = np.deg2rad(self.light[1])
            u = ((np.arange(w, dtype=np.float32) - w / 2) * np.cos(a) / (w / 2))[None, :]
            v = ((np.arange(h, dtype=np.float32) - h / 2) * np.sin(a) / (w / 2))[:, None]
            x = x * np.maximum(1 + np.float32(self.light[0]) * (u + v), 0)

        if self.vignetting:
            cos4 = (1 / (1 + (rays ** 2).sum(-1)) ** 2).astype(np.float32)
            x = x * np.where(np.isfinite(cos4), cos4, 0) ** np.float32(self.vignetting)

        if self.blur:
            x = cv2.GaussianBlur(x, (0, 0), self.blur)     # (defocus adds to it in quadrature)

        if self.focus is not None and self.aperture > 0:

            # Thin lens: blur circle of aperture x focal x |1/z - 1/focus| px
            with np.errstate(divide='ignore'):
                sigma = self.aperture * focal * np.abs(1 / depth - 1 / self.focus) / 4

            sigma = np.where(np.isfinite(sigma), sigma, 0.0).astype(np.float32)

            if sigma.max() >= 0.3:
                levels = np.concatenate([
                    [0.0], 0.3 * 2 ** (np.arange(int(np.ceil(2 * np.log2(sigma.max() / 0.3))) + 1) / 2)
                ])

                levels = [float(s) for s in levels]
                out = np.zeros_like(x)

                for k, s in enumerate(levels):
                    weight = np.ones_like(sigma)

                    if k:
                        weight = np.minimum(weight, (sigma - levels[k - 1]) / (s - levels[k - 1]))
                    if k + 1 < len(levels):
                        weight = np.minimum(weight, (levels[k + 1] - sigma) / (levels[k + 1] - s))

                    weight = np.clip(weight, 0, 1)

                    if weight.any():
                        out += weight * (cv2.GaussianBlur(x, (0, 0), s) if s > 0 else x)
                x = out

        if self.dust is not None:
            x = x * self.dust

        if self.full_well:
            # Shot noise: Poisson, normal limit above 1000 electrons
            lam = np.clip(x, 0, None) * np.float32(self.full_well)
            e = lam + np.sqrt(lam) * rng.standard_normal(x.shape, dtype=np.float32)
            few = lam < 1000

            if few.any():
                e[few] = rng.poisson(lam[few])

            if self.read_noise:
                e += np.float32(self.read_noise) * rng.standard_normal(x.shape, dtype=np.float32)

            x = e / np.float32(self.full_well)

        x = np.clip(x, 0, 1)

        if self.gamma != 1:
            x = x ** np.float32(1 / self.gamma)

        out = np.round(255 * x).astype(np.uint8)

        if self.jpeg is not None:
            out = cv2.imdecode(
                cv2.imencode(
                    ext='.jpg',
                    img=out,
                    params=[cv2.IMWRITE_JPEG_QUALITY, int(self.jpeg)]
                )[1],flags=cv2.IMREAD_GRAYSCALE
            )

        return out

